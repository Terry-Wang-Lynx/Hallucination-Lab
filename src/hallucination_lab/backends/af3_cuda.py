"""Optional native CUDA R10 distogram backend for query-only AF3 inputs."""

from contextlib import ExitStack
import json
from pathlib import Path
from threading import RLock

import numpy as np

from ..provenance import sha256_file
from ..sequence import relax
from ..types import Prediction, objective_result
from .af3 import AF3
from .common import evaluation, with_precision
from ._cuda.carrier import bind_carrier, pack
from ._cuda.trunk_forward import Precision, TrunkForwardEngine, build_soft_sequence
from ._cuda.trunk_grad import GradPrecision, TrunkGradEngine


_NUMERICS = {
    "fp32": (Precision.FP32, GradPrecision.FP32),
    "mixed": (Precision.FP16_PAIR32, GradPrecision.BF16),
}
_BIN_EDGES = np.linspace(2.3125, 21.6875, 63, dtype=np.float32)


def _verify_bundle(directory):
    manifest = directory / "manifest.json"
    index = json.loads(manifest.read_text())
    receipt = json.loads((directory / "receipt.json").read_text())
    proof = json.loads((directory / "weight_verification.json").read_text())
    shards = proof["shards"]
    expected = {f"weights-{i:03d}.bin" for i in range(1, len(shards) + 1)}
    if (not expected or set(shards) != expected
            or {x["file"] for x in index["tensors"].values()} != expected
            or sha256_file(manifest) != receipt["manifest_sha256"]
            or proof["manifest_sha256"] != receipt["manifest_sha256"]
            or proof["checkpoint_sha256"] != receipt["sha256"]):
        raise ValueError("CUDA bundle lacks a matching AF3 verification receipt")
    for name, checksum in shards.items():
        if sha256_file(directory / name) != checksum:
            raise ValueError(f"CUDA weight shard changed: {name}")
    return proof


class CudaR10Runtime:
    """Own one pair of resident CUDA engines, shared by sequential conditions.

    Use as a context manager or call close(). Reusing the runtime for apo and
    holo avoids loading a second native copy of the same AF3 parameters.
    """

    def __init__(self, *, forward_library, gradient_library, weight_bundle,
                 precision="mixed", device_id=0):
        if precision not in _NUMERICS:
            raise ValueError("precision must be fp32 or mixed")
        forward_library = Path(forward_library).resolve(strict=True)
        gradient_library = Path(gradient_library).resolve(strict=True)
        weight_bundle = Path(weight_bundle).resolve(strict=True)
        proof = _verify_bundle(weight_bundle)
        prefix, last = _NUMERICS[precision]
        self._lock = RLock()
        self._stack = ExitStack()
        self._closed = False
        self.metadata = {
            "checkpoint_sha256": proof["checkpoint_sha256"],
            "bundle_manifest_sha256": proof["manifest_sha256"],
            "forward_library_sha256": sha256_file(forward_library),
            "gradient_library_sha256": sha256_file(gradient_library),
            "precision": precision, "prefix_precision": prefix.name, "last_precision": last.name,
            "device_id": device_id,
        }
        with ExitStack() as cleanup:
            self._forward = cleanup.enter_context(TrunkForwardEngine(
                forward_library, weight_bundle, device_id=device_id, precision=prefix, msa_cap=2))
            self._last = cleanup.enter_context(TrunkGradEngine(
                gradient_library, weight_bundle, device_id=device_id, precision=last,
                msa_cap=2, atom_cache_capacity=4, deterministic=True))
            info = self._last.readiness()
            if not info["weights_frozen"] or info["nonzero_weight_grad_ptrs"]:
                raise RuntimeError("The CUDA distogram adjoint must keep AF3 weights frozen")
            self._stack = cleanup.pop_all()

    def close(self):
        with self._lock:
            self._closed = True
            self._stack.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The CUDA runtime has been closed")
        return self

    def __exit__(self, *_):
        self.close()


def _check_input(doc):
    entries = doc["sequences"]
    proteins = [record["protein"] for record in entries if "protein" in record]
    ligands = [record["ligand"] for record in entries if "ligand" in record]
    if len(proteins) != 1 or len(ligands) > 1 or len(entries) != 1 + len(ligands):
        raise ValueError("CUDA R10 requires one protein and optionally one CCD ligand")
    for record in proteins + ligands:
        chain = record["id"]
        if not isinstance(chain, str) and not (isinstance(chain, list) and len(chain) == 1):
            raise ValueError("CUDA R10 supports a single copy of each input chain")
    if (doc.get("bondedAtomPairs") or doc.get("userCCD") or doc.get("userCCDPath")
            or proteins[0].get("templates") != []):
        raise ValueError("CUDA R10 requires empty templates and standard, noncovalent inputs")
    if ligands and (len(ligands[0].get("ccdCodes", [])) != 1 or ligands[0].get("smiles")):
        raise ValueError("CUDA R10 supports one noncovalent ligand with a standard CCD code")


def _evaluate_head(objective, make_prediction, raw, pseudo, controls, pullback, native_backward):
    """Differentiate the score and combine its direct and distance-head derivatives."""
    import jax
    import jax.numpy as jnp

    def score(distogram, designed_sequence):
        return objective_result(objective(make_prediction(distogram, designed_sequence), controls))

    raw = jnp.asarray(raw)
    if pullback is None:
        loss, metrics = score(raw, pseudo)
        return loss, metrics, None
    (loss, metrics), (distogram_cot, direct) = jax.value_and_grad(
        score, argnums=(0, 1), has_aux=True)(raw, pseudo)
    cot = np.asarray(distogram_cot)
    if np.any(cot):
        direct = direct + native_backward(cot)["grad_pseudo20"]
    return loss, metrics, pullback(direct)[0]


class AF3CUDA(AF3):
    """Accelerated evaluate() with ten detached passes and one retained CUDA VJP.

    The existing AF3 forward-only coordinate APIs use the original JAX
    implementation. Use the separately installed original AF3 runner when
    the final validation protocol requires its native inputs and sampling.
    """

    def __init__(self, *, runtime, input_json, design_chain, objective, model_dir,
                 design_positions=None, bucket=256, template_gradient=False):
        _check_input(json.loads(Path(input_json).read_bytes()))
        if runtime._closed:
            raise RuntimeError("The CUDA runtime has been closed")
        self._runtime = runtime
        self._packed = None
        super().__init__(input_json=input_json, design_chain=design_chain, objective=objective,
                         model_dir=model_dir, design_positions=design_positions, bucket=bucket,
                         recycles=10, profile_mode="query_only", template_gradient=template_gradient)
        if self.metadata["weight_sha256"] != runtime.metadata["checkpoint_sha256"]:
            self.close()
            raise ValueError("CUDA and original AF3 selected different parameter bytes")
        self.metadata.update(backend="af3_cuda_r10", native_gradient=["distogram"],
                             training_key_policy="deterministic identical query rows",
                             cuda_r10=dict(runtime.metadata))

    def retained_prediction(self, logits, key, controls=None):
        raise NotImplementedError("CUDA R10 retains one tape inside each evaluate() call")

    @with_precision
    def evaluate(self, logits, key, controls=None, *, gradient=True, prediction=False):
        import jax

        runtime = self._runtime
        with runtime._lock:
            if runtime._closed:
                raise RuntimeError("The CUDA runtime has been closed")
            values, _, settings, batch = self._prepare(logits, key, controls)
            if self._packed is None or self._packed[0] is not batch:
                self._packed = (batch, pack(batch))
            carrier = self._packed[1]
            if gradient:
                pseudo, pullback = jax.vjp(lambda x: relax(x, settings), values)
            else:
                pseudo, pullback = relax(values, settings), None
            host_pseudo = np.asarray(pseudo, dtype=np.float32)
            full, mask = build_soft_sequence(self.bucket, self.token_indices, host_pseudo)
            runtime._forward.set_carrier(carrier)
            stats = runtime._forward.run(pseudo_seq=full, design_mask=mask, recycles=9,
                                         return_distogram=False)["stats"]
            if stats["passes_run"] != 10:
                raise RuntimeError("Incomplete CUDA R10 prefix")
            bind_carrier(runtime._last, carrier, batch)
            final = runtime._last.forward_save(
                device_view=runtime._forward.last_device_view(), pseudo20=host_pseudo,
                design_tokens=self.token_indices, template_gradient=self.metadata["template_gradient"])
            raw = final["distogram_logits"]

            def make_prediction(distogram, sequence):
                head = {"distogram": distogram, "bin_edges": _BIN_EDGES}
                return Prediction(distogram, _BIN_EDGES, batch["seq_mask"], batch["residue_index"],
                                  batch["asym_id"], sequence, {"distogram": head})

            loss, metrics, grad = _evaluate_head(self._head, make_prediction, raw, pseudo, settings,
                                                  pullback, runtime._last.backward)
            predicted = make_prediction(raw, pseudo) if prediction else None
            return evaluation(loss, metrics, grad, predicted)

    def close(self):
        self._packed = None
        super().close()
