"""Optional native CUDA R10 distogram backend for AF3 designs with optional unpaired MSA."""

from contextlib import ExitStack
import json
from pathlib import Path
from threading import RLock

import numpy as np

from ..provenance import sha256_file
from ..sequence import relax
from ..types import Prediction, objective_result
from .af3 import AF3, _profile_mode
from .common import evaluation, with_precision
from ._cuda.carrier import bind_carrier, pack
from ._cuda.msa import MAX_MSA_ROWS, MsaRows
from ._cuda.reference_cache import ReferenceCache
from ._cuda.trunk_forward import (
    Precision, ProfileMode as ForwardProfileMode, TrunkForwardEngine, build_soft_sequence,
)
from ._cuda.trunk_grad import GradPrecision, ProfileMode as GradProfileMode, TrunkGradEngine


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
                 precision="mixed", device_id=0, msa_cap=2):
        if precision not in _NUMERICS:
            raise ValueError("precision must be fp32 or mixed")
        if type(msa_cap) is not int or not 2 <= msa_cap <= MAX_MSA_ROWS:
            raise ValueError(f"msa_cap must be an integer from 2 to {MAX_MSA_ROWS}")
        self.msa_cap = msa_cap
        forward_library = Path(forward_library).resolve(strict=True)
        gradient_library = Path(gradient_library).resolve(strict=True)
        weight_bundle = Path(weight_bundle).resolve(strict=True)
        proof = _verify_bundle(weight_bundle)
        prefix, last = _NUMERICS[precision]
        self._lock = RLock()
        self._stack = ExitStack()
        self._closed = False
        self._bound_carrier = None
        self.metadata = {
            "checkpoint_sha256": proof["checkpoint_sha256"],
            "bundle_manifest_sha256": proof["manifest_sha256"],
            "forward_library_sha256": sha256_file(forward_library),
            "gradient_library_sha256": sha256_file(gradient_library),
            "precision": precision, "prefix_precision": prefix.name, "last_precision": last.name,
            "device_id": device_id, "msa_cap": msa_cap,
        }
        with ExitStack() as cleanup:
            self._forward = cleanup.enter_context(TrunkForwardEngine(
                forward_library, weight_bundle, device_id=device_id, precision=prefix, msa_cap=msa_cap))
            self._last = cleanup.enter_context(TrunkGradEngine(
                gradient_library, weight_bundle, device_id=device_id, precision=last,
                msa_cap=msa_cap, atom_cache_capacity=4, deterministic=True))
            info = self._last.readiness()
            if not info["weights_frozen"] or info["nonzero_weight_grad_ptrs"]:
                raise RuntimeError("The CUDA distogram adjoint must keep AF3 weights frozen")
            self._stack = cleanup.pop_all()

    def close(self):
        with self._lock:
            self._closed = True
            self._bound_carrier = None
            self._stack.close()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("The CUDA runtime has been closed")
        return self

    def __exit__(self, *_):
        self.close()


def _check_input(doc, design_chain=None):
    entries = doc["sequences"]
    proteins = [record["protein"] for record in entries if "protein" in record]
    ligands = [record["ligand"] for record in entries if "ligand" in record]
    if (len(proteins) not in (1, 2) or len(ligands) > 1
            or len(entries) != len(proteins) + len(ligands) or (len(proteins) == 2 and ligands)):
        raise ValueError("CUDA R10 supports one protein with an optional CCD ligand, or two proteins")
    ids = []
    for record in proteins + ligands:
        chain = record["id"]
        if isinstance(chain, list) and len(chain) == 1:
            chain = chain[0]
        if not isinstance(chain, str) or not chain:
            raise ValueError("CUDA R10 supports a single copy of each input chain")
        ids.append(chain)
    if len(set(ids)) != len(ids):
        raise ValueError("CUDA R10 requires distinct chain identifiers")
    if (doc.get("bondedAtomPairs") or doc.get("userCCD") or doc.get("userCCDPath")
            or any(p.get("templates") != [] or p.get("modifications") for p in proteins)):
        raise ValueError("CUDA R10 requires empty templates and standard, noncovalent inputs")
    if ligands and (len(ligands[0].get("ccdCodes", [])) != 1 or ligands[0].get("smiles")):
        raise ValueError("CUDA R10 supports one noncovalent ligand with a standard CCD code")
    if any(p.get("pairedMsa") for p in proteins):
        raise ValueError("CUDA R10 accepts unpaired MSA only")
    if any(("unpairedMsaPath" in p or "pairedMsaPath" in p
            or not isinstance(p.get("unpairedMsa", ""), str)) for p in proteins):
        raise ValueError("CUDA R10 requires inline unpaired MSA")
    if len(proteins) == 2:
        if design_chain not in ids:
            raise ValueError("design_chain must identify one of the two protein chains")
        design_index = ids.index(design_chain)
        if any("unpairedMsa" not in p for p in proteins):
            raise ValueError("For two proteins, specify inline unpairedMsa on both chains")
        if (_profile_mode([proteins[design_index]], "auto") != "query_only"
                or _profile_mode([proteins[1 - design_index]], "auto") != "native"):
            raise ValueError("For two proteins, only the fixed target may carry an unpaired MSA")
        return "native"
    return _profile_mode([{"unpairedMsa": "", **proteins[0]}], "auto")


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
        profile_mode = _check_input(json.loads(Path(input_json).read_bytes()), design_chain)
        native = profile_mode == "native"
        if native and runtime.msa_cap <= 2:
            raise ValueError("Homolog MSA requires CudaR10Runtime(msa_cap=...) greater than 2")
        if runtime._closed:
            raise RuntimeError("The CUDA runtime has been closed")
        self._runtime = runtime
        self._packed = None
        self._msa_rows = MsaRows(runtime.msa_cap) if native else None
        self._reference_cache = ReferenceCache.from_runtime() if native else None
        super().__init__(input_json=input_json, design_chain=design_chain, objective=objective,
                         model_dir=model_dir, design_positions=design_positions, bucket=bucket,
                         recycles=10, profile_mode=profile_mode, template_gradient=template_gradient)
        if self.metadata["weight_sha256"] != runtime.metadata["checkpoint_sha256"]:
            self.close()
            raise ValueError("CUDA and original AF3 selected different parameter bytes")
        self.metadata.update(backend="af3_cuda_r10", native_gradient=["distogram"],
                             training_key_policy=("fixed active MSA subset per key, query pinned"
                                                  if native else "deterministic identical query rows"),
                             cached_native_reference=self._reference_cache is not None,
                             cuda_r10=dict(runtime.metadata))

    def _batch(self, sequence):
        cache = self._reference_cache
        if cache is None or sequence == self._cached_sequence:
            return super()._batch(sequence)
        with cache.use():
            return super()._batch(sequence)

    def retained_prediction(self, logits, key, controls=None):
        raise NotImplementedError("CUDA R10 retains one tape inside each evaluate() call")

    @with_precision
    def evaluate(self, logits, key, controls=None, *, gradient=True, prediction=False):
        import jax

        runtime = self._runtime
        with runtime._lock:
            if runtime._closed:
                raise RuntimeError("The CUDA runtime has been closed")
            values, model_key, settings, batch = self._prepare(logits, key, controls)
            native = self._msa_rows is not None
            selection, rows = self._msa_rows.select(batch, model_key) if native else (None, None)
            if self._packed is None or self._packed[0] is not batch or self._packed[1] != selection:
                self._packed = (batch, selection, pack(batch, msa_rows=rows))
            carrier = self._packed[2]
            if gradient:
                pseudo, pullback = jax.vjp(lambda x: relax(x, settings), values)
            else:
                pseudo, pullback = relax(values, settings), None
            host_pseudo = np.asarray(pseudo, dtype=np.float32)
            full, mask = build_soft_sequence(self.bucket, self.token_indices, host_pseudo)
            if runtime._bound_carrier is not carrier:
                runtime._bound_carrier = None
                runtime._forward.set_carrier(carrier)
                bind_carrier(runtime._last, carrier, batch)
                runtime._bound_carrier = carrier
            stats = runtime._forward.run(
                pseudo_seq=full, design_mask=mask, recycles=9, return_distogram=False,
                profile_mode=ForwardProfileMode.NATIVE if native else ForwardProfileMode.QUERY_ONLY,
            )["stats"]
            if stats["passes_run"] != 10:
                raise RuntimeError("Incomplete CUDA R10 prefix")
            final = runtime._last.forward_save(
                device_view=runtime._forward.last_device_view(), pseudo20=host_pseudo,
                design_tokens=self.token_indices, template_gradient=self.metadata["template_gradient"],
                profile_mode=GradProfileMode.NATIVE if native else GradProfileMode.QUERY_ONLY)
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
        if self._msa_rows is not None:
            self._msa_rows.clear()
        if self._reference_cache is not None:
            self._reference_cache.clear()
        super().close()
