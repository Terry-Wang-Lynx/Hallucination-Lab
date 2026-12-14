"""Compact MSA-row-and-order-sensitive CPU adapter and CLI worker for fixed-MSA tests.

Test-only fixture (never part of production code):
- Exposes ``msa_sampling`` ("af3" | "fixed") and ``num_msa`` to exercise real
  engine/runtime/resume compatibility guards.
- In "af3" mode, calls real ``af3_featurization.gumbel_argsort_sample_idx`` per recycle.
- In "fixed" mode, slices ``[:num_msa]`` without re-shuffling, validates row layout,
  and computes a JAX-differentiable distogram sensitive to row selection, row order,
  deletions, dynamic query injection (respecting ``msa_query_grad``), profile, and
  optional non-MSA RNG jitter (``rng_sensitive=True``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

from hallucination_lab.contracts import (
    DistogramOutput,
    ModelIdentityFeatures,
    MsaSamplingMode,
    PrecisionPolicy,
    StateForwardOutput,
    StateStepFeatures,
    StepAtomMap,
    VALID_MSA_SAMPLING_MODES,
)
from tests.m4_fixtures.adapter import precision_policy_from_preset


def _hash_host_msa(feats_s: StateStepFeatures, num_msa: int) -> str:
    import numpy as np

    h = hashlib.sha256()
    for name, arr in (
        ("rows", feats_s.msa_static_rows),
        ("mask", feats_s.msa_mask),
        ("del", feats_s.deletion_matrix),
        ("q", feats_s.is_query_cell),
    ):
        a = np.ascontiguousarray(np.asarray(arr)[:num_msa])
        h.update(f"{name}:{a.shape}:{a.dtype}:".encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


class MsaAwareCpuAdapter:
    """Order- and row-sensitive deterministic CPU adapter conforming to AF3AdapterProtocol."""

    def __init__(
        self,
        *,
        precision_policy: PrecisionPolicy | None = None,
        num_msa: int = 5,
        msa_sampling: MsaSamplingMode = "fixed",
        rng_sensitive: bool = False,
        pause_on_eager_call: int | None = None,
        ready_file: str | Path | None = None,
        release_file: str | Path | None = None,
        barrier_timeout_s: float = 30.0,
        trace_jsonl: str | Path | None = None,
        adapter_digest_override: str | None = None,
    ) -> None:
        import numpy as np

        if msa_sampling not in VALID_MSA_SAMPLING_MODES:
            raise ValueError(f"Unsupported msa_sampling={msa_sampling!r}.")
        if not isinstance(num_msa, int) or isinstance(num_msa, bool) or num_msa <= 0:
            raise ValueError(f"num_msa must be a positive int, got {num_msa!r}.")

        self.precision_policy = precision_policy or PrecisionPolicy.fp32_verification()
        self.num_msa = int(num_msa)
        self.msa_sampling: MsaSamplingMode = msa_sampling
        self.rng_sensitive = bool(rng_sensitive)
        self.pause_on_eager_call = pause_on_eager_call
        self.ready_file = None if ready_file is None else Path(ready_file)
        self.release_file = None if release_file is None else Path(release_file)
        self.barrier_timeout_s = float(barrier_timeout_s)
        self.trace_jsonl = None if trace_jsonl is None else Path(trace_jsonl)

        digest = str(adapter_digest_override or "fixed_msa_cpu_adapter_v1")
        self.adapter_digest = digest
        self.model_digest = digest
        self.weights_digest = "fixed_msa_cpu_weights_v1"

        self.call_count = 0
        self.eager_call_count = 0
        self.call_log: list[dict[str, Any]] = []

        rng = np.random.default_rng(2026121309)
        self._w_aa = rng.normal(0.0, 0.25, size=(31, 64))
        self._w_prof = rng.normal(0.0, 0.20, size=(31, 64))
        self._w_msa = rng.normal(0.0, 0.18, size=(34, 64))
        self._pos_scale = rng.uniform(0.80, 1.25, size=(128, 1))

    @classmethod
    def from_spec_dict(cls, spec: dict[str, Any]) -> "MsaAwareCpuAdapter":
        return cls(
            precision_policy=precision_policy_from_preset(str(spec.get("precision_preset", "fp32_verification"))),
            num_msa=int(spec.get("num_msa", 5)),
            msa_sampling=spec.get("msa_sampling", "fixed"),
            rng_sensitive=bool(spec.get("rng_sensitive", False)),
            pause_on_eager_call=spec.get("pause_on_eager_call"),
            ready_file=spec.get("ready_file"),
            release_file=spec.get("release_file"),
            barrier_timeout_s=float(spec.get("barrier_timeout_s", 30.0)),
            trace_jsonl=spec.get("trace_jsonl"),
            adapter_digest_override=spec.get("adapter_digest_override"),
        )

    def _maybe_pause_eager(self, state_id: str) -> None:
        if self.pause_on_eager_call is None or self.eager_call_count != self.pause_on_eager_call:
            return
        if self.ready_file is not None:
            self.ready_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.ready_file.with_suffix(self.ready_file.suffix + ".tmp")
            tmp.write_text(json.dumps({"eager_call_count": self.eager_call_count, "state_id": state_id}), encoding="utf-8")
            tmp.replace(self.ready_file)
        if self.release_file is not None:
            deadline = time.monotonic() + self.barrier_timeout_s
            while not self.release_file.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Barrier timed out waiting for {self.release_file}")
                time.sleep(0.01)

    def forward(
        self,
        feats_s: StateStepFeatures,
        atom_map_s: StepAtomMap,
        identity_s: ModelIdentityFeatures,
        recycles: int,
        rng_key: Any,
        *,
        recycle_grad_mode: str = "full",
        return_aux_embeddings: bool = False,
    ) -> StateForwardOutput:
        import jax
        import jax.numpy as jnp
        import numpy as np
        from alphafold3.model.network import featurization as af3_featurization
        from hallucination_lab.core.pytree import dtype_from_name

        if feats_s.msa_sampling != self.msa_sampling:
            raise ValueError(f"msa_sampling mismatch: feats={feats_s.msa_sampling!r}, adapter={self.msa_sampling!r}.")
        if int(feats_s.msa_static_rows.shape[0]) < self.num_msa:
            raise ValueError("msa_bucket < adapter.num_msa")

        if self.msa_sampling == "fixed" and not isinstance(feats_s.msa_mask, jax.core.Tracer):
            valid = np.any(np.asarray(feats_s.msa_mask, dtype=bool), axis=-1)
            if bool(np.any(valid[self.num_msa :])):
                raise ValueError("Fixed MSA has valid rows past adapter.num_msa.")
            prefix = valid[: self.num_msa]
            if bool(np.any(prefix)) and bool(np.any(~prefix)) and bool(np.any(prefix[int(np.argmax(~prefix)) :])):
                raise ValueError("Fixed MSA has padding rows preceding valid rows.")

        self.call_count += 1
        is_traced = isinstance(feats_s.aatype_feat, jax.core.Tracer)
        if not is_traced:
            self.eager_call_count += 1
            self._maybe_pause_eager(feats_s.state_id)

        entry = {
            "call_count": self.call_count,
            "is_traced": is_traced,
            "state_id": feats_s.state_id,
            "recycles": int(recycles),
            "msa_sampling": self.msa_sampling,
            "msa_selection_digest": feats_s.msa_selection_digest,
            "msa_prefix_sha256": None if isinstance(feats_s.msa_static_rows, jax.core.Tracer) else _hash_host_msa(feats_s, self.num_msa),
            "rng_key_data": None if isinstance(rng_key, jax.core.Tracer) else [int(x) for x in np.asarray(jax.random.key_data(rng_key)).ravel().tolist()],
        }
        self.call_log.append(entry)
        if self.trace_jsonl is not None:
            self.trace_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")

        t_s = int(feats_s.num_tokens)
        dtype = dtype_from_name(self.precision_policy.output_dtype)
        aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
        prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
        q_full = jnp.asarray(feats_s.msa_query_seq_32, dtype=dtype)
        q_in = q_full if feats_s.msa_query_grad else jax.lax.stop_gradient(q_full)
        edit_mask = jnp.asarray(feats_s.editable_token_mask, dtype=jnp.bool_)

        rows_all = jnp.asarray(feats_s.msa_static_rows, dtype=jnp.int32)
        del_all = jnp.asarray(feats_s.deletion_matrix, dtype=dtype)
        mask_all = jnp.asarray(feats_s.msa_mask, dtype=jnp.bool_)
        qcell_all = jnp.asarray(feats_s.is_query_cell, dtype=jnp.bool_)

        w_aa = jnp.asarray(self._w_aa, dtype=dtype)
        w_prof = jnp.asarray(self._w_prof, dtype=dtype)
        w_msa = jnp.asarray(self._w_msa, dtype=dtype)
        pos_scale = jnp.asarray(self._pos_scale[:t_s], dtype=dtype)
        # Distinct per-slot weights make logits sensitive to row permutation as well as row membership.
        slot_w = (jnp.asarray(1.0, dtype=dtype) + jnp.asarray(0.37, dtype=dtype) * jnp.arange(self.num_msa, dtype=dtype))[:, None, None]

        key = rng_key
        msa_acc = jnp.zeros((t_s, 64), dtype=dtype)
        rng_acc = jnp.zeros((64,), dtype=dtype)
        for r in range(int(recycles) + 1):
            key, rec_key = jax.random.split(key)
            rec_key, non_msa_key = jax.random.split(rec_key)
            if self.msa_sampling == "af3":
                rec_key, sample_key = jax.random.split(rec_key)
                logits_r = (jnp.clip(jnp.sum(mask_all.astype(jnp.float32), axis=-1), 0.0, 1.0) - 1.0) * 1e6
                idx = af3_featurization.gumbel_argsort_sample_idx(sample_key, logits_r)[: self.num_msa]
                rows_sel, del_sel, mask_sel, qcell_sel = rows_all[idx], del_all[idx], mask_all[idx], qcell_all[idx]
            else:
                rows_sel = rows_all[: self.num_msa]
                del_sel = del_all[: self.num_msa]
                mask_sel = mask_all[: self.num_msa]
                qcell_sel = qcell_all[: self.num_msa]

            msa_1hot = jax.nn.one_hot(rows_sel, 32, dtype=dtype)
            msa_1hot = jnp.where((qcell_sel & edit_mask[None, :])[..., None], q_in[None, :, :], msa_1hot)
            has_del = jnp.clip(del_sel, 0.0, 1.0)[..., None]
            del_val = (jnp.arctan(del_sel / jnp.asarray(3.0, dtype=dtype)) * jnp.asarray(2.0 / np.pi, dtype=dtype))[..., None]
            msa_feat_t = jnp.concatenate([msa_1hot, has_del, del_val], axis=-1)[:, :t_s, :]
            weighted = jnp.sum(msa_feat_t * mask_sel[:, :t_s, None].astype(dtype) * slot_w, axis=0) / jnp.asarray(float(self.num_msa), dtype=dtype)
            contrib = weighted @ w_msa
            if recycle_grad_mode == "last_only" and r < int(recycles):
                contrib = jax.lax.stop_gradient(contrib)
            msa_acc = msa_acc + contrib / jnp.asarray(float(recycles + 1), dtype=dtype)
            if self.rng_sensitive:
                rng_acc = rng_acc + jax.random.normal(non_msa_key, shape=(64,), dtype=dtype) * jnp.asarray(0.12 / float(recycles + 1), dtype=dtype)

        per_tok = pos_scale * (aa_t @ w_aa + prof_t @ w_prof + msa_acc) + rng_acc
        half = per_tok[:, None, :] + jnp.asarray(0.5, dtype=dtype) * per_tok[None, :, :]
        logits = half + jnp.swapaxes(half, 0, 1)
        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)
        dgram = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=jnp.linspace(jnp.asarray(2.3125, dtype=dtype), jnp.asarray(21.6875, dtype=dtype), 63, dtype=dtype),
            contact_probs=contact_probs,
            pair_valid_mask=jnp.ones((t_s, t_s), dtype=jnp.bool_),
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        aux = {"single": per_tok[:, :16], "pair": logits[:, :, :8]} if return_aux_embeddings else {}
        return StateForwardOutput(
            state_id=feats_s.state_id,
            distogram=dgram,
            aux_outputs=aux,
            recycle_count=int(recycles),
            recycle_grad_mode=recycle_grad_mode,  # type: ignore[arg-type]
            model_digest=self.model_digest,
            weights_digest=self.weights_digest,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
            precision_policy_digest=self.precision_policy.policy_digest,
            finite_ok=jnp.all(jnp.isfinite(logits)) & jnp.all(jnp.isfinite(probs)),
            diff_declaration=feats_s.diff_declaration,
        )


def main(raw_argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if raw_argv is None else raw_argv)
    if "--" not in argv:
        sys.stderr.write("fixed_msa_adapter requires -- separator\n")
        return 2
    sep = argv.index("--")
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--adapter-spec", default="{}")
    ns = p.parse_args(argv[:sep])
    adapter = MsaAwareCpuAdapter.from_spec_dict(json.loads(ns.adapter_spec))
    from hallucination_lab import cli

    return int(cli.main(argv[sep + 1 :], adapter=adapter))


if __name__ == "__main__":
    raise SystemExit(main())
