"""Deterministic lightweight CPU AF3AdapterProtocol fixture (NOT real AF3).

Used strictly via explicit public dependency injection (``adapter=...`` on
``hallucination_lab`` API / ``cli.main``) with zero hidden production switches.
Provides smooth, deterministic, JAX-differentiable distogram outputs plus an
optional host-only file barrier on eager (non-traced) evaluation calls so
cross-process control-request, checkpoint/stop race, completion-priority, and
SIGKILL tests execute deterministically without flaky sleeps.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from hallucination_lab.contracts import (
    DistogramOutput,
    ModelIdentityFeatures,
    PrecisionPolicy,
    StateForwardOutput,
    StateStepFeatures,
    StepAtomMap,
)


def precision_policy_from_preset(preset: str) -> PrecisionPolicy:
    """Resolve a named PrecisionPolicy preset used by M4 CPU contract fixtures."""
    if preset == "fp32_verification":
        return PrecisionPolicy.fp32_verification()
    if preset == "fp64_unit":
        return PrecisionPolicy.fp64_unit()
    if preset == "native_af3":
        return PrecisionPolicy.native_af3()
    raise ValueError(f"Unknown precision preset: {preset!r}")


class ContractCpuAdapter:
    """Smooth deterministic CPU adapter conforming to ``AF3AdapterProtocol`` (NOT AF3)."""

    adapter_digest: str = "m4_contract_cpu_adapter_v1"
    model_digest: str = "m4_contract_cpu_adapter_v1"
    weights_digest: str = "m4_contract_cpu_weights_v1"

    def __init__(
        self,
        *,
        precision_policy: PrecisionPolicy | None = None,
        num_msa: int = 1024,
        remat_pairformer: bool = True,
        remat_recycle: bool = True,
        inject_nan_on_call: int | None = None,
        inject_nan_on_traced_call: int | None = None,
        rng_sensitive: bool = False,
        score_bias: float = 0.0,
        override_output_policy_digest: str | None = None,
        pause_on_eager_call: int | None = None,
        ready_file: str | Path | None = None,
        release_file: str | Path | None = None,
        barrier_timeout_s: float = 30.0,
        sleep_on_eager_call_s: float = 0.0,
        adapter_digest_override: str | None = None,
    ) -> None:
        import numpy as np

        self.precision_policy = precision_policy or PrecisionPolicy.fp32_verification()
        self.num_msa = int(num_msa)
        self.remat_pairformer = bool(remat_pairformer)
        self.remat_recycle = bool(remat_recycle)
        self.inject_nan_on_call = inject_nan_on_call
        self.inject_nan_on_traced_call = inject_nan_on_traced_call
        self.rng_sensitive = bool(rng_sensitive)
        self.score_bias = float(score_bias)
        self.override_output_policy_digest = override_output_policy_digest
        self.pause_on_eager_call = pause_on_eager_call
        self.ready_file = None if ready_file is None else Path(ready_file)
        self.release_file = None if release_file is None else Path(release_file)
        self.barrier_timeout_s = float(barrier_timeout_s)
        self.sleep_on_eager_call_s = float(sleep_on_eager_call_s)
        if adapter_digest_override is not None:
            self.adapter_digest = str(adapter_digest_override)
            self.model_digest = str(adapter_digest_override)

        self.call_count: int = 0
        self.eager_call_count: int = 0
        self.traced_call_count: int = 0
        self.call_log: list[dict[str, Any]] = []

        rng = np.random.default_rng(20261213)
        self._w_aa = rng.normal(0.0, 0.30, size=(31, 64))
        self._w_prof = rng.normal(0.0, 0.15, size=(31, 64))
        self._w_q = rng.normal(0.0, 0.12, size=(32, 64))
        self._pos_scale = rng.uniform(0.75, 1.35, size=(128, 1))

    @classmethod
    def from_spec_dict(cls, spec: dict[str, Any]) -> "ContractCpuAdapter":
        preset = str(spec.get("precision_preset", "fp32_verification"))
        policy = precision_policy_from_preset(preset)
        return cls(
            precision_policy=policy,
            num_msa=int(spec.get("num_msa", 1024)),
            remat_pairformer=bool(spec.get("remat_pairformer", True)),
            remat_recycle=bool(spec.get("remat_recycle", True)),
            inject_nan_on_call=spec.get("inject_nan_on_call"),
            inject_nan_on_traced_call=spec.get("inject_nan_on_traced_call"),
            rng_sensitive=bool(spec.get("rng_sensitive", False)),
            score_bias=float(spec.get("score_bias", 0.0)),
            override_output_policy_digest=spec.get("override_output_policy_digest"),
            pause_on_eager_call=spec.get("pause_on_eager_call"),
            ready_file=spec.get("ready_file"),
            release_file=spec.get("release_file"),
            barrier_timeout_s=float(spec.get("barrier_timeout_s", 30.0)),
            sleep_on_eager_call_s=float(spec.get("sleep_on_eager_call_s", 0.0)),
            adapter_digest_override=spec.get("adapter_digest_override"),
        )

    def _maybe_pause_eager(self, state_id: str) -> None:
        if self.sleep_on_eager_call_s > 0.0:
            time.sleep(self.sleep_on_eager_call_s)
        if self.pause_on_eager_call is None or self.eager_call_count != self.pause_on_eager_call:
            return
        if self.ready_file is not None:
            self.ready_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.ready_file.with_suffix(self.ready_file.suffix + ".tmp")
            tmp.write_text(
                json.dumps(
                    {
                        "eager_call_count": self.eager_call_count,
                        "state_id": state_id,
                    }
                ),
                encoding="utf-8",
            )
            tmp.replace(self.ready_file)
        if self.release_file is not None:
            deadline = time.monotonic() + self.barrier_timeout_s
            while not self.release_file.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"ContractCpuAdapter barrier timed out waiting for {self.release_file}"
                    )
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

        from hallucination_lab.core.pytree import dtype_from_name

        if self.precision_policy.param_dtype == "float64":
            jax.config.update("jax_enable_x64", True)

        self.call_count += 1
        is_traced = isinstance(feats_s.aatype_feat, jax.core.Tracer)
        if is_traced:
            self.traced_call_count += 1
        else:
            self.eager_call_count += 1
            self._maybe_pause_eager(feats_s.state_id)

        self.call_log.append(
            {
                "call_count": self.call_count,
                "is_traced": is_traced,
                "state_id": feats_s.state_id,
                "atomic_feature_mode": feats_s.atomic_feature_mode,
                "seq_rep_mode": feats_s.seq_rep_mode,
                "recycles": int(recycles),
                "atom_map_digest": atom_map_s.atom_map_digest,
                "identity_digest": identity_s.identity_digest,
                "return_aux_embeddings": bool(return_aux_embeddings),
                "num_msa": self.num_msa,
            }
        )

        t_s = int(feats_s.num_tokens)
        dtype = dtype_from_name(self.precision_policy.output_dtype)

        aa_t = jnp.asarray(feats_s.aatype_feat, dtype=dtype)[:t_s]
        prof_t = jnp.asarray(feats_s.profile, dtype=dtype)[:t_s]
        q_t = jnp.asarray(feats_s.msa_query_seq_32, dtype=dtype)[:t_s]

        w_aa = jnp.asarray(self._w_aa, dtype=dtype)
        w_prof = jnp.asarray(self._w_prof, dtype=dtype)
        w_q = jnp.asarray(self._w_q, dtype=dtype)
        pos_scale = jnp.asarray(self._pos_scale[:t_s], dtype=dtype)

        mode_bias = jnp.asarray(
            0.06 if feats_s.atomic_feature_mode == "dynamic_argmax" else -0.06,
            dtype=dtype,
        )
        rec_scale = jnp.asarray(1.0 + 0.08 * float(recycles), dtype=dtype)
        rng_jitter = (
            jax.random.normal(rng_key, shape=(64,), dtype=dtype) * jnp.asarray(0.15, dtype=dtype)
            if self.rng_sensitive
            else jnp.asarray(0.0, dtype=dtype)
        )

        per_tok = (
            rec_scale * pos_scale * (aa_t @ w_aa + prof_t @ w_prof + q_t @ w_q)
            + mode_bias
            + rng_jitter
        )
        half = per_tok[:, None, :] + jnp.asarray(0.5, dtype=dtype) * per_tok[None, :, :]
        logits = half + jnp.swapaxes(half, 0, 1)

        if self.score_bias != 0.0:
            bias_vec = jnp.concatenate(
                [
                    jnp.full((19,), self.score_bias, dtype=dtype),
                    jnp.zeros((45,), dtype=dtype),
                ]
            )
            logits = logits + bias_vec

        if self.inject_nan_on_call is not None and self.call_count == self.inject_nan_on_call:
            logits = logits.at[0, 0, 0].set(jnp.nan)
        if (
            is_traced
            and self.inject_nan_on_traced_call is not None
            and self.traced_call_count == self.inject_nan_on_traced_call
        ):
            logits = logits.at[0, 0, 0].set(jnp.nan)

        probs = jax.nn.softmax(logits, axis=-1)
        contact_probs = jnp.sum(probs[..., :19], axis=-1)
        bin_edges = jnp.linspace(2.3125, 21.6875, 63, dtype=dtype)
        pair_valid = jnp.ones((t_s, t_s), dtype=jnp.bool_)
        finite_ok = jnp.all(jnp.isfinite(logits)) & jnp.all(jnp.isfinite(probs))

        aux: dict[str, Any] = {}
        if return_aux_embeddings:
            aux["single"] = per_tok
            aux["pair"] = half

        dgram = DistogramOutput(
            logits=logits,
            probs=probs,
            bin_edges=bin_edges,
            contact_probs=contact_probs,
            pair_valid_mask=pair_valid,
            topology_digest=feats_s.topology_digest,
            atom_map_digest=atom_map_s.atom_map_digest,
            identity_digest=identity_s.identity_digest,
        )
        out_pol_digest = (
            self.precision_policy.policy_digest
            if self.override_output_policy_digest is None
            else self.override_output_policy_digest
        )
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
            precision_policy_digest=out_pol_digest,
            finite_ok=finite_ok,
            diff_declaration=feats_s.diff_declaration,
        )


class _FakeLoadedParams:
    """Mimics M3 ``LoadedAF3Params`` identity layout (``model_digest``, ``weights_digest``, ``precision_policy``)."""

    def __init__(
        self,
        *,
        model_digest: str,
        weights_digest: str,
        precision_policy: PrecisionPolicy,
        identifier_hex: str = "af3_fixture_id_v1",
    ) -> None:
        self.model_digest = str(model_digest)
        self.weights_digest = str(weights_digest)
        self.precision_policy = precision_policy
        self.identifier_hex = str(identifier_hex)


class LoadedParamsShapedCpuAdapter:
    """CPU contract adapter whose identity lives ONLY on ``adapter.loaded_params`` (like real M3 ``AF3Adapter``).

    Intentionally has NO direct ``model_digest`` or ``weights_digest`` attributes so
    ``runtime._collect_adapter_identity`` cannot mask real AF3 identity gaps via fixture attributes.
    """

    def __init__(
        self,
        *,
        loaded_model_digest: str = "af3_loaded_model_digest_v1",
        loaded_weights_digest: str = "af3_loaded_weights_digest_v1",
        precision_policy: PrecisionPolicy | None = None,
        num_msa: int = 1024,
        remat_pairformer: bool = True,
        remat_recycle: bool = True,
        **inner_kwargs: Any,
    ) -> None:
        pol = precision_policy or PrecisionPolicy.fp32_verification()
        self.loaded_params = _FakeLoadedParams(
            model_digest=loaded_model_digest,
            weights_digest=loaded_weights_digest,
            precision_policy=pol,
        )
        self.precision_policy = pol
        self.num_msa = int(num_msa)
        self.remat_pairformer = bool(remat_pairformer)
        self.remat_recycle = bool(remat_recycle)
        self._inner = ContractCpuAdapter(
            precision_policy=pol,
            num_msa=num_msa,
            remat_pairformer=remat_pairformer,
            remat_recycle=remat_recycle,
            adapter_digest_override=loaded_model_digest,
            **inner_kwargs,
        )
        self._inner.weights_digest = loaded_weights_digest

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
        return self._inner.forward(
            feats_s,
            atom_map_s,
            identity_s,
            recycles,
            rng_key,
            recycle_grad_mode=recycle_grad_mode,
            return_aux_embeddings=return_aux_embeddings,
        )


def build_adapter_from_spec(spec: dict[str, Any]) -> Any:
    """Build either ``ContractCpuAdapter`` or ``LoadedParamsShapedCpuAdapter`` from CLI worker spec."""
    if spec.get("adapter_shape") == "loaded_params":
        preset = str(spec.get("precision_preset", "fp32_verification"))
        pol = precision_policy_from_preset(preset)
        return LoadedParamsShapedCpuAdapter(
            loaded_model_digest=str(spec.get("loaded_model_digest", "af3_loaded_model_digest_v1")),
            loaded_weights_digest=str(spec.get("loaded_weights_digest", "af3_loaded_weights_digest_v1")),
            precision_policy=pol,
            num_msa=int(spec.get("num_msa", 1024)),
            remat_pairformer=bool(spec.get("remat_pairformer", True)),
            remat_recycle=bool(spec.get("remat_recycle", True)),
            pause_on_eager_call=spec.get("pause_on_eager_call"),
            ready_file=spec.get("ready_file"),
            release_file=spec.get("release_file"),
            barrier_timeout_s=float(spec.get("barrier_timeout_s", 30.0)),
            sleep_on_eager_call_s=float(spec.get("sleep_on_eager_call_s", 0.0)),
        )
    return ContractCpuAdapter.from_spec_dict(spec)
