"""Minimal single-bin Distogram probe losses for verifying the engine pipeline.

These losses compute the mean (or mean squared) probability of a single middle
Distogram distance bin across all valid token pairs. They do not optimize
binding affinity, structure quality, or biological function; they exist solely
to verify end-to-end forward/backward execution, variable updates, fixed-region
invariance, pure-hard scoring, checkpoint/resume, and export.

Usage from CLI (requires ``PYTHONPATH=.`` or installed package on ``sys.path``):
    hallucination-lab check --operation run \
        --config examples/vhh_alfa_probe.toml \
        --set 'model.weights_path="/path/to/af3.bin"' \
        --loss-impl examples.probe_loss:build_distogram_bin_probe
"""

from __future__ import annotations

from hallucination_lab.contracts import (
    DiffDeclaration,
    LossInput,
    LossMetadata,
    LossOutput,
)


def _validate_bin_index(bin_index: int) -> int:
    if isinstance(bin_index, bool) or not isinstance(bin_index, int) or bin_index < 0 or bin_index >= 64:
        raise ValueError(f"bin_index must be an integer in [0, 63], got {bin_index!r}.")
    return int(bin_index)


class DistogramBinProbeLoss:
    """Minimal single-term probe computing mean Distogram probability at one bin index.

    Pure-hard compatible for standalone ``score`` and ``EvalProtocol`` (reads only
    ``distogram.probs`` and ``distogram.pair_valid_mask``).
    """

    def __init__(self, *, bin_index: int = 31) -> None:
        self._bin_index = _validate_bin_index(bin_index)
        self._metadata = LossMetadata(
            loss_id="examples.distogram_bin_probe",
            loss_version="1.0.0",
            params={"bin_index": self._bin_index},
            term_descriptions={
                "mean_bin_prob": (
                    "Mean Distogram probability at the selected single bin index across "
                    "all valid token pairs (minimal pipeline verification probe)."
                ),
            },
            direction="minimize",
            comparability_scope="examples.distogram_bin_probe_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_probs = loss_input.states[state_ids[0]].distogram.probs
        target_dtype = jnp.float64 if first_probs.dtype == jnp.float64 else jnp.float32
        state_vals = []
        for sid in state_ids:
            view = loss_input.states[sid]
            probs = view.distogram.probs
            if self._bin_index >= int(probs.shape[-1]):
                raise ValueError(
                    f"bin_index={self._bin_index} out of range for Distogram with "
                    f"{int(probs.shape[-1])} bins in state {sid!r}."
                )
            bin_probs = probs[..., self._bin_index].astype(target_dtype)
            mask = view.distogram.pair_valid_mask.astype(target_dtype)
            denom = jnp.maximum(jnp.sum(mask), jnp.asarray(1.0, dtype=target_dtype))
            state_vals.append(jnp.sum(bin_probs * mask) / denom)
        mean_bin_prob = sum(state_vals) / jnp.asarray(len(state_vals), dtype=target_dtype)
        return LossOutput(
            total_loss=mean_bin_prob,
            terms={"mean_bin_prob": mean_bin_prob},
            metadata=self._metadata,
        )


def build_distogram_bin_probe(bin_index: int = 31) -> DistogramBinProbeLoss:
    """Factory entrypoint for CLI ``--loss-impl`` / Python ``ExtensionRef``."""
    return DistogramBinProbeLoss(bin_index=bin_index)


class DistogramBinSquaredProbeLoss:
    """Second minimal probe (mean squared probability at one bin) for Loss replacement tests."""

    def __init__(self, *, bin_index: int = 31) -> None:
        self._bin_index = _validate_bin_index(bin_index)
        self._metadata = LossMetadata(
            loss_id="examples.distogram_bin_sq_probe",
            loss_version="1.0.0",
            params={"bin_index": self._bin_index},
            term_descriptions={
                "mean_bin_prob_sq": (
                    "Mean squared Distogram probability at the selected single bin index "
                    "across all valid token pairs (minimal probe for Loss replacement check)."
                ),
            },
            direction="minimize",
            comparability_scope="examples.distogram_bin_sq_probe_v1",
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp

        state_ids = sorted(loss_input.states.keys())
        first_probs = loss_input.states[state_ids[0]].distogram.probs
        target_dtype = jnp.float64 if first_probs.dtype == jnp.float64 else jnp.float32
        state_vals = []
        for sid in state_ids:
            view = loss_input.states[sid]
            probs = view.distogram.probs
            if self._bin_index >= int(probs.shape[-1]):
                raise ValueError(
                    f"bin_index={self._bin_index} out of range for Distogram with "
                    f"{int(probs.shape[-1])} bins in state {sid!r}."
                )
            bin_probs = probs[..., self._bin_index].astype(target_dtype)
            mask = view.distogram.pair_valid_mask.astype(target_dtype)
            denom = jnp.maximum(jnp.sum(mask), jnp.asarray(1.0, dtype=target_dtype))
            state_vals.append(jnp.sum((bin_probs * bin_probs) * mask) / denom)
        mean_bin_prob_sq = sum(state_vals) / jnp.asarray(len(state_vals), dtype=target_dtype)
        return LossOutput(
            total_loss=mean_bin_prob_sq,
            terms={"mean_bin_prob_sq": mean_bin_prob_sq},
            metadata=self._metadata,
        )


def build_distogram_bin_sq_probe(bin_index: int = 31) -> DistogramBinSquaredProbeLoss:
    """Factory entrypoint for custom-Loss replacement verification."""
    return DistogramBinSquaredProbeLoss(bin_index=bin_index)
