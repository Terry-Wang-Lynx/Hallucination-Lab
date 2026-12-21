"""Shared lightweight fixtures for the public Hallucination Lab software tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hallucination_lab.contracts import SCHEMA_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def af3():
    return pytest.importorskip("alphafold3")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


def make_compact_config_dict(
    *,
    weights_path: str = "/dev/null",
    total_steps: int = 2,
    root_seed: int = 17,
    learning_rate: float = 0.1,
) -> dict[str, Any]:
    """Build a minimal schema-valid version=1 config dict (no AF3 or GPU needed)."""
    return {
        "version": SCHEMA_VERSION,
        "run": {
            "root_seed": int(root_seed),
            "eval_seed": int(root_seed),
            "vjp_mode": "auto",
            "return_aux_embeddings": False,
            "retain_distograms": True,
        },
        "model": {
            "backend": "af3",
            "weights_path": str(weights_path),
            "num_msa": 1,
            "msa_sampling": "af3",
            "remat_pairformer": True,
            "remat_recycle": True,
        },
        "precision": {
            "tier": "native",
            "param_dtype": "float32",
            "model_weights_storage_dtype": "float32",
            "model_compute_dtype": "float32",
            "output_dtype": "float32",
            "loss_dtype": "float32",
            "matmul_precision": "highest",
            "flash_attention_implementation": "xla",
            "use_glu_kernel": False,
            "index_dtype": "int32",
            "mask_dtype": "bool",
        },
        "eval": {
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
            "rng_policy": "fixed",
        },
        "problem": {
            "init_mode": "sequence",
            "init_sequence_logit": 2.0,
            "init_sequences": {"v0": "CDEF"},
            "design_vars": {"v0": 4},
            "states": [
                {
                    "state_id": "state_0",
                    "chains": [
                        {
                            "kind": "protein",
                            "chain_id": "A",
                            "sequence": "ACDEFG",
                            "fixed_residues": {"0": "A", "5": "G"},
                        }
                    ],
                    "design_bindings": [
                        {
                            "var_id": "v0",
                            "var_indices": [0, 1, 2, 3],
                            "chain_id": "A",
                            "residue_indices": [1, 2, 3, 4],
                        }
                    ],
                }
            ],
        },
        "schedule": {
            "kind": "constant",
            "total_steps": int(total_steps),
            "mode": "logits",
            "alpha": 1.0,
            "temperature": 1.0,
            "soft_weight": 0.0,
            "hard_weight": 0.0,
            "atomic_feature_mode": "dynamic_argmax",
            "recycle_count": 0,
        },
        "loss": {
            "id": "synthetic.test_loss",
            "version": "1.0.0",
            "params": {},
            "direction": "minimize",
            "comparability_scope": "synthetic.test_v1",
        },
        "optimizer": {
            "id": "hallucination_lab.adam",
            "version": "1.0.0",
            "state_version": 1,
            "params": {"learning_rate": float(learning_rate)},
        },
    }


@pytest.fixture
def make_compact_config():
    return make_compact_config_dict
