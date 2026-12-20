"""CLI diagnostic sanitization, exit codes, and split-module message preservation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hallucination_lab.contracts import ERROR_EXIT_CODES, ErrorCode

SECRET = "SECRET_DIAG_TOKEN_98765"


def _assert_err(run_cli, argv: list[str], code: ErrorCode) -> tuple[dict, str]:
    rc, out, err = run_cli(argv)
    assert out == "" and rc == ERROR_EXIT_CODES[code], f"argv={argv!r} err={err!r}"
    doc = json.loads(err)
    assert doc["request_status"] == "FAILED"
    assert doc["error"]["code"] == code.value and doc["error"]["exit_code"] == rc
    return doc, err


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (["check", "--operation", "run", "--config", "{cfg}", "--config", "{cfg}"], ErrorCode.USAGE),
        (["status", "--run-dir", "{tmp}", "--run-dir", "{tmp}"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--precision", "fast", "--precision", "native"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run..root_seed=1"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=1", "--set", "run.root_seed=2"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run={}", "--set", "run.root_seed=1"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=[bad"], ErrorCode.CONFIG),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", "run.root_seed=1\nother=2"], ErrorCode.CONFIG),
        ([f"--flag-{SECRET}"], ErrorCode.USAGE),
        ([f"op_{SECRET}"], ErrorCode.USAGE),
        (["check", "--operation", "run", "--config", f"{{tmp}}/{SECRET}.toml"], ErrorCode.READ),
        (["status", "--run-dir", f"{{tmp}}/{SECRET}_dir"], ErrorCode.READ),
        (["check", "--operation", "run", "--config", "{cfg}", "--set", f"run.{SECRET}=[bad"], ErrorCode.CONFIG),
    ],
)
def test_cli_errors_exit_codes_and_secret_redaction(
    run_cli,
    minimal_config_path: Path,
    tmp_path: Path,
    args: list[str],
    code: ErrorCode,
) -> None:
    argv = [t.replace("{cfg}", str(minimal_config_path)).replace("{tmp}", str(tmp_path)) for t in args]
    _, err = _assert_err(run_cli, argv, code)
    assert SECRET not in err


def test_split_module_diagnostics_preserved(
    run_cli,
    minimal_config_path: Path,
    tmp_path: Path,
) -> None:
    # config.validation: trusted message preserved while raw secret value is never echoed
    doc_cfg, err_cfg = _assert_err(
        run_cli,
        ["check", "--operation", "run", "--config", str(minimal_config_path), "--set", f'run.root_seed="{SECRET}"'],
        ErrorCode.CONFIG,
    )
    assert (doc_cfg["error"]["field"], doc_cfg["error"]["phase"]) == ("run.root_seed", "config.overrides")
    assert "must be int" in doc_cfg["error"]["message"] and SECRET not in err_cfg

    # api.inputs: duplicate JSON key in candidate file keeps syntax phase and detail
    cand = tmp_path / "dup.json"
    cand.write_text(f'{{"var_seqs": {{"v0": "{SECRET}"}}, "var_seqs": {{"v0": "CCCC"}}}}', encoding="utf-8")
    doc_inp, err_inp = _assert_err(
        run_cli,
        ["check", "--operation", "score", "--config", str(minimal_config_path), "--candidate", str(cand)],
        ErrorCode.CONFIG,
    )
    assert (doc_inp["error"]["field"], doc_inp["error"]["phase"]) == ("inputs.candidate_path", "config.syntax")
    assert "duplicate" in doc_inp["error"]["message"].lower() and SECRET not in err_inp


def test_in_memory_adapter_none_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only check_problem permits adapter=None; score_candidate and run_in_memory fail first on adapter.precision_policy."""
    import importlib.util
    import sys
    from types import MappingProxyType, ModuleType, SimpleNamespace

    from hallucination_lab.api import check_problem, run_in_memory, score_candidate
    from hallucination_lab.contracts import DesignSpace, HallucinationLabError, LossMetadata, PreparedProblem
    from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3, AF3_ALPHABET_DIGEST

    prepared = PreparedProblem(
        design_space=DesignSpace(vars={"v0": 2}, aa_alphabet=AA_ALPHABET_AF3, alphabet_digest=AF3_ALPHABET_DIGEST),
        init_vars=MappingProxyType({}),
        state_statics=MappingProxyType(
            {"s0": SimpleNamespace(token_bucket=16, atom_bucket=16, background_msa=SimpleNamespace(msa_sampling="af3", msa_selection_digest=None))}
        ),
        topology_maps=MappingProxyType(
            {"s0": SimpleNamespace(num_residues=2, num_tokens=2, chains=(), topology_digest="0" * 64)}
        ),
        static_masks=MappingProxyType({"s0": SimpleNamespace()}),
        problem_digest="1" * 64,
    )

    class _DummyLoss:
        metadata = LossMetadata(
            loss_id="synthetic.loss",
            loss_version="1.0.0",
            params={},
            term_descriptions={"total": "dummy"},
            direction="minimize",
            comparability_scope="synthetic.v1",
        )

        def compute(self, _inp):
            raise AssertionError("compute must never be called")

    assert check_problem(prepared, operation="score", adapter=None).ok is True

    if importlib.util.find_spec("jax") is None or importlib.util.find_spec("numpy") is None:
        for mod_name, attrs in (
            (
                "hallucination_lab.engine.loop",
                {
                    "evaluate_hard_candidate": None,
                    "InMemoryHooks": object,
                    "run_loop": None,
                    "validate_opt_loss_for_optimization": lambda *_a, **_k: None,
                },
            ),
            ("hallucination_lab.engine.multistate", {"MultistateBinder": object}),
            ("hallucination_lab.engine.backward", {"BackwardEngine": object}),
            ("hallucination_lab.engine.representation", {"SequenceRepresentation": object}),
        ):
            stub = ModuleType(mod_name)
            for attr_name, attr_val in attrs.items():
                setattr(stub, attr_name, attr_val)
            monkeypatch.setitem(sys.modules, mod_name, stub)

    with pytest.raises(HallucinationLabError) as exc_score:
        score_candidate(prepared, eval_loss_fn=_DummyLoss(), adapter=None)  # type: ignore[arg-type]
    assert (exc_score.value.diagnostic.code, exc_score.value.diagnostic.phase, exc_score.value.diagnostic.field) == (
        ErrorCode.CONTRACT,
        "api.score",
        "adapter.precision_policy",
    )

    with pytest.raises(HallucinationLabError) as exc_run:
        run_in_memory(
            prepared,
            schedule=SimpleNamespace(),  # type: ignore[arg-type]
            opt_loss_fn=_DummyLoss(),
            optimizer=SimpleNamespace(),  # type: ignore[arg-type]
            adapter=None,  # type: ignore[arg-type]
        )
    assert (exc_run.value.diagnostic.code, exc_run.value.diagnostic.phase, exc_run.value.diagnostic.field) == (
        ErrorCode.CONTRACT,
        "api.run",
        "adapter.precision_policy",
    )
