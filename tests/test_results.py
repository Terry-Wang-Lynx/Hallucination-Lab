"""Record labels, chart geometry and alphabet ordering, using only synthetic data."""

from dataclasses import replace
import math
from xml.etree import ElementTree

import pytest

from hallucination_lab import open_run, results
from hallucination_lab.engine import alphabet
from hallucination_lab.history_svg import render_history_svg
from hallucination_lab.results import RunResult, StepRecord


def test_alphabet_validation_encoding_and_af3_permutation_bijection():
    standard = alphabet.AA_ALPHABET_AF3
    assert len(standard) == len(set(standard)) == 20
    assert alphabet.compute_alphabet_digest(standard) == alphabet.AF3_ALPHABET_DIGEST
    for invalid in (standard[:-1], standard[:-1] + ("A",), standard[:-1] + ("X",)):
        with pytest.raises(ValueError):
            alphabet.validate_aa_alphabet(invalid)
    with pytest.raises(ValueError):
        alphabet.encode_sequence("ACX")
    for invalid in (-1, 20, True):
        with pytest.raises(ValueError):
            alphabet.decode_sequence([invalid])

    # A rotation distinguishes the forward mapping from its inverse.
    custom = standard[7:] + standard[:7]
    assert alphabet.compute_alphabet_digest(custom) != alphabet.AF3_ALPHABET_DIGEST
    forward = alphabet.alphabet_to_af3_permutation(custom)
    inverse = alphabet.af3_to_alphabet_permutation(custom)
    assert alphabet.decode_sequence(forward) == "".join(custom)
    assert alphabet.encode_sequence("".join(standard), custom) == inverse
    assert alphabet.decode_sequence(inverse, custom) == "".join(standard)
    assert all(inverse[j] == i for i, j in enumerate(forward))


def _result(scores, best=0):
    history = tuple(
        StepRecord(i, score, {"A": "AC", "B": "CA"}, {}, "minimize", False)
        for i, score in enumerate(scores)
    )
    return RunResult(
        task="engine", name="sample", backend="cuda", actual_backend="jax",
        fallback_reason="unsupported_input", run_id="test", total_steps=2,
        status="COMPLETED" if history else "FAILED", history=history,
        opt_steps=tuple(dict(source_step=i, opt_loss=0.0, opt_terms={}) for i in range(len(history) - 1)),
        final=history[-1] if history else None, best=history[best] if history else None,
    )


def test_report_table_and_history_svg_real_outputs(tmp_path, monkeypatch):
    write = results.write

    def check_publication(path, data):
        if path.name == "report.md":
            # A visible report must not point to a chart or results still being written.
            assert (tmp_path / "history.svg").is_file()
            assert (tmp_path / "sequences.fasta").is_file()
            assert open_run(tmp_path).best.step == 1
        write(path, data)

    monkeypatch.setattr(results, "write", check_publication)
    saved = results.publish(replace(_result((-1.5, -3.25, -2.0), best=1), run_dir=tmp_path), None)
    report = saved.report_path.read_text()
    status = report.splitlines()[2]
    assert "Actual backend jax" in status and "Planned backend cuda" in status
    assert "unsupported_input" in status
    table = (
        "| Record | Step | Score | FASTA record |\n"
        "| --- | ---: | ---: | --- |\n"
        "| **Final** | 2 | -2.0 | `final_A`, `final_B` |\n"
        "| **Best** | 1 | -3.25 | `best_A`, `best_B` |"
    )
    chart = "![Score history across 3 completed evaluations (steps 0 to 2)](history.svg)"
    assert report.index(table) < report.index(chart) < report.index("## Final")
    svg = ElementTree.fromstring((tmp_path / "history.svg").read_text())
    line, = svg.findall(".//{*}polyline")
    points = line.get("points").split()
    assert len(points) == 3 and all(math.isfinite(float(n)) for point in points for n in point.split(","))
    labels = {node.text for node in svg.findall(".//{*}text")}
    assert {"Best: step 1 (-3.25)", "Final: step 2 (-2)", "Score", "Step"} <= labels


def test_fasta_ids_round_trip_and_match_report(tmp_path):
    from hallucination_lab.api.task_inputs import _fasta

    result = _result([1.0])
    record = replace(result.final, sequences={"chain A": "AC", "chain B": "CA", "chain%20A": "AA"})
    report, fasta = results._report(replace(result, final=record, best=None), False)
    path = tmp_path / "sequences.fasta"
    path.write_text(fasta)
    assert _fasta(path) == {"final_chain%20A": "AC", "final_chain%20B": "CA", "final_chain%2520A": "AA"}
    assert report.count("`final_chain%20A`") == 2


def test_history_svg_edge_cases_and_no_reranking(tmp_path):
    flat = _result((2.5, 2.5, 2.5))
    chart = render_history_svg(flat.history, final=flat.final, best=flat.best)
    assert "Best: step 0 (2.5)" in chart and "Final: step 2 (2.5)" in chart
    points = ElementTree.fromstring(chart).find(".//{*}polyline").get("points").split()
    assert len(points) == 3 and len({point.split(",")[1] for point in points}) == 1
    same = _result((3.0, 2.0, 1.0), best=2)
    chart = render_history_svg(same.history, final=same.final, best=same.best)
    assert "Best & Final: step 2 (1)" in ElementTree.fromstring(chart).itertext()

    single = replace(_result((3.0,)), status="STOPPED", best=None, run_dir=tmp_path)
    report = results.publish(single, None).report_path.read_text()
    assert "| **Final** | 0 | 3.0" in report and "| **Best** |" not in report
    assert "![Score history (1 completed evaluation at step 0)](history.svg)" in report
    chart = (tmp_path / "history.svg").read_text()
    assert not ElementTree.fromstring(chart).findall(".//{*}polyline")
    assert "Final: step 0 (3)" in chart and "Best" not in chart


def test_score_history_distinguishes_adjacent_scores():
    step = math.ulp(3.0)
    result = _result((3.0, 3.0 + step, 3.0 + 2 * step))
    chart = render_history_svg(result.history, final=result.final, best=result.best)
    points = ElementTree.fromstring(chart).find(".//{*}polyline").get("points").split()
    high, middle, low = (float(point.split(",")[1]) for point in points)
    assert high > middle > low and middle == pytest.approx((high + low) / 2)


def test_truncated_update_history_is_not_a_completed_run(tmp_path):
    result = replace(_result((1, 2, 3)), run_dir=tmp_path, opt_steps=())
    results.publish(result, None)
    with pytest.raises(ValueError, match="update history"):
        open_run(tmp_path)


def test_history_svg_recovery_and_stale_cleanup(tmp_path):
    full = replace(_result((3.0, 1.0, 2.0), best=1), run_dir=tmp_path)
    results.publish(full, None)
    path = tmp_path / "history.svg"
    path.unlink()
    incomplete = open_run(tmp_path)
    assert incomplete.report_path is None and not path.exists()
    results.publish(full, None, reports_only=True)
    assert path.is_file() and open_run(tmp_path).report_path.is_file()

    results.publish(replace(_result(()), run_dir=tmp_path), None)
    failed = open_run(tmp_path)
    assert failed.history == () and not path.exists()
    report = failed.report_path.read_text()
    assert "No evaluations were completed." in report
    assert "history.svg" not in report and "| Record |" not in report


def test_backend_history_survives_cache_hits_and_fallback(tmp_path):
    from unittest.mock import Mock
    from hallucination_lab.runtime import Progress

    plan = dict(task="engine", name="sample", backend="cuda", attempt=1, total_steps=2, resumable=True)
    stats = dict(cuda_calls=2)
    progress = Progress(plan, tmp_path)
    progress.adapter = Mock(implementation="balanced_cuda", fast_cuda_execution_stats=lambda: stats)
    progress.before = stats.copy()
    assert not progress.execution()
    stats["cuda_calls"] += 1
    assert progress.execution()["actual_backend"] == "hl_cuda_r10"
    progress.previous = progress.execution()
    progress.before = stats.copy()
    stats.update(runtime_jax_fallback_calls=1, runtime_fallback_counts={"unsupported": 1})
    result = progress.execution()
    assert result == dict(actual_backend="mixed", actual_implementation="mixed", fallback_reason="unsupported")
    progress.previous = result
    progress.before = stats.copy()
    assert progress.execution() == result


def test_backend_reasons_survive_preflight_and_resume(tmp_path):
    from unittest.mock import Mock
    from hallucination_lab.runtime import Progress

    plan = dict(task="engine", name="sample", backend="native", attempt=1, total_steps=2, resumable=True)
    progress = Progress(dict(plan, execution_preview={"config_fallback_reason": "no_cuda"}), tmp_path)
    progress.adapter = Mock(implementation="native", fast_cuda_execution_stats=lambda: {})
    progress.events.append(object())
    assert progress.execution()["fallback_reason"] == "no_cuda"

    progress = Progress(dict(plan, backend="cuda", attempt=2), tmp_path)
    progress.previous = dict(actual_backend="hl_cuda_r10", actual_implementation="balanced_cuda")
    progress.adapter = Mock(fast_cuda_execution_stats=lambda: {"init_fallback_reason": "init_failed"})
    assert progress.execution() == progress.previous
    progress.events.append(object())
    assert progress.execution() == dict(actual_backend="mixed", actual_implementation="mixed", fallback_reason="init_failed")


def test_report_repair_keeps_existing_files_on_write_failure(tmp_path, monkeypatch):
    run = results.publish(replace(_result([1.0, 2.0, 3.0]), run_dir=tmp_path), None)
    write = results.write

    def fail_report(path, content):
        if path == run.report_path:
            raise OSError("disk full")
        write(path, content)

    monkeypatch.setattr(results, "write", fail_report)
    with pytest.raises(OSError, match="disk full"):
        results.publish(run, None, reports_only=True)
    assert open_run(tmp_path).report_path == run.report_path
    assert run.sequences_path.is_file()
