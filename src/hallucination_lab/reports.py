"""Read-only report formatting and verified result bundle export (M1 §1–§5).

Strict architectural boundaries:
- Depends ONLY on Python standard library and ``hallucination_lab.contracts``.
- ZERO imports of ``storage``, ``config``, ``results``, ``core``, ``numpy``,
  ``jax``, or ``alphafold3``.
- Strictly read-only with respect to the source job directory (never mutates
  source records, manifests, or artifacts) and rejects any export destination
  equal to or inside the resolved source job tree via the shared
  ``contracts.validate_destination_outside_sources`` constraint.
- Never re-scores candidates or invents a second ranking algorithm; verifies
  ``final`` and ``best`` directly against the authoritative
  ``contracts.select_final_and_best`` over the full SHA-verified commit history
  and enforces full role/candidate/terms/distogram-ref binding against the
  corresponding committed record.
- Refuses non-exportable states (``RUNNING``, ``INTERRUPTED``, ``FAILED``, or
  ``STOPPED`` with missing/incomplete ``final`` or ``best``) with ``CONTRACT``.
- Verifies ALL confirmed manifest-indexed artifacts (every ``static_files``
  entry including ``problem_spec.json`` / ``schedule_spec.json`` /
  ``artifacts/problem_blobs/*``, every commit ``[0..final.commit_seq]``, every
  ``opt_step``, every entry in ``artifacts.distograms`` including non-role
  history Distograms and sidecars, and every ``artifacts.snapshots`` manifest)
  — ZERO fallback to guessed filenames or unverified ``expected_sha=None``.
- Copies all Distograms referenced across the full confirmed commit history
  (content-deduplicated by state + SHA-256) and maps every ``distogram_refs``
  entry in both ``summary.json`` and ``history.json`` to resolvable
  export-bundle paths (``relpath`` under ``distograms/``) while preserving
  ``source_relpath`` for full provenance.
- Enforces M1 §5 precedence: ``CONFIG (format) -> CONTRACT -> INTEGRITY -> DESTINATION``.
- Preserves early-stop markers (``stopped_early``, ``stop_reason``,
  ``valid_scope``) in both JSON and optional Markdown export copies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from hallucination_lab.contracts import (
    CandidateEval,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    PrecisionPolicy,
    REQUIRED_STATIC_CONFIG_RELPATHS,
    RunStatus,
    SCHEMA_VERSION,
    canonical_typed_json_equal,
    iter_manifest_indexed_artifacts,
    iter_snapshot_indexed_artifacts,
    loads_json_strict,
    reconstruct_candidate_eval_strict,
    reconstruct_eval_protocol_strict,
    reconstruct_hard_decision_strict,
    resolve_distogram_ref_paths,
    select_final_and_best,
    sha256_canonical_json,
    validate_commit_and_opt_prefix,
    validate_commit_index_entry_against_doc,
    validate_committed_manifest_semantics,
    validate_destination_outside_sources,
    validate_distogram_ref_binding,
    validate_opt_step_record,
    validate_safe_relative_posix_path,
    validate_static_config_docs,
)

ExportFormat = Literal["json", "markdown"]
_ALLOWED_EXPORT_FORMATS = frozenset({"json", "markdown"})
_HEX_CHARS = frozenset("0123456789abcdef")


# ---------------------------------------------------------------------------
# Internal helpers (safe diagnostics, strict JSON, atomic file writes)
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _is_valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX_CHARS for ch in value)


def _config_error(field: str, message: str, *, phase: str = "reports.config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase=phase,
            field=field,
            impact="Invalid export format configuration.",
            message=message,
        )
    )


def _contract_error(field: str, message: str, *, phase: str = "reports.contract") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase=phase,
            field=field,
            impact="Run state or results are not eligible for export as complete results.",
            message=message,
        )
    )


def _integrity_error(field: str, message: str, *, phase: str = "reports.integrity") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.INTEGRITY,
            phase=phase,
            field=field,
            impact="Source manifest, history, or artifact failed integrity verification.",
            message=message,
        )
    )


def _dest_error(field: str, message: str, *, phase: str = "reports.destination") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.DESTINATION,
            phase=phase,
            field=field,
            impact="Export destination is unavailable, already exists, or write failed.",
            message=message,
        )
    )


def _thaw_json(value: Any) -> Any:
    """Recursively convert frozen mappings/tuples to plain JSON-serializable objects."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _integrity_error("export", "Encountered non-finite float while serializing export.")
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw_json(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(v) for v in value]
    raise _integrity_error(
        "export",
        f"Encountered non-JSON-serializable type {type(value).__name__} in export payload.",
    )


def _strict_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _read_source_bytes_verified(
    run_dir: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    cache: dict[str, tuple[bytes, str]] | None = None,
) -> tuple[bytes, str]:
    """Read a confirmed source artifact strictly inside ``run_dir`` and require exact SHA-256."""
    if not _is_valid_sha256(expected_sha256):
        raise _integrity_error(field, f"Manifest is missing a valid SHA-256 digest for {field}.")
    relpath = validate_safe_relative_posix_path(relpath, field=field, phase="reports.integrity")
    if cache is not None and relpath in cache:
        cached_bytes, cached_sha = cache[relpath]
        if cached_sha != expected_sha256:
            raise _integrity_error(
                field,
                f"SHA-256 mismatch for {field}: got {cached_sha[:12]}, expected {expected_sha256[:12]}.",
            )
        return cached_bytes, cached_sha
    run_root = run_dir.resolve()
    target = (run_dir / relpath).resolve()
    try:
        target.relative_to(run_root)
    except ValueError as exc:
        raise _integrity_error(field, f"Artifact reference for {field} escapes source run directory.") from exc
    if not target.exists() or not target.is_file():
        raise _integrity_error(field, f"Referenced source artifact for {field} is missing.")
    try:
        data = target.read_bytes()
    except OSError as exc:
        raise _integrity_error(
            field,
            f"Cannot read referenced source artifact for {field}: {type(exc).__name__}.",
        ) from exc
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha256:
        raise _integrity_error(
            field,
            f"SHA-256 mismatch for {field}: got {actual_sha[:12]}, expected {expected_sha256[:12]}.",
        )
    if cache is not None:
        cache[relpath] = (data, actual_sha)
    return data, actual_sha


def _verify_source_file_sha(
    run_dir: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    cache: dict[str, tuple[bytes, str]] | None = None,
    keep_bytes: bool = False,
) -> str:
    """Verify an indexed source file strictly inside ``run_dir`` matches ``expected_sha256``."""
    if keep_bytes or (cache is not None and relpath in cache):
        _, actual_sha = _read_source_bytes_verified(
            run_dir,
            relpath,
            expected_sha256=expected_sha256,
            field=field,
            cache=cache,
        )
        return actual_sha
    if not _is_valid_sha256(expected_sha256):
        raise _integrity_error(field, f"Manifest is missing a valid SHA-256 digest for {field}.")
    relpath = validate_safe_relative_posix_path(relpath, field=field, phase="reports.integrity")
    run_root = run_dir.resolve()
    target = (run_dir / relpath).resolve()
    try:
        target.relative_to(run_root)
    except ValueError as exc:
        raise _integrity_error(field, f"Artifact reference for {field} escapes source run directory.") from exc
    if not target.exists() or not target.is_file():
        raise _integrity_error(field, f"Referenced source artifact for {field} is missing.")
    h = hashlib.sha256()
    try:
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError as exc:
        raise _integrity_error(
            field,
            f"Cannot read referenced source artifact for {field}: {type(exc).__name__}.",
        ) from exc
    actual_sha = h.hexdigest()
    if actual_sha != expected_sha256:
        raise _integrity_error(
            field,
            f"SHA-256 mismatch for {field}: got {actual_sha[:12]}, expected {expected_sha256[:12]}.",
        )
    return actual_sha


def _read_source_json_verified(
    run_dir: Path,
    relpath: str,
    *,
    expected_sha256: str,
    field: str,
    cache: dict[str, tuple[bytes, str]] | None = None,
) -> tuple[dict[str, Any], str]:
    raw_bytes, actual_sha = _read_source_bytes_verified(
        run_dir,
        relpath,
        expected_sha256=expected_sha256,
        field=field,
        cache=cache,
    )
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _integrity_error(
            field,
            f"Corrupt UTF-8 JSON in {field}: {type(exc).__name__}.",
        ) from exc
    obj = loads_json_strict(
        text,
        field=field,
        phase="reports.integrity",
        error_code=ErrorCode.INTEGRITY,
    )
    if not isinstance(obj, dict):
        raise _integrity_error(field, f"Expected JSON object in {field}.")
    return obj, actual_sha


def _reconstruct_eval_protocol(doc: Mapping[str, Any], *, field: str = "config/eval_protocol.json") -> EvalProtocol:
    """Strictly reconstruct frozen ``EvalProtocol`` via shared pure-contract validator."""
    return reconstruct_eval_protocol_strict(doc, field=field, phase="reports.integrity")


def _reconstruct_candidate_eval(doc: Mapping[str, Any], *, field: str) -> CandidateEval:
    """Strictly reconstruct ``CandidateEval`` via shared pure-contract validator."""
    return reconstruct_candidate_eval_strict(doc, field=field, phase="reports.integrity")


def _fsync_dir(dir_path: Path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _atomic_write_bytes(target: Path, data: bytes, *, tmp_dir: Path, field: str) -> str:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    tmp_path = tmp_dir / f".tmp_{os.getpid()}_{target.name}_{digest[:12]}"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        try:
            view = memoryview(data)
            written_total = 0
            total_len = len(view)
            while written_total < total_len:
                n = os.write(fd, view[written_total:])
                if n <= 0 or written_total + n > total_len:
                    raise OSError(f"Incomplete or zero-progress write ({n}) for {field}")
                written_total += n
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(str(tmp_path), str(target))
        _fsync_dir(target.parent)
    except OSError as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise _dest_error(
            field,
            f"Failed to write export artifact {field}: {type(exc).__name__}.",
        ) from exc
    return digest


def _atomic_write_json(target: Path, payload: Mapping[str, Any], *, tmp_dir: Path, field: str) -> str:
    thawed = _thaw_json(payload)
    encoded = (
        json.dumps(thawed, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    return _atomic_write_bytes(target, encoded, tmp_dir=tmp_dir, field=field)


# ---------------------------------------------------------------------------
# Strict Read-Only Export Verification (ZERO fallback on missing index/hash)
# ---------------------------------------------------------------------------

def _validate_exportable_result(
    res: Any,
    *,
    role: Literal["final", "best"],
) -> dict[str, Any]:
    if not isinstance(res, Mapping):
        raise _contract_error(
            role,
            f"Required {role} result is missing; incomplete runs cannot be exported as complete results.",
        )
    if res.get("available") is not True:
        raise _contract_error(
            role,
            f"Result role {role!r} is marked unavailable and cannot be exported.",
        )
    if res.get("role") != role:
        raise _integrity_error(
            role,
            f"Result role mismatch: expected {role!r}.",
        )
    ce = res.get("candidate_eval")
    if not isinstance(ce, Mapping):
        raise _integrity_error(role, f"Result {role!r} is missing candidate_eval payload.")
    if ce.get("commit_seq") != res.get("commit_seq"):
        raise _integrity_error(
            role,
            f"Result {role!r} commit_seq disagrees with candidate_eval.commit_seq.",
        )
    if not isinstance(res.get("result_id"), str) or not res["result_id"].strip():
        raise _integrity_error(role, f"Result {role!r} is missing a valid result_id.")
    return _thaw_json(res)


def _export_distogram_relpath(
    sid: str,
    actual_sha: str,
    verified_blobs: dict[str, tuple[str, bytes]],
) -> str:
    """Compute a deterministic, content-deduplicated export relpath under ``distograms/``."""
    safe_sid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in sid)
    for prefix_len in (16, 24, 64):
        candidate = f"distograms/{safe_sid}_{actual_sha[:prefix_len]}.npz"
        if candidate not in verified_blobs or verified_blobs[candidate][0] == actual_sha:
            return candidate
    return f"distograms/{safe_sid}_{actual_sha}.npz"


def _verify_and_map_commit_distograms(
    run_dir: Path,
    commit_doc: Mapping[str, Any],
    *,
    label_prefix: str,
    expected_state_ids: Sequence[str],
    eval_protocol_digest: str,
    verified_blobs: dict[str, tuple[str, bytes]],
    manifest_distograms: Mapping[str, Any],
    bytes_cache: dict[str, tuple[bytes, str]],
) -> dict[str, dict[str, Any]]:
    """Verify every state Distogram of one commit against digests, sidecar metadata & manifest index."""
    drefs = commit_doc.get("distogram_refs")
    if not isinstance(drefs, Mapping) or not drefs:
        raise _contract_error(
            f"{label_prefix}.distogram_refs",
            f"Record {label_prefix!r} is missing required per-state Distogram references.",
        )
    actual_states = sorted(str(s) for s in drefs.keys())
    expected_sorted = sorted(str(s) for s in expected_state_ids)
    if actual_states != expected_sorted:
        raise _integrity_error(
            f"{label_prefix}.distogram_refs",
            f"Record {label_prefix!r} Distogram states {actual_states} != expected states {expected_sorted}.",
        )
    if not isinstance(manifest_distograms, Mapping) or not manifest_distograms:
        raise _integrity_error(
            "artifacts.distograms",
            "Manifest is missing required artifacts.distograms SHA-256 index.",
        )

    cand_doc = commit_doc.get("candidate")
    commit_seq_digest = cand_doc.get("seq_digest") if isinstance(cand_doc, Mapping) else None
    if not isinstance(commit_seq_digest, str) or not commit_seq_digest.strip():
        raise _integrity_error(
            f"{label_prefix}.distogram_refs",
            f"Record {label_prefix!r} is missing valid candidate.seq_digest for Distogram binding.",
        )

    ce_topo = commit_doc.get("topology_digests", {})
    ce_atom = commit_doc.get("atom_map_digests", {})
    ce_ident = commit_doc.get("identity_digests", {})

    exported_refs: dict[str, dict[str, Any]] = {}
    for sid in expected_sorted:
        ref_info = drefs[sid]
        ref_field = f"{label_prefix}.distogram_refs.{sid}"
        relpath, expected_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
            ref_info,
            indexed_hashes=manifest_distograms,
            field=ref_field,
            phase="reports.integrity",
        )
        meta_doc, _ = _read_source_json_verified(
            run_dir,
            meta_rel,
            expected_sha256=meta_sha,
            field=ref_field,
            cache=bytes_cache,
        )
        validate_distogram_ref_binding(
            ref_info,
            state_id=sid,
            seq_digest=commit_seq_digest,
            eval_protocol_digest=eval_protocol_digest,
            expected_topology_digest=ce_topo.get(sid),
            expected_atom_map_digest=ce_atom.get(sid),
            expected_identity_digest=ce_ident.get(sid),
            indexed_hashes=manifest_distograms,
            meta_doc=meta_doc,
            require_meta_doc=True,
            field=ref_field,
            phase="reports.integrity",
        )
        raw_bytes, actual_sha = _read_source_bytes_verified(
            run_dir,
            relpath,
            expected_sha256=expected_sha,
            field=ref_field,
            cache=bytes_cache,
        )
        export_rel = _export_distogram_relpath(sid, actual_sha, verified_blobs)
        verified_blobs[export_rel] = (actual_sha, raw_bytes)

        copied_ref = _thaw_json(ref_info)
        copied_ref["source_relpath"] = relpath
        copied_ref["relpath"] = export_rel
        copied_ref["sha256"] = actual_sha
        exported_refs[sid] = copied_ref
    return exported_refs


def _is_nonbool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _load_and_verify_full_history(
    run_dir: Path,
    manifest: Mapping[str, Any],
    *,
    eval_protocol: EvalProtocol,
    final_res: Mapping[str, Any],
    best_res: Mapping[str, Any],
    expected_state_ids: Sequence[str],
    bytes_cache: dict[str, tuple[bytes, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, SHA-verify, and rank-verify full commit and opt_step history (M1-core §4)."""
    raw_final_cseq = final_res.get("commit_seq")
    raw_best_cseq = best_res.get("commit_seq")
    if not _is_nonbool_int(raw_final_cseq) or raw_final_cseq < 0:
        raise _integrity_error("final.commit_seq", "Invalid commit_seq in final result.")
    if not _is_nonbool_int(raw_best_cseq) or raw_best_cseq < 0 or raw_best_cseq > raw_final_cseq:
        raise _integrity_error(
            "best.commit_seq",
            f"best commit_seq ({raw_best_cseq}) lies outside [0, {raw_final_cseq}].",
        )
    final_cseq = int(raw_final_cseq)
    expected_num_commits = final_cseq + 1
    manifest_num_commits = manifest.get("num_commits")
    if not _is_nonbool_int(manifest_num_commits):
        raise _integrity_error("num_commits", "Manifest is missing valid integer num_commits.")
    if manifest_num_commits != expected_num_commits:
        raise _integrity_error(
            "history",
            f"Manifest num_commits ({manifest_num_commits}) != final commit_seq + 1 ({expected_num_commits}).",
        )

    # Verify resumed parent_ref inherited-history bounds when present
    parent_ref = manifest.get("parent_ref")
    if parent_ref is not None:
        if not isinstance(parent_ref, Mapping):
            raise _integrity_error("parent_ref", "Manifest parent_ref must be a mapping or null.")
        p_run_id = parent_ref.get("parent_run_id")
        p_snap_id = parent_ref.get("parent_snapshot_id")
        p_cseq = parent_ref.get("parent_commit_seq")
        p_step = parent_ref.get("parent_step_index")
        if not isinstance(p_run_id, str) or not p_run_id.strip():
            raise _integrity_error("parent_ref.parent_run_id", "Manifest parent_ref is missing valid parent_run_id.")
        if not isinstance(p_snap_id, str) or not p_snap_id.strip():
            raise _integrity_error("parent_ref.parent_snapshot_id", "Manifest parent_ref is missing valid parent_snapshot_id.")
        if not _is_nonbool_int(p_cseq) or p_cseq < 0 or p_cseq > final_cseq:
            raise _integrity_error(
                "parent_ref.parent_commit_seq",
                f"Manifest parent_ref.parent_commit_seq ({p_cseq}) lies outside [0, {final_cseq}].",
            )
        if not _is_nonbool_int(p_step) or p_step != p_cseq:
            raise _integrity_error(
                "parent_ref.parent_step_index",
                f"Manifest parent_ref.parent_step_index ({p_step}) disagrees with parent_commit_seq ({p_cseq}).",
            )

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise _integrity_error("artifacts", "Manifest is missing required artifacts index.")

    commit_entries = artifacts.get("commits")
    if not isinstance(commit_entries, (list, tuple)) or len(commit_entries) != expected_num_commits:
        raise _integrity_error(
            "artifacts.commits",
            "Manifest artifacts.commits index is missing or does not cover all confirmed commits.",
        )

    seen_commit_relpaths: set[str] = set()
    commits: list[dict[str, Any]] = []
    commit_fields: list[str] = []
    for seq, entry in enumerate(commit_entries):
        if not isinstance(entry, Mapping):
            raise _integrity_error(f"artifacts.commits[{seq}]", "Malformed commit index entry in manifest.")
        cseq = entry.get("commit_seq")
        rel = entry.get("relpath")
        sha = entry.get("sha256")
        if not _is_nonbool_int(cseq) or cseq != seq:
            raise _integrity_error(
                f"artifacts.commits[{seq}]",
                f"Manifest artifacts.commits[{seq}] commit_seq ({cseq}) must equal contiguous sequence {seq}.",
            )
        if "source_step" in entry:
            entry_cstep = entry.get("source_step")
            if not _is_nonbool_int(entry_cstep) or entry_cstep != seq:
                raise _integrity_error(
                    f"artifacts.commits[{seq}].source_step",
                    f"Manifest artifacts.commits[{seq}] source_step ({entry_cstep}) must equal {seq}.",
                )
        if not isinstance(rel, str) or not rel or not _is_valid_sha256(sha):
            raise _integrity_error(
                f"artifacts.commits[{seq}]",
                "Manifest commit index entry is missing valid relpath or SHA-256 digest.",
            )
        if rel in seen_commit_relpaths:
            raise _integrity_error(
                f"artifacts.commits[{seq}].relpath",
                "Manifest artifacts.commits contains duplicate relpath.",
            )
        seen_commit_relpaths.add(rel)

        commit_obj, _ = _read_source_json_verified(
            run_dir,
            rel,
            expected_sha256=sha,
            field=rel,
            cache=bytes_cache,
        )
        validate_commit_index_entry_against_doc(
            entry,
            commit_obj,
            expected_seq=seq,
            field_prefix=f"artifacts.commits[{seq}]",
            phase="reports.integrity",
        )
        commits.append(commit_obj)
        commit_fields.append(rel)

    # Strictly verify manifest-indexed opt_steps (M1-core §4: zero exceptions)
    raw_num_opt = manifest.get("num_opt_steps")
    if not _is_nonbool_int(raw_num_opt) or raw_num_opt < 0:
        raise _integrity_error("num_opt_steps", "Manifest is missing valid non-negative integer num_opt_steps.")
    if raw_num_opt != final_cseq:
        raise _integrity_error(
            "num_opt_steps",
            f"Manifest num_opt_steps ({raw_num_opt}) != expected update count ({final_cseq}) for {expected_num_commits} confirmed commits.",
        )
    opt_entries = artifacts.get("opt_steps")
    if not isinstance(opt_entries, (list, tuple)) or len(opt_entries) != final_cseq:
        raise _integrity_error(
            "artifacts.opt_steps",
            f"Manifest artifacts.opt_steps must contain exactly {final_cseq} contiguous update entries.",
        )
    seen_opt_relpaths: set[str] = set()
    opt_steps: list[dict[str, Any]] = []
    opt_step_fields: list[str] = []
    for idx, entry in enumerate(opt_entries):
        if not isinstance(entry, Mapping):
            raise _integrity_error(f"artifacts.opt_steps[{idx}]", "Malformed opt_steps entry in manifest.")
        entry_step = entry.get("source_step")
        if not _is_nonbool_int(entry_step) or entry_step != idx:
            raise _integrity_error(
                f"artifacts.opt_steps[{idx}].source_step",
                f"Manifest artifacts.opt_steps[{idx}] source_step ({entry_step}) must equal contiguous index {idx}.",
            )
        if "commit_seq" in entry:
            entry_cseq = entry.get("commit_seq")
            if not _is_nonbool_int(entry_cseq) or entry_cseq != idx + 1:
                raise _integrity_error(
                    f"artifacts.opt_steps[{idx}].commit_seq",
                    f"Manifest artifacts.opt_steps[{idx}] commit_seq ({entry_cseq}) must equal resulting commit {idx + 1}.",
                )
        rel = entry.get("relpath")
        sha = entry.get("sha256")
        if not isinstance(rel, str) or not rel or not _is_valid_sha256(sha):
            raise _integrity_error(
                f"artifacts.opt_steps[{idx}]",
                "Manifest opt_steps entry is missing valid relpath or SHA-256 digest.",
            )
        if rel in seen_opt_relpaths:
            raise _integrity_error(
                f"artifacts.opt_steps[{idx}].relpath",
                "Manifest artifacts.opt_steps contains duplicate relpath.",
            )
        seen_opt_relpaths.add(rel)

        step_obj, _ = _read_source_json_verified(
            run_dir,
            rel,
            expected_sha256=sha,
            field=rel,
            cache=bytes_cache,
        )
        opt_steps.append(step_obj)
        opt_step_fields.append(rel)

    # Single shared pure-contract prefix validation (strict non-bool reconstruction, authoritative
    # select_final_and_best, canonical_typed_json_equal role comparison, and opt_step validation).
    _parsed_evals, expected_final_eval, expected_best_eval = validate_commit_and_opt_prefix(
        commit_docs=commits,
        opt_step_docs=opt_steps,
        eval_protocol=eval_protocol,
        expected_last_commit_seq=final_cseq,
        require_opt_steps=True,
        expected_state_ids=expected_state_ids,
        expected_final_doc=final_res["candidate_eval"],
        expected_best_doc=best_res["candidate_eval"],
        commit_fields=commit_fields,
        opt_step_fields=opt_step_fields,
        phase="reports.integrity",
    )

    for role_name, role_res, auth_ev in (
        ("final", final_res, expected_final_eval),
        ("best", best_res, expected_best_eval),
    ):
        if int(role_res["commit_seq"]) != auth_ev.commit_seq:
            raise _integrity_error(
                f"{role_name}.commit_seq",
                f"Manifest {role_name} commit_seq ({role_res['commit_seq']}) disagrees with authoritative full-history selection ({auth_ev.commit_seq}).",
            )
        if role_res.get("comparability_scope") != eval_protocol.comparability_scope:
            raise _integrity_error(
                f"{role_name}.comparability_scope",
                f"Manifest {role_name} comparability_scope disagrees with EvalProtocol.",
            )

    return commits, opt_steps


def verify_exportable_run(
    *,
    run_dir: Path,
    manifest: Mapping[str, Any],
    export_format: str = "json",
) -> dict[str, Any]:
    """Strictly read-only verification of export format, contract, indexed artifacts, history, and Distograms.

    Shared by ``check(target_operation="export")`` and ``export_run_bundle(...)``.
    Enforces M1 §5 order: ``CONFIG (format) -> CONTRACT (exportability) -> INTEGRITY (all indexed artifacts + history)``.
    Consumes the single authoritative ``contracts.iter_manifest_indexed_artifacts`` rule
    shared with ``storage._verify_manifest_artifacts`` (``status``), then runs export-specific
    config/protocol digest, full-history ``contracts.select_final_and_best`` ranking,
    role binding, and content-deduplicated Distogram mapping checks.
    """
    # 1. CONFIG: export format validation
    if not isinstance(export_format, str) or export_format not in _ALLOWED_EXPORT_FORMATS:
        raise _config_error(
            "format",
            f"Unsupported export format; expected one of {sorted(_ALLOWED_EXPORT_FORMATS)}.",
            phase="config.export_format",
        )

    # 1b. INTEGRITY (shared committed-manifest semantic invariant from contracts):
    #     Validates terminal/record consistency BEFORE CONTRACT exportability checks so forged
    #     incomplete COMPLETED manifests fail INTEGRITY (4) instead of misclassifying as CONTRACT,
    #     while legitimate RUNNING/STOPPED(exportable=False)/INTERRUPTED/FAILED proceed to CONTRACT.
    run_status = validate_committed_manifest_semantics(manifest, phase="reports.integrity")

    # 2. CONTRACT: run status & exportability checks

    if run_status not in (RunStatus.COMPLETED, RunStatus.STOPPED):
        raise _contract_error(
            "run_status",
            f"Run status {run_status.value!r} cannot be exported as complete results; "
            "only COMPLETED or complete STOPPED runs are exportable.",
        )

    if manifest.get("exportable") is not True:
        raise _contract_error(
            "exportable",
            str(
                manifest.get("results_status_note")
                or f"Run in status {run_status.value!r} is marked non-exportable."
            ),
        )

    stopped_early = bool(manifest.get("stopped_early", False))
    stop_reason = manifest.get("stop_reason")
    if run_status == RunStatus.STOPPED and not stopped_early:
        raise _integrity_error(
            "stopped_early",
            "STOPPED run manifest must record stopped_early=true.",
        )
    if run_status == RunStatus.COMPLETED and stopped_early:
        raise _integrity_error(
            "stopped_early",
            "COMPLETED run manifest cannot record stopped_early=true.",
        )

    if "final_result" not in manifest or "best_result" not in manifest:
        raise _integrity_error(
            "results",
            "Run manifest is missing required final_result or best_result fields.",
        )
    final_res = _validate_exportable_result(manifest.get("final_result"), role="final")
    best_res = _validate_exportable_result(manifest.get("best_result"), role="best")

    # 3. INTEGRITY: verify ALL confirmed manifest-indexed artifacts, config/protocol digests,
    #    full commit history & ranking, and every commit's Distogram bindings (ZERO fallbacks!)
    expected_state_ids = sorted(
        str(s) for s in final_res["candidate_eval"].get("topology_digests", {}).keys()
    )
    if not expected_state_ids:
        raise _integrity_error("final.topology_digests", "Final result has empty state coverage.")

    bytes_cache: dict[str, tuple[bytes, str]] = {}
    verified_sha_by_rel: dict[str, str] = {}
    for rel, expected_sha, label in iter_manifest_indexed_artifacts(manifest, phase="reports.integrity"):
        prev_sha = verified_sha_by_rel.get(rel)
        if prev_sha is not None:
            if prev_sha != expected_sha:
                raise _integrity_error(
                    label,
                    f"Conflicting SHA-256 digests in manifest for {rel}.",
                )
            continue
        keep = (
            rel in REQUIRED_STATIC_CONFIG_RELPATHS
            or rel.startswith(("commits/", "opt_steps/", "snapshots/"))
            or (rel.startswith("artifacts/distograms/") and rel.endswith(".meta.json"))
        )
        actual_sha = _verify_source_file_sha(
            run_dir,
            rel,
            expected_sha256=expected_sha,
            field=label,
            cache=bytes_cache,
            keep_bytes=keep,
        )
        verified_sha_by_rel[rel] = actual_sha

    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise _integrity_error("artifacts", "Manifest is missing required artifacts index.")

    # Verify all confirmed snapshots recursively via shared pure-contract helper
    raw_snapshots = artifacts.get("snapshots")
    if not isinstance(raw_snapshots, (list, tuple)):
        raise _integrity_error("artifacts.snapshots", "Manifest artifacts.snapshots must be a list.")
    manifest_run_id = manifest.get("run_id")
    if not isinstance(manifest_run_id, str) or not manifest_run_id.strip():
        raise _integrity_error("run_id", "Manifest is missing valid run_id.")
    run_root_resolved = run_dir.resolve()
    seen_snap_ids: set[str] = set()
    verified_snap_docs: list[dict[str, Any]] = []
    for s_idx, snap_entry in enumerate(raw_snapshots):
        if not isinstance(snap_entry, Mapping):
            raise _integrity_error(f"artifacts.snapshots[{s_idx}]", "Malformed snapshot entry in manifest.")
        snap_id = snap_entry.get("snapshot_id")
        if not isinstance(snap_id, str) or not snap_id.strip():
            raise _integrity_error(
                f"artifacts.snapshots[{s_idx}].snapshot_id",
                "Snapshot entry is missing valid snapshot_id.",
            )
        if snap_id in seen_snap_ids:
            raise _integrity_error(
                f"artifacts.snapshots[{s_idx}].snapshot_id",
                "Duplicate confirmed snapshot_id in manifest.",
            )
        seen_snap_ids.add(snap_id)
        snap_rel = snap_entry.get("manifest_relpath")
        snap_sha = snap_entry.get("manifest_sha256")
        if not isinstance(snap_rel, str) or not snap_rel or not _is_valid_sha256(snap_sha):
            raise _integrity_error(
                f"artifacts.snapshots[{s_idx}]",
                "Snapshot entry is missing valid manifest_relpath or manifest_sha256.",
            )
        snap_rel = validate_safe_relative_posix_path(
            snap_rel,
            field=f"artifacts.snapshots[{s_idx}].manifest_relpath",
            phase="reports.integrity",
        )
        snap_path = (run_root_resolved / snap_rel).resolve()
        try:
            snap_path.relative_to(run_root_resolved)
        except ValueError as exc:
            raise _integrity_error(
                f"artifacts.snapshots[{s_idx}].manifest_relpath",
                "Snapshot manifest_relpath escapes source run directory.",
            ) from exc
        if snap_path.name != "snapshot.json":
            raise _integrity_error(
                f"artifacts.snapshots[{s_idx}].manifest_relpath",
                "Snapshot manifest_relpath must reference snapshot.json.",
            )
        snap_doc, _ = _read_source_json_verified(
            run_dir,
            snap_rel,
            expected_sha256=snap_sha,
            field=f"artifacts.snapshots[{s_idx}]",
            cache=bytes_cache,
        )
        snap_files = iter_snapshot_indexed_artifacts(
            snap_doc,
            snap_entry=snap_entry,
            expected_run_id=manifest_run_id,
            phase="reports.integrity",
        )
        for s_rel, s_expected_sha, s_label in snap_files:
            prev_sha = verified_sha_by_rel.get(s_rel)
            if prev_sha is not None:
                if prev_sha != s_expected_sha:
                    raise _integrity_error(
                        s_label,
                        f"Snapshot file hash disagrees with verified artifact {s_rel}.",
                    )
                continue
            s_keep = (
                s_rel.endswith("/parent_history.json")
                or s_rel.endswith("/hard_decision.json")
                or s_rel in REQUIRED_STATIC_CONFIG_RELPATHS
                or s_rel.startswith(("commits/", "opt_steps/"))
            )
            s_actual_sha = _verify_source_file_sha(
                run_dir,
                s_rel,
                expected_sha256=s_expected_sha,
                field=s_label,
                cache=bytes_cache,
                keep_bytes=s_keep,
            )
            verified_sha_by_rel[s_rel] = s_actual_sha
        verified_snap_docs.append(dict(snap_doc))
    static_files = artifacts.get("static_files")
    if not isinstance(static_files, Mapping):
        raise _integrity_error("artifacts.static_files", "Manifest is missing required artifacts.static_files index.")
    manifest_distograms = artifacts.get("distograms")
    if not isinstance(manifest_distograms, Mapping) or not manifest_distograms:
        raise _integrity_error("artifacts.distograms", "Manifest is missing required artifacts.distograms index.")

    static_docs: dict[str, dict[str, Any]] = {}
    for req_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
        req_sha = static_files.get(req_rel)
        if not _is_valid_sha256(req_sha):
            raise _integrity_error(
                "artifacts.static_files",
                f"Manifest artifacts.static_files is missing valid SHA-256 for {req_rel}.",
            )
        doc_obj, _ = _read_source_json_verified(
            run_dir,
            req_rel,
            expected_sha256=req_sha,
            field=req_rel,
            cache=bytes_cache,
        )
        static_docs[req_rel] = doc_obj

    resolved_cfg_doc = static_docs["config/resolved_config.json"]
    problem_spec_doc = static_docs["config/problem_spec.json"]
    schedule_spec_doc = static_docs["config/schedule_spec.json"]
    eval_proto_doc = static_docs["config/eval_protocol.json"]

    eval_protocol, planned_total_steps = validate_static_config_docs(
        manifest=manifest,
        resolved_config_doc=resolved_cfg_doc,
        problem_spec_doc=problem_spec_doc,
        schedule_spec_doc=schedule_spec_doc,
        eval_protocol_doc=eval_proto_doc,
        phase="reports.integrity",
    )
    validate_committed_manifest_semantics(
        manifest,
        planned_total_steps=planned_total_steps,
        require_static_config_index=True,
        phase="reports.integrity",
    )

    problem_state_ids = sorted(str(st["state_id"]) for st in problem_spec_doc["states"])
    if problem_state_ids != expected_state_ids:
        raise _integrity_error(
            "config/problem_spec.json",
            "Source problem_spec.json state_id set disagrees with confirmed result topology_digests.",
        )

    commits, opt_steps = _load_and_verify_full_history(
        run_dir,
        manifest,
        eval_protocol=eval_protocol,
        final_res=final_res,
        best_res=best_res,
        expected_state_ids=expected_state_ids,
        bytes_cache=bytes_cache,
    )

    # Verify every confirmed snapshot parent_history & opt_steps prefix [0..snap_k] against verified commits/opt_steps
    sched_spec_dig = schedule_spec_doc.get("schedule_spec_digest")
    for snap_doc in verified_snap_docs:
        snap_cseq = int(snap_doc["commit_seq"])
        snap_step = int(snap_doc["step_index"])
        snap_state_ref = str(snap_doc["state_ref"])
        snap_fh = snap_doc["file_hashes"]
        if snap_cseq > planned_total_steps or snap_cseq >= len(commits) or snap_step > len(opt_steps):
            raise _integrity_error(
                "snapshot.commit_seq",
                f"Confirmed snapshot commit_seq ({snap_cseq}) exceeds verified history or planned budget ({planned_total_steps}).",
            )
        if snap_doc.get("eval_protocol_digest") != eval_protocol.eval_protocol_digest:
            raise _integrity_error(
                "snapshot.eval_protocol_digest",
                "Confirmed snapshot eval_protocol_digest disagrees with config/eval_protocol.json.",
            )
        hd_rel = f"{snap_state_ref}/hard_decision.json"
        hd_doc, _ = _read_source_json_verified(
            run_dir,
            hd_rel,
            expected_sha256=snap_fh[hd_rel],
            field=hd_rel,
            cache=bytes_cache,
        )
        verified_hd = reconstruct_hard_decision_strict(hd_doc, field=hd_rel, phase="reports.integrity")
        if verified_hd.step_index != snap_step:
            raise _integrity_error(
                f"{hd_rel}.step_index",
                f"Confirmed snapshot hard_decision.json step_index ({verified_hd.step_index}) disagrees with snapshot ({snap_step}).",
            )
        snap_compat = snap_doc.get("compatibility")
        if (
            isinstance(sched_spec_dig, str)
            and sched_spec_dig.strip()
            and isinstance(snap_compat, Mapping)
            and isinstance(snap_compat.get("schedule_spec_digest"), str)
            and snap_compat["schedule_spec_digest"].strip()
            and snap_compat["schedule_spec_digest"] != sched_spec_dig
        ):
            raise _integrity_error(
                "snapshot.compatibility",
                "Confirmed snapshot compatibility schedule_spec_digest disagrees with config/schedule_spec.json.",
            )
        hist_rel = f"{snap_state_ref}/parent_history.json"
        hist_doc, _ = _read_source_json_verified(
            run_dir,
            hist_rel,
            expected_sha256=str(snap_fh[hist_rel]),
            field="parent_history",
            cache=bytes_cache,
        )
        if (
            not _is_nonbool_int(hist_doc.get("version"))
            or hist_doc.get("version") != SCHEMA_VERSION
            or not _is_nonbool_int(hist_doc.get("commit_seq"))
            or hist_doc.get("commit_seq") != snap_cseq
            or not isinstance(hist_doc.get("commits"), list)
            or not isinstance(hist_doc.get("final_eval"), Mapping)
            or not isinstance(hist_doc.get("best_eval"), Mapping)
        ):
            raise _integrity_error(
                "parent_history",
                "Confirmed snapshot parent_history.json is malformed or disagrees with snapshot commit_seq.",
            )
        validate_commit_and_opt_prefix(
            commit_docs=commits[: snap_cseq + 1],
            opt_step_docs=opt_steps[:snap_step],
            eval_protocol=eval_protocol,
            expected_last_commit_seq=snap_cseq,
            require_opt_steps=True,
            expected_state_ids=expected_state_ids,
            expected_final_doc=hist_doc["final_eval"],
            expected_best_doc=hist_doc["best_eval"],
            parent_history_docs=hist_doc["commits"],
            phase="reports.integrity",
        )

    # Verify & map Distogram refs for EVERY confirmed commit [0..final] (content-deduplicated!)
    verified_disto_blobs: dict[str, tuple[str, bytes]] = {}
    exported_commits: list[dict[str, Any]] = []
    for commit_obj in commits:
        cseq = int(commit_obj["commit_seq"])
        mapped_drefs = _verify_and_map_commit_distograms(
            run_dir,
            commit_obj,
            label_prefix=f"commits[{cseq}]",
            expected_state_ids=expected_state_ids,
            eval_protocol_digest=eval_protocol.eval_protocol_digest,
            verified_blobs=verified_disto_blobs,
            manifest_distograms=manifest_distograms,
            bytes_cache=bytes_cache,
        )
        exp_commit = _thaw_json(commit_obj)
        exp_commit["distogram_refs"] = mapped_drefs
        exported_commits.append(exp_commit)

    # final_res & best_res were already verified byte-equal to commits[final_cseq] / commits[best_cseq],
    # so reusing the mapped commit distogram_refs guarantees 100% summary <-> history consistency.
    final_cseq = int(final_res["commit_seq"])
    best_cseq = int(best_res["commit_seq"])
    final_exported_drefs = _thaw_json(exported_commits[final_cseq]["distogram_refs"])
    best_exported_drefs = _thaw_json(exported_commits[best_cseq]["distogram_refs"])

    return {
        "export_format": export_format,
        "run_status": run_status,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "final_res": final_res,
        "best_res": best_res,
        "resolved_cfg_doc": resolved_cfg_doc,
        "commits": exported_commits,
        "opt_steps": opt_steps,
        "verified_disto_blobs": verified_disto_blobs,
        "final_exported_drefs": final_exported_drefs,
        "best_exported_drefs": best_exported_drefs,
    }


# ---------------------------------------------------------------------------
# Read-only Markdown Renderer (secondary copy, never mutates rankings/scores)
# ---------------------------------------------------------------------------

def render_markdown_report(
    *,
    summary: Mapping[str, Any],
    commits: Sequence[Mapping[str, Any]],
) -> str:
    """Render a read-only Markdown copy of an already-verified export summary."""
    lines: list[str] = []
    run_id = summary["run_id"]
    run_status = summary["run_status"]
    stopped_early = bool(summary.get("stopped_early", False))
    stop_reason = summary.get("stop_reason")

    lines.append(f"# Hallucination Lab Export Report: `{run_id}`")
    lines.append("")
    if stopped_early or run_status == RunStatus.STOPPED.value:
        lines.append("> **EARLY STOP NOTICE (`STOPPED`)**: This run stopped before reaching the scheduled terminal step.")
        lines.append("> - `stopped_early`: `true`")
        lines.append(f"> - `stop_reason`: `{stop_reason or 'stop_requested'}`")
        lines.append(f"> - `valid_scope`: `{summary.get('valid_scope', 'stopped_early_partial_trajectory')}`")
        lines.append("> - `final` and `best` reflect ONLY the confirmed commits completed before stopping.")
        lines.append("")

    lines.append("## Run Metadata")
    lines.append("")
    lines.append(f"- **Run ID**: `{run_id}`")
    lines.append(f"- **Status**: `{run_status}` (`stopped_early={str(stopped_early).lower()}`)")
    if stop_reason:
        lines.append(f"- **Stop Reason**: `{stop_reason}`")
    lines.append(f"- **Source Revision**: `{summary['source_revision']}`")
    lines.append(f"- **Source Manifest SHA-256**: `{summary['source_manifest_sha256']}`")
    lines.append(f"- **Config Digest**: `{summary['config_digest']}`")
    lines.append(f"- **Eval Protocol Digest**: `{summary['eval_protocol_digest']}`")
    prov = summary.get("provenance")
    prov_model = prov.get("model") if isinstance(prov, Mapping) else None
    if isinstance(prov_model, Mapping) and prov_model.get("msa_sampling") is not None:
        msa_mode = str(prov_model["msa_sampling"])
        lines.append(f"- **MSA Sampling**: `{msa_mode}`")
        msa_sel = prov_model.get("msa_selection")
        if msa_mode == "fixed" and isinstance(msa_sel, Mapping):
            for sid, info in sorted(msa_sel.items()):
                if isinstance(info, Mapping) and info.get("msa_selection_digest"):
                    lines.append(
                        f"- **Fixed MSA Selection (`{sid}`)**: "
                        f"`{info['selected_num_alignments']}/{info['source_num_alignments']}` "
                        f"(budget `{info['msa_budget']}`, digest `{info['msa_selection_digest']}`)"
                    )
    lines.append(f"- **Confirmed Commits**: `{summary['num_commits']}`")
    lines.append(f"- **Optimization Steps**: `{summary['num_opt_steps']}`")
    if summary.get("parent_ref"):
        pref = summary["parent_ref"]
        lines.append(
            f"- **Resumed From**: parent run `{pref.get('parent_run_id')}`, "
            f"snapshot `{pref.get('parent_snapshot_id')}` (commit `{pref.get('parent_commit_seq')}`)"
        )
    lines.append("")

    for role_label, role_key in (("Final Result", "final"), ("Best Result", "best")):
        res = summary[role_key]
        ce = res["candidate_eval"]
        cand = ce["candidate"]
        lines.append(f"## {role_label} (`{role_key}`)")
        lines.append("")
        lines.append(f"- **Result ID**: `{res['result_id']}`")
        lines.append(f"- **Commit Seq / Source Step**: `{res['commit_seq']}` / `{ce['source_step']}`")
        lines.append(f"- **Eval Score**: `{ce['eval_score']:.8g}` (`{ce['eval_direction']}`)")
        lines.append(f"- **Comparability Scope**: `{res['comparability_scope']}`")
        lines.append(f"- **Valid Scope**: `{res['valid_scope']}`")
        lines.append(f"- **Sequence Digest**: `{cand['seq_digest']}`")
        lines.append("")
        if ce.get("eval_terms"):
            lines.append("### Eval Terms")
            lines.append("")
            lines.append("| Term | Value |")
            lines.append("|---|---|")
            for k, v in sorted(ce["eval_terms"].items()):
                lines.append(f"| `{k}` | `{v:.8g}` |")
            lines.append("")
        if cand.get("var_seqs"):
            lines.append("### Design Variable Sequences")
            lines.append("")
            lines.append("| Variable ID | Length | Sequence |")
            lines.append("|---|---:|---|")
            for vid, seq in sorted(cand["var_seqs"].items()):
                lines.append(f"| `{vid}` | {len(seq)} | `{seq}` |")
            lines.append("")
        if cand.get("state_chain_seqs"):
            lines.append("### Per-State Chain Sequences")
            lines.append("")
            lines.append("| State ID | Chain ID | Length | Sequence |")
            lines.append("|---|---|---:|---|")
            for sid, cmap in sorted(cand["state_chain_seqs"].items()):
                for cid, seq in sorted(cmap.items()):
                    lines.append(f"| `{sid}` | `{cid}` | {len(seq)} | `{seq}` |")
            lines.append("")
        if ce.get("distogram_refs"):
            lines.append("### Per-State Distogram Artifacts")
            lines.append("")
            lines.append("| State ID | Export File | SHA-256 |")
            lines.append("|---|---|---|")
            for sid, dinfo in sorted(ce["distogram_refs"].items()):
                lines.append(f"| `{sid}` | `{dinfo['relpath']}` | `{dinfo['sha256'][:16]}...` |")
            lines.append("")

    lines.append("## Confirmed History")
    lines.append("")
    lines.append("| Commit | Step | Eval Score | Seq Digest | Cache Hit | Export Distograms |")
    lines.append("|---:|---:|---:|---|---|---|")
    for c in commits:
        c_seq = c["commit_seq"]
        s_step = c["source_step"]
        score = c["eval_score"]
        sdig = str(c["candidate"]["seq_digest"])[:12]
        chit = str(bool(c.get("cache_hit", False))).lower()
        drefs = c.get("distogram_refs", {})
        if isinstance(drefs, Mapping) and drefs:
            dcell = ", ".join(
                f"`{sid}`: `{dinfo['relpath']}`"
                for sid, dinfo in sorted(drefs.items())
                if isinstance(dinfo, Mapping) and "relpath" in dinfo
            )
        else:
            dcell = "-"
        lines.append(f"| {c_seq} | {s_step} | `{score:.8g}` | `{sdig}` | `{chit}` | {dcell} |")
    lines.append("")

    prov = summary.get("provenance")
    if isinstance(prov, Mapping):
        lines.append("## Provenance & Evidence Gaps")
        lines.append("")
        for k in ("package_version", "source_tree_digest", "python_version", "platform", "git_commit"):
            if k in prov:
                lines.append(f"- **{k}**: `{prov[k]}`")
        gaps = prov.get("evidence_gaps")
        if isinstance(gaps, Mapping) and gaps:
            lines.append("- **Evidence Gaps**:")
            for gk, gv in sorted(gaps.items()):
                lines.append(f"  - `{gk}`: {gv}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public Read-Only Export Entrypoint
# ---------------------------------------------------------------------------

def export_run_bundle(
    *,
    run_dir: Path,
    manifest: Mapping[str, Any],
    manifest_sha256: str,
    output_dir: Path,
    export_format: str = "json",
) -> dict[str, Any]:
    """Verify a confirmed run read-only and write an immutable export bundle.

    Enforces M1 §5 error ordering:
    ``CONFIG (format) -> CONTRACT (exportability) -> INTEGRITY (all indexed artifacts & history) -> DESTINATION``.
    """
    verified = verify_exportable_run(
        run_dir=run_dir,
        manifest=manifest,
        export_format=export_format,
    )
    run_status: RunStatus = verified["run_status"]
    stopped_early: bool = verified["stopped_early"]
    stop_reason: str | None = verified["stop_reason"]
    final_res = verified["final_res"]
    best_res = verified["best_res"]
    resolved_cfg_doc = verified["resolved_cfg_doc"]
    exported_commits = verified["commits"]
    opt_steps = verified["opt_steps"]
    verified_disto_blobs = verified["verified_disto_blobs"]

    final_out = _thaw_json(final_res)
    final_out["candidate_eval"]["distogram_refs"] = verified["final_exported_drefs"]
    best_out = _thaw_json(best_res)
    best_out["candidate_eval"]["distogram_refs"] = verified["best_exported_drefs"]

    exported_at = _utc_now_iso()
    run_id = str(manifest["run_id"])
    source_revision = int(manifest["revision"])

    summary_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_status": run_status.value,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "valid_scope": final_out.get("valid_scope"),
        "reference_base": "export_dir",
        "source_revision": source_revision,
        "source_manifest_sha256": manifest_sha256,
        "config_digest": str(manifest["config_digest"]),
        "input_digest": str(manifest["input_digest"]),
        "eval_protocol_digest": str(manifest["eval_protocol_digest"]),
        "parent_ref": _thaw_json(manifest.get("parent_ref")),
        "provenance": _thaw_json(manifest["provenance"]),
        "num_commits": len(exported_commits),
        "num_opt_steps": int(manifest["num_opt_steps"]),
        "final": final_out,
        "best": best_out,
        "results_status_note": manifest.get("results_status_note"),
        "exported_at_utc": exported_at,
    }

    history_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "run_id": run_id,
        "run_status": run_status.value,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "reference_base": "export_dir",
        "eval_protocol_digest": str(manifest["eval_protocol_digest"]),
        "parent_ref": _thaw_json(manifest.get("parent_ref")),
        "num_commits": len(exported_commits),
        "commits": exported_commits,
        "opt_steps": opt_steps,
    }

    # 4. DESTINATION: reject source dir / subtree (resolving symlinks & '..') BEFORE any mkdir!
    out_path = validate_destination_outside_sources(
        output_dir,
        (run_dir,),
        field="output_dir",
        phase="reports.destination",
    )
    raw_out = Path(os.path.abspath(str(output_dir)))
    if raw_out.exists() or raw_out.is_symlink() or out_path.exists() or out_path.is_symlink():
        raise _dest_error(
            "output_dir",
            "Export destination already exists; refusing to overwrite existing output_dir.",
        )
    # Match check(export) / storage.precheck_new_destination_readonly: walk up to the
    # nearest existing ancestor and require a writable directory BEFORE touching disk.
    ancestor = out_path.parent
    while not ancestor.exists():
        if ancestor == ancestor.parent:
            raise _dest_error(
                "output_dir",
                "Destination parent hierarchy is not accessible.",
            )
        ancestor = ancestor.parent
    if not ancestor.is_dir():
        raise _dest_error(
            "output_dir",
            "Parent path for export output_dir is not a directory.",
        )
    if not os.access(str(ancestor), os.W_OK | os.X_OK):
        raise _dest_error(
            "output_dir",
            "Parent directory for export output_dir is not writable.",
        )
    try:
        if not out_path.parent.exists():
            out_path.parent.mkdir(parents=True, exist_ok=True)
        os.mkdir(out_path, 0o755)
    except FileExistsError as exc:
        raise _dest_error(
            "output_dir",
            "Export destination already exists; refusing to overwrite existing output_dir.",
        ) from exc
    except PermissionError as exc:
        raise _dest_error(
            "output_dir",
            "Permission denied creating export output_dir.",
        ) from exc
    except OSError as exc:
        raise _dest_error(
            "output_dir",
            f"Cannot create export output_dir: {type(exc).__name__}.",
        ) from exc

    tmp_dir = out_path / ".tmp_export"
    file_hashes: dict[str, str] = {}
    try:
        for rel, (expected_sha, raw_bytes) in sorted(verified_disto_blobs.items()):
            written_sha = _atomic_write_bytes(out_path / rel, raw_bytes, tmp_dir=tmp_dir, field=rel)
            if written_sha != expected_sha:
                raise _dest_error(rel, f"Exported file hash mismatch for {rel}.")
            file_hashes[rel] = written_sha

        file_hashes["summary.json"] = _atomic_write_json(
            out_path / "summary.json", summary_doc, tmp_dir=tmp_dir, field="summary.json"
        )
        file_hashes["resolved_config.json"] = _atomic_write_json(
            out_path / "resolved_config.json",
            resolved_cfg_doc,
            tmp_dir=tmp_dir,
            field="resolved_config.json",
        )
        file_hashes["history.json"] = _atomic_write_json(
            out_path / "history.json", history_doc, tmp_dir=tmp_dir, field="history.json"
        )

        if export_format == "markdown":
            md_text = render_markdown_report(summary=summary_doc, commits=exported_commits)
            file_hashes["report.md"] = _atomic_write_bytes(
                out_path / "report.md",
                md_text.encode("utf-8"),
                tmp_dir=tmp_dir,
                field="report.md",
            )

        manifest_body = {
            "version": SCHEMA_VERSION,
            "run_id": run_id,
            "run_status": run_status.value,
            "stopped_early": stopped_early,
            "stop_reason": stop_reason,
            "valid_scope": final_out.get("valid_scope"),
            "reference_base": "export_dir",
            "format": export_format,
            "source_revision": source_revision,
            "source_manifest_sha256": manifest_sha256,
            "config_digest": str(manifest["config_digest"]),
            "eval_protocol_digest": str(manifest["eval_protocol_digest"]),
            "final_result_id": str(final_out["result_id"]),
            "best_result_id": str(best_out["result_id"]),
            "exported_at_utc": exported_at,
            "file_hashes": dict(sorted(file_hashes.items())),
        }
        export_digest = sha256_canonical_json(manifest_body)
        export_manifest = dict(manifest_body)
        export_manifest["export_digest"] = export_digest
        manifest_file_sha = _atomic_write_json(
            out_path / "export_manifest.json",
            export_manifest,
            tmp_dir=tmp_dir,
            field="export_manifest.json",
        )
        _fsync_dir(out_path)
    finally:
        try:
            if tmp_dir.exists():
                for child in tmp_dir.iterdir():
                    child.unlink(missing_ok=True)
                tmp_dir.rmdir()
        except OSError:
            pass

    files_out = dict(sorted(file_hashes.items()))
    files_out["export_manifest.json"] = manifest_file_sha

    return {
        "run_id": run_id,
        "run_dir": str(Path(run_dir).resolve()),
        "output_dir": str(out_path),
        "format": export_format,
        "run_status": run_status.value,
        "stopped_early": stopped_early,
        "stop_reason": stop_reason,
        "valid_scope": final_out.get("valid_scope"),
        "source_revision": source_revision,
        "source_manifest_sha256": manifest_sha256,
        "export_manifest_path": str(out_path / "export_manifest.json"),
        "export_digest": export_digest,
        "final_result_id": str(final_out["result_id"]),
        "best_result_id": str(best_out["result_id"]),
        "files": files_out,
    }
