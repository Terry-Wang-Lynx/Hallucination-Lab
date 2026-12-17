"""Read-only integrity verification for manifests, snapshots, history, and blobs.

Pure stdlib plus ``contracts`` and ``storage.io`` — never imports NumPy, JAX, or AlphaFold 3,
and never mutates disk. Shared by ``storage/store.py`` and ``results/reports.py``.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
import hashlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from hallucination_lab.storage.io import (
    integrity_error,
    is_nonbool_int,
    is_valid_sha256_hex,
    read_error,
    read_json_strict,
    read_verified_json,
    resolve_contained_path,
    sha256_file,
    thaw_json_value,
)
from hallucination_lab.contracts import (
    CandidateEval,
    EvalProtocol,
    HardDecision,
    PROBLEM_BLOB_DIR_RELPATH,
    REQUIRED_STATIC_CONFIG_RELPATHS,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    TERMINAL_RUN_STATUSES,
    iter_manifest_indexed_artifacts,
    iter_snapshot_indexed_artifacts,
    parse_problem_blob_relpath,
    reconstruct_hard_decision_strict,
    resolve_distogram_ref_paths,
    validate_commit_and_opt_prefix,
    validate_commit_index_entry_against_doc,
    validate_committed_manifest_semantics,
    validate_confirmed_snapshot_index,
    validate_distogram_ref_binding,
    validate_done_checkpoint_snapshot_binding,
    validate_opt_step_record,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
    validate_safe_relative_posix_path,
    validate_static_config_docs,
)

_RESOLVED_CONTROL_STATUSES: frozenset[str] = frozenset({
    RequestStatus.DONE.value,
    RequestStatus.REJECTED.value,
    RequestStatus.FAILED.value,
})


@dataclasses.dataclass(frozen=True, kw_only=True)
class CommittedRevisionState:
    """Verified on-disk committed manifest revision pointed to by ``current.json``."""

    run_id: str
    revision: int
    manifest_relpath: str
    manifest_sha256: str
    run_status: RunStatus
    is_terminal: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class VerifiedSnapshotDetails:
    """Verified snapshot metadata plus already-parsed JSON components (avoids duplicate reads)."""

    snap_doc: dict[str, Any]
    manifest_relpath: str
    manifest_sha256: str
    static_docs: dict[str, dict[str, Any]]
    eval_protocol: EvalProtocol
    planned_total_steps: int
    hard_decision: HardDecision
    schedule_state_doc: dict[str, Any]
    rng_state_doc: dict[str, Any]
    parent_history_doc: dict[str, Any]
    disk_commit_docs: list[dict[str, Any]]
    disk_opt_step_docs: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Control Request Validation & Authoritative Merge
# ---------------------------------------------------------------------------

def _validate_control_request_entry(
    entry: Any,
    *,
    expected_run_id: str,
    field: str,
    phase: str,
    confirmed_snap_commit_seq: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise integrity_error(field, f"{field} entry must be a JSON object.", phase=phase)
    rid = entry.get("request_id")
    if not isinstance(rid, str) or not rid.strip():
        raise integrity_error(field, f"{field} entry missing valid request_id.", phase=phase)
    kind = entry.get("kind")
    if kind not in ("checkpoint", "stop"):
        raise integrity_error(field, f"{field} entry has unsupported kind.", phase=phase)
    status_raw = entry.get("status")
    if not isinstance(status_raw, str) or isinstance(status_raw, Enum):
        raise integrity_error(field, f"{field} entry has unsupported status.", phase=phase)
    try:
        RequestStatus(status_raw)
    except Exception as exc:
        raise integrity_error(field, f"{field} entry has unsupported status.", phase=phase) from exc
    if "version" in entry:
        ver_e = entry["version"]
        if isinstance(ver_e, (bool, Enum)) or not isinstance(ver_e, int) or ver_e != SCHEMA_VERSION:
            raise integrity_error(field, f"{field} entry has unsupported schema version.", phase=phase)
    if "manifest_revision" in entry and entry["manifest_revision"] is not None:
        mrev_e = entry["manifest_revision"]
        if isinstance(mrev_e, (bool, Enum)) or not isinstance(mrev_e, int) or mrev_e < 1:
            raise integrity_error(field, f"{field} entry has invalid manifest_revision.", phase=phase)
    if "commit_seq" in entry and entry["commit_seq"] is not None:
        cseq_e = entry["commit_seq"]
        if isinstance(cseq_e, (bool, Enum)) or not isinstance(cseq_e, int) or cseq_e < 0:
            raise integrity_error(field, f"{field} entry has invalid commit_seq.", phase=phase)
    if "run_id" in entry and entry["run_id"] is not None:
        if not isinstance(entry["run_id"], str) or isinstance(entry["run_id"], Enum) or entry["run_id"] != expected_run_id:
            raise integrity_error(
                field,
                f"{field} entry run_id disagrees with job run_id.",
                phase=phase,
            )
    thawed = thaw_json_value(entry, field=field, phase=phase)
    if confirmed_snap_commit_seq is not None:
        validate_done_checkpoint_snapshot_binding(
            thawed,
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
            field=field,
            phase=phase,
        )
    return thawed


def _read_control_requests_file_strict(
    req_path: Path,
    *,
    expected_run_id: str,
    field: str = "control/requests.json",
    phase: str = "storage.integrity",
) -> list[dict[str, Any]]:
    """Read and strictly validate ``control/requests.json`` against ``SCHEMA_VERSION`` and ``run_id``."""
    doc, _ = read_json_strict(req_path, field=field, phase=phase)
    if not isinstance(doc, Mapping):
        raise integrity_error(field, "control/requests.json must be a JSON object.", phase=phase)
    ver = doc.get("version")
    if isinstance(ver, (bool, Enum)) or not isinstance(ver, int) or ver != SCHEMA_VERSION:
        raise integrity_error(
            field,
            f"Unsupported control/requests.json version; expected {SCHEMA_VERSION}.",
            phase=phase,
        )
    doc_run_id = doc.get("run_id")
    if not isinstance(doc_run_id, str) or doc_run_id != expected_run_id:
        raise integrity_error(
            field,
            "control/requests.json run_id disagrees with committed job run_id.",
            phase=phase,
        )
    raw_reqs = doc.get("requests")
    if not isinstance(raw_reqs, list):
        raise integrity_error(field, "control/requests.json 'requests' must be a list.", phase=phase)
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, entry in enumerate(raw_reqs):
        validated = _validate_control_request_entry(
            entry,
            expected_run_id=expected_run_id,
            field=f"{field}.requests[{i}]",
            phase=phase,
        )
        rid = validated["request_id"]
        if rid in seen_ids:
            raise integrity_error(field, f"Duplicate control request_id '{rid}' in control/requests.json.", phase=phase)
        seen_ids.add(rid)
        out.append(validated)
    return out


def _merge_committed_and_live_control_requests(
    committed_requests: Sequence[Mapping[str, Any]],
    live_requests: Sequence[Mapping[str, Any]],
    *,
    is_terminal: bool,
) -> list[dict[str, Any]]:
    """Single authoritative control-request merge rule shared by owner and read-only readers."""
    by_id: dict[str, dict[str, Any]] = {}
    for entry in committed_requests:
        by_id[str(entry["request_id"])] = dict(entry)
    if not is_terminal:
        for entry in live_requests:
            rid = str(entry["request_id"])
            if rid not in by_id and entry.get("status") == RequestStatus.ACCEPTED.value:
                by_id[rid] = dict(entry)
    return sorted(
        by_id.values(),
        key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
    )


# ---------------------------------------------------------------------------
# Current Pointer & Committed Manifest Verification
# ---------------------------------------------------------------------------

def _resolve_current_pointer_manifest_path(
    root_dir: Path,
    pointer: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
) -> tuple[str, Path, str]:
    """Validate ``current.json`` manifest_relpath/manifest_sha256 before filesystem resolution."""
    raw_rel = pointer.get("manifest_relpath")
    expected_sha = pointer.get("manifest_sha256")
    if (
        not isinstance(raw_rel, str)
        or isinstance(raw_rel, Enum)
        or not raw_rel
        or not isinstance(expected_sha, str)
        or isinstance(expected_sha, Enum)
        or not expected_sha
    ):
        raise integrity_error(
            "current.json",
            "current.json missing manifest_relpath or manifest_sha256.",
            phase=phase,
        )
    manifest_rel = validate_safe_relative_posix_path(raw_rel, field="current.json", phase=phase)
    try:
        root_resolved = root_dir.resolve()
        manifest_path = (root_dir / manifest_rel).resolve()
    except (OSError, ValueError, UnicodeEncodeError) as exc:
        raise integrity_error(
            "current.json",
            f"Invalid current.json manifest_relpath ({type(exc).__name__}).",
            phase=phase,
        ) from exc
    if not manifest_path.is_relative_to(root_resolved):
        raise integrity_error("current.json", "manifest_relpath escapes job directory.", phase=phase)
    return manifest_rel, manifest_path, expected_sha


def _validate_current_pointer_and_manifest_header(
    pointer: Any,
    manifest: Any,
    *,
    manifest_rel: str,
    expected_run_id: str | None = None,
    phase: str = "storage.integrity",
) -> tuple[str, int, RunStatus]:
    """Strictly validate ``current.json`` pointer and committed manifest header agreement."""
    if not isinstance(pointer, Mapping):
        raise integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)
    ptr_ver = pointer.get("version")
    if isinstance(ptr_ver, (bool, Enum)) or not isinstance(ptr_ver, int) or ptr_ver != SCHEMA_VERSION:
        raise integrity_error("current.json", "Unsupported or malformed current.json pointer version.", phase=phase)
    if not isinstance(manifest, Mapping):
        raise integrity_error(manifest_rel, "Unsupported or malformed committed manifest.", phase=phase)
    man_ver = manifest.get("version")
    if isinstance(man_ver, (bool, Enum)) or not isinstance(man_ver, int) or man_ver != SCHEMA_VERSION:
        raise integrity_error(manifest_rel, "Unsupported or malformed committed manifest version.", phase=phase)

    try:
        raw_status = manifest["run_status"]
        if not isinstance(raw_status, str) or isinstance(raw_status, Enum):
            raise ValueError("Invalid run_status")
        disk_run_status = RunStatus(raw_status)
        disk_run_id = manifest["run_id"]
        if not isinstance(disk_run_id, str) or isinstance(disk_run_id, Enum) or not disk_run_id.strip():
            raise ValueError("Invalid run_id")
        if expected_run_id is not None and disk_run_id != expected_run_id:
            raise ValueError("run_id mismatch")
        disk_rev = manifest["revision"]
        if isinstance(disk_rev, (bool, Enum)) or not isinstance(disk_rev, int) or disk_rev < 1:
            raise ValueError("Invalid revision")
    except Exception as exc:
        raise integrity_error(
            manifest_rel,
            f"Invalid run metadata in committed manifest ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    ptr_run_id = pointer.get("run_id")
    ptr_rev = pointer.get("revision")
    ptr_status = pointer.get("run_status")
    if (
        not isinstance(ptr_run_id, str)
        or isinstance(ptr_run_id, Enum)
        or ptr_run_id != disk_run_id
        or isinstance(ptr_rev, (bool, Enum))
        or not isinstance(ptr_rev, int)
        or ptr_rev != disk_rev
    ):
        raise integrity_error(
            "current.json",
            "current.json pointer disagrees with committed manifest run_id/revision.",
            phase=phase,
        )
    if (
        not isinstance(ptr_status, str)
        or isinstance(ptr_status, Enum)
        or ptr_status != disk_run_status.value
    ):
        raise integrity_error(
            "current.json",
            "current.json pointer run_status disagrees with committed manifest run_status.",
            phase=phase,
        )
    return disk_run_id, disk_rev, disk_run_status


def read_verified_committed_manifest(
    run_dir: Path,
    *,
    expected_run_id: str | None = None,
    phase: str = "storage.integrity",
    allow_missing: bool = False,
    check_done_revision_bound: bool = False,
) -> tuple[CommittedRevisionState, list[dict[str, Any]], dict[str, Any]] | None:
    """Read and strictly validate ``current.json`` -> committed manifest -> control_requests."""
    current_path = run_dir / "current.json"
    try:
        current_path.stat()
    except FileNotFoundError as exc:
        if allow_missing:
            return None
        raise integrity_error(
            "current.json",
            "No committed run manifest pointer (current.json) found; directory may hold only uncommitted or partial files.",
            phase=phase,
        ) from exc
    except PermissionError as exc:
        raise read_error(
            "current.json",
            "Permission denied reading current.json.",
            reason="permission",
            phase=phase,
        ) from exc
    except OSError as exc:
        raise integrity_error(
            "current.json",
            f"Cannot stat current.json ({type(exc).__name__}).",
            phase=phase,
        ) from exc

    pointer, _ = read_json_strict(current_path, field="current.json", phase=phase)
    if not isinstance(pointer, Mapping):
        raise integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)
    ptr_ver = pointer.get("version")
    if isinstance(ptr_ver, (bool, Enum)) or not isinstance(ptr_ver, int) or ptr_ver != SCHEMA_VERSION:
        raise integrity_error("current.json", "Unsupported or malformed current.json pointer.", phase=phase)

    manifest_rel, manifest_path, expected_sha = _resolve_current_pointer_manifest_path(
        run_dir,
        pointer,
        phase=phase,
    )
    manifest, actual_sha = read_json_strict(manifest_path, field=manifest_rel, phase=phase)
    if actual_sha != expected_sha:
        raise integrity_error(
            manifest_rel,
            f"Committed manifest SHA-256 mismatch: got {actual_sha[:12]}, expected {expected_sha[:12]}.",
            phase=phase,
        )
    run_id, revision, run_status = _validate_current_pointer_and_manifest_header(
        pointer,
        manifest,
        manifest_rel=manifest_rel,
        expected_run_id=expected_run_id,
        phase=phase,
    )
    validate_committed_manifest_semantics(manifest, phase=phase)

    confirmed_snap_commit_seq = validate_confirmed_snapshot_index(
        manifest.get("artifacts", {}).get("snapshots", []) if isinstance(manifest.get("artifacts"), Mapping) else [],
        num_commits=manifest["num_commits"],
        latest_commit_seq=manifest["latest_commit_seq"],
        phase=phase,
    )
    raw_ctrl = manifest.get("control_requests", [])
    if not isinstance(raw_ctrl, list):
        raise integrity_error(manifest_rel, "Committed manifest control_requests must be a list.", phase=phase)

    validated_ctrl: list[dict[str, Any]] = []
    for i, entry in enumerate(raw_ctrl):
        validated = _validate_control_request_entry(
            entry,
            expected_run_id=run_id,
            field=f"{manifest_rel}.control_requests[{i}]",
            phase=phase,
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
        )
        if check_done_revision_bound and validated["status"] == RequestStatus.DONE.value:
            mrev = validated.get("manifest_revision")
            if mrev is not None and (not is_nonbool_int(mrev) or mrev > revision):
                raise integrity_error(
                    f"{manifest_rel}.control_requests[{i}]",
                    "Committed DONE control request references a future manifest_revision.",
                    phase=phase,
                )
        validated_ctrl.append(validated)

    state = CommittedRevisionState(
        run_id=run_id,
        revision=revision,
        manifest_relpath=manifest_rel,
        manifest_sha256=actual_sha,
        run_status=run_status,
        is_terminal=(run_status in TERMINAL_RUN_STATUSES),
    )
    return state, validated_ctrl, dict(manifest)


# ---------------------------------------------------------------------------
# Shared Static Config Docs, Role Bindings, Problem Blobs & Distogram Checks
# ---------------------------------------------------------------------------

def manifest_requires_static_config_index(
    manifest: Mapping[str, Any],
    *,
    run_status: RunStatus,
) -> bool:
    """Return True when committed manifest must carry all required static config files."""
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    static_files = artifacts.get("static_files", {}) if isinstance(artifacts, Mapping) else {}
    snapshots_idx = artifacts.get("snapshots", []) if isinstance(artifacts, Mapping) else []
    num_commits = manifest.get("num_commits", 0)
    rev = manifest.get("revision", 0)
    return (
        run_status in (RunStatus.COMPLETED, RunStatus.STOPPED, RunStatus.RUNNING)
        or manifest.get("exportable") is True
        or (is_nonbool_int(num_commits) and num_commits >= 1)
        or (isinstance(snapshots_idx, (list, tuple)) and len(snapshots_idx) > 0)
        or (is_nonbool_int(rev) and rev >= 2)
        or (isinstance(static_files, Mapping) and "config/eval_protocol.json" in static_files)
    )


def load_verified_static_config_docs(
    root_resolved: Path,
    expected_hashes: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
    phase: str,
    bytes_cache: dict[str, tuple[bytes, str]] | None = None,
    missing_hash_field: str = "artifacts.static_files",
) -> tuple[dict[str, dict[str, Any]], EvalProtocol, int]:
    """Read, SHA-256 verify, and cross-validate the 4 required static config JSON documents."""
    static_docs: dict[str, dict[str, Any]] = {}
    for req_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
        req_sha = expected_hashes.get(req_rel)
        if not is_valid_sha256_hex(req_sha):
            raise integrity_error(
                missing_hash_field,
                f"Manifest {missing_hash_field} is missing valid SHA-256 for required {req_rel}.",
                phase=phase,
            )
        if bytes_cache is not None:
            doc_obj, _ = read_verified_json(
                root_resolved,
                req_rel,
                expected_sha256=str(req_sha),
                field=req_rel,
                phase=phase,
                cache=bytes_cache,
                validate_posix=True,
            )
        else:
            doc_obj, act_sha = read_json_strict(root_resolved / req_rel, field=req_rel, phase=phase)
            if act_sha != str(req_sha) or not isinstance(doc_obj, Mapping):
                raise integrity_error(
                    req_rel,
                    f"Static config file {req_rel} disagrees with expected SHA-256.",
                    phase=phase,
                )
        static_docs[req_rel] = dict(doc_obj)

    eval_protocol, planned_total_steps = validate_static_config_docs(
        manifest=manifest,
        resolved_config_doc=static_docs["config/resolved_config.json"],
        problem_spec_doc=static_docs["config/problem_spec.json"],
        schedule_spec_doc=static_docs["config/schedule_spec.json"],
        eval_protocol_doc=static_docs["config/eval_protocol.json"],
        phase=phase,
    )
    return static_docs, eval_protocol, planned_total_steps


def verify_result_role_bindings(
    final_res: Any,
    best_res: Any,
    auth_final: CandidateEval,
    auth_best: CandidateEval,
    *,
    eval_protocol: EvalProtocol,
    phase: str,
    final_label: str = "final_result",
    best_label: str = "best_result",
) -> None:
    """Verify final/best manifest records match authoritative history selection and protocol scope."""
    for role_name, role_res, auth_ev in (
        (final_label, final_res, auth_final),
        (best_label, best_res, auth_best),
    ):
        if isinstance(role_res, Mapping):
            if int(role_res["commit_seq"]) != auth_ev.commit_seq:
                raise integrity_error(
                    f"{role_name}.commit_seq",
                    f"Manifest {role_name}.commit_seq ({role_res['commit_seq']}) disagrees with authoritative selection ({auth_ev.commit_seq}).",
                    phase=phase,
                )
            if role_res.get("comparability_scope") != eval_protocol.comparability_scope:
                raise integrity_error(
                    f"{role_name}.comparability_scope",
                    f"Manifest {role_name}.comparability_scope disagrees with EvalProtocol.",
                    phase=phase,
                )


def read_verified_problem_blob_bytes(
    parent_resolved: Path,
    relpath: str,
    expected_sha256: Any,
    *,
    phase: str = "storage.resume",
) -> tuple[str, bytes]:
    """Read one canonical content-addressed problem blob from ``parent_resolved`` and verify SHA-256."""
    fname_sha = parse_problem_blob_relpath(relpath, field=relpath, phase=phase)
    if not isinstance(expected_sha256, str) or expected_sha256 != fname_sha:
        raise integrity_error(
            relpath,
            "Problem blob recorded SHA-256 disagrees with canonical blob filename digest.",
            phase=phase,
        )
    _, src = resolve_contained_path(
        parent_resolved,
        relpath,
        field=relpath,
        phase=phase,
        escape_message="Problem blob path escapes parent job directory.",
    )
    if not src.is_file():
        raise integrity_error(relpath, f"Referenced problem blob is missing: {src.name}.", phase=phase)
    try:
        raw = src.read_bytes()
    except OSError as exc:
        raise integrity_error(
            relpath,
            f"Cannot read parent problem blob {src.name} ({type(exc).__name__}).",
            phase=phase,
        ) from exc
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != fname_sha:
        raise integrity_error(
            relpath,
            f"Parent problem blob SHA-256 mismatch for {src.name}: got {actual_sha[:12]}, expected {fname_sha[:12]}.",
            phase=phase,
        )
    return fname_sha, raw


def load_verified_problem_blobs(
    parent_run_dir: Path,
    file_hashes: Mapping[str, str],
    *,
    required_relpaths: Sequence[str] = (),
    phase: str = "storage.resume",
) -> dict[str, bytes]:
    """Strictly read-only load & SHA-256 verify parent problem blobs for lossless resume."""
    parent_resolved = Path(parent_run_dir).resolve()
    if not isinstance(file_hashes, Mapping):
        raise integrity_error(
            "snapshot.file_hashes",
            "Missing file_hashes mapping for problem blob verification.",
            phase=phase,
        )
    prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    blob_rels: set[str] = set()
    for rel in file_hashes:
        if isinstance(rel, str) and (rel == PROBLEM_BLOB_DIR_RELPATH or rel.startswith(prefix)):
            parse_problem_blob_relpath(rel, field=rel, phase=phase)
            blob_rels.add(rel)
    for req in required_relpaths:
        if not isinstance(req, str) or not req:
            raise integrity_error(
                "problem_blob",
                "Required problem blob relpath must be a non-empty string.",
                phase=phase,
            )
        parse_problem_blob_relpath(req, field=req, phase=phase)
        if req not in file_hashes:
            raise integrity_error(
                req,
                "Required problem blob is missing from snapshot file_hashes.",
                phase=phase,
            )
        blob_rels.add(req)

    out: dict[str, bytes] = {}
    for rel in sorted(blob_rels):
        fname_sha, raw = read_verified_problem_blob_bytes(
            parent_resolved,
            rel,
            file_hashes.get(rel),
            phase=phase,
        )
        out[fname_sha] = raw
    return out


def _verify_evals_distogram_bindings(
    root_resolved: Path,
    commit_evals: Sequence[CandidateEval],
    *,
    problem_state_ids: Sequence[str],
    indexed_hashes: Mapping[str, Any],
    verified_sha_by_rel: Mapping[str, str] | None = None,
    phase: str = "storage.integrity",
) -> None:
    """Shared pure-stdlib Distogram atomic binding verifier across manifest, snapshot, and publish gates."""
    has_distograms = any(
        isinstance(k, str) and k.startswith("artifacts/distograms/") for k in indexed_hashes.keys()
    ) or any(bool(ev.distogram_refs) for ev in commit_evals)
    meta_cache: dict[str, Mapping[str, Any]] = {}
    for ev in commit_evals:
        commit_field = f"commits/commit_{ev.commit_seq:06d}.json"
        if has_distograms:
            for sid in problem_state_ids:
                if sid not in ev.distogram_refs:
                    raise integrity_error(
                        commit_field,
                        f"Commit {ev.commit_seq} is missing distogram_refs for state '{sid}'.",
                        phase=phase,
                    )
        for sid, d_ref in sorted(ev.distogram_refs.items()):
            ref_field = f"{commit_field}.distogram_refs.{sid}"
            if sid not in ev.topology_digests or sid not in ev.atom_map_digests or sid not in ev.identity_digests:
                raise integrity_error(
                    ref_field,
                    f"Commit {ev.commit_seq} distogram ref references unknown state '{sid}'.",
                    phase=phase,
                )
            npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                d_ref,
                indexed_hashes=indexed_hashes,
                field=ref_field,
                phase=phase,
            )
            if verified_sha_by_rel is not None:
                if verified_sha_by_rel.get(npz_rel) != npz_sha:
                    raise integrity_error(
                        npz_rel,
                        f"Commit {ev.commit_seq} distogram NPZ for state '{sid}' disagrees with verified SHA-256.",
                        phase=phase,
                    )
                if verified_sha_by_rel.get(meta_rel) != meta_sha:
                    raise integrity_error(
                        meta_rel,
                        f"Commit {ev.commit_seq} distogram sidecar for state '{sid}' disagrees with verified SHA-256.",
                        phase=phase,
                    )
            meta_doc = meta_cache.get(meta_rel)
            if meta_doc is None:
                _, meta_path = resolve_contained_path(
                    root_resolved,
                    meta_rel,
                    field=meta_rel,
                    phase=phase,
                    escape_message=f"Distogram sidecar path '{meta_rel}' escapes job directory.",
                )
                loaded_meta, actual_meta_sha = read_json_strict(meta_path, field=meta_rel, phase=phase)
                if actual_meta_sha != meta_sha or not isinstance(loaded_meta, Mapping):
                    raise integrity_error(
                        meta_rel,
                        f"Distogram sidecar {meta_rel} is malformed or SHA-256 disagrees with verified index.",
                        phase=phase,
                    )
                meta_doc = loaded_meta
                meta_cache[meta_rel] = meta_doc
            validate_distogram_ref_binding(
                d_ref,
                state_id=sid,
                seq_digest=ev.candidate.seq_digest,
                eval_protocol_digest=ev.eval_protocol_digest,
                expected_topology_digest=ev.topology_digests[sid],
                expected_atom_map_digest=ev.atom_map_digests[sid],
                expected_identity_digest=ev.identity_digests[sid],
                indexed_hashes=indexed_hashes,
                meta_doc=meta_doc,
                require_meta_doc=True,
                field=ref_field,
                phase=phase,
            )


# ---------------------------------------------------------------------------
# Recursive Snapshot, Manifest, and Opt-Step Integrity Verification
# ---------------------------------------------------------------------------

def verify_confirmed_snapshot_detailed(
    run_dir: Path,
    manifest: Mapping[str, Any],
    snap_entry: Mapping[str, Any],
    *,
    expected_snap_path: Path | None = None,
    phase: str = "storage.integrity",
    verified_sha_by_rel: dict[str, str] | None = None,
) -> VerifiedSnapshotDetails:
    """Strictly read-only recursive verification of one confirmed snapshot entry, returning parsed docs."""
    root_resolved = Path(run_dir).resolve()
    manifest_run_id = manifest.get("run_id") if isinstance(manifest, Mapping) else None
    if not isinstance(manifest_run_id, str) or not manifest_run_id.strip():
        raise integrity_error("manifest.run_id", "Committed manifest is missing a valid run_id.", phase=phase)
    if not isinstance(snap_entry, Mapping):
        raise integrity_error("snapshot", "Confirmed snapshot manifest entry must be a mapping.", phase=phase)

    snap_id = snap_entry.get("snapshot_id")
    if (
        not isinstance(snap_id, str)
        or not snap_id.strip()
        or "/" in snap_id
        or "\\" in snap_id
        or "\x00" in snap_id
        or snap_id in (".", "..")
    ):
        raise integrity_error("snapshot.snapshot_id", "Confirmed snapshot entry has invalid snapshot_id.", phase=phase)

    expected_state_ref = validate_safe_relative_posix_path(
        snap_entry.get("state_ref"),
        field="snapshot.state_ref",
        phase=phase,
    )
    if expected_state_ref != f"snapshots/{snap_id}":
        raise integrity_error(
            "snapshot.state_ref",
            "Confirmed snapshot state_ref must equal 'snapshots/<snapshot_id>'.",
            phase=phase,
        )
    expected_snap_rel = validate_safe_relative_posix_path(
        snap_entry.get("manifest_relpath"),
        field="snapshot.manifest_relpath",
        phase=phase,
    )
    if expected_snap_rel != f"{expected_state_ref}/snapshot.json":
        raise integrity_error(
            "snapshot.manifest_relpath",
            "Confirmed snapshot manifest_relpath must equal '<state_ref>/snapshot.json'.",
            phase=phase,
        )
    expected_snap_sha = snap_entry.get("manifest_sha256")
    if not is_valid_sha256_hex(expected_snap_sha):
        raise integrity_error(
            "snapshot.manifest_relpath",
            "Confirmed snapshot entry lacks a valid 64-hex manifest_sha256 digest.",
            phase=phase,
        )

    _, state_dir_resolved = resolve_contained_path(
        root_resolved,
        expected_state_ref,
        field="snapshot.state_ref",
        phase=phase,
        escape_message="Snapshot state_ref escapes job directory.",
    )
    _, expected_snap_resolved = resolve_contained_path(
        root_resolved,
        expected_snap_rel,
        field="snapshot.manifest_relpath",
        phase=phase,
        escape_message="Confirmed snapshot manifest_relpath escapes job directory.",
    )
    if expected_snap_resolved.name != "snapshot.json" or expected_snap_resolved.parent != state_dir_resolved:
        raise integrity_error(
            expected_snap_rel,
            "Confirmed snapshot manifest path does not resolve to '<state_ref>/snapshot.json'.",
            phase=phase,
        )
    if expected_snap_path is not None and Path(expected_snap_path).resolve() != expected_snap_resolved:
        raise integrity_error(
            expected_snap_rel,
            "Snapshot reference does not match the exact confirmed manifest_relpath in parent manifest.",
            phase=phase,
        )
    if not expected_snap_resolved.is_file():
        raise integrity_error(
            expected_snap_rel,
            "Confirmed snapshot manifest file is missing from job directory.",
            phase=phase,
        )

    snap_doc, actual_snap_sha = read_json_strict(expected_snap_resolved, field=expected_snap_rel, phase=phase)
    if actual_snap_sha != str(expected_snap_sha):
        raise integrity_error(
            expected_snap_rel,
            f"Snapshot manifest SHA-256 mismatch against committed manifest: {actual_snap_sha[:12]} != {str(expected_snap_sha)[:12]}.",
            phase=phase,
        )
    if verified_sha_by_rel is not None:
        prev_snap_sha = verified_sha_by_rel.get(expected_snap_rel)
        if prev_snap_sha is not None and prev_snap_sha != actual_snap_sha:
            raise integrity_error(
                expected_snap_rel,
                "Snapshot manifest SHA-256 conflicts with committed manifest index.",
                phase=phase,
            )
        verified_sha_by_rel[expected_snap_rel] = actual_snap_sha

    indexed_files = iter_snapshot_indexed_artifacts(
        snap_doc,
        snap_entry=snap_entry,
        expected_run_id=manifest_run_id,
        phase=phase,
    )

    manifest_expected_sha_by_rel: dict[str, str] | None = None
    if verified_sha_by_rel is None and isinstance(manifest.get("artifacts"), Mapping):
        manifest_expected_sha_by_rel = {
            m_rel: m_sha
            for m_rel, m_sha, _m_lbl in iter_manifest_indexed_artifacts(manifest, phase=phase)
        }

    for v_rel, v_sha, _label in indexed_files:
        _, fpath = resolve_contained_path(
            root_resolved,
            v_rel,
            field="snapshot.file_hashes",
            phase=phase,
            escape_message="Snapshot file path escapes job directory.",
        )
        if manifest_expected_sha_by_rel is not None:
            m_sha = manifest_expected_sha_by_rel.get(v_rel)
            if m_sha is not None and m_sha != v_sha:
                raise integrity_error(
                    v_rel,
                    f"Snapshot artifact SHA-256 for {fpath.name} conflicts with committed manifest index.",
                    phase=phase,
                )
        if verified_sha_by_rel is not None and v_rel in verified_sha_by_rel:
            if verified_sha_by_rel[v_rel] != v_sha:
                raise integrity_error(
                    v_rel,
                    f"Snapshot artifact SHA-256 for {fpath.name} conflicts with committed manifest/snapshot index.",
                    phase=phase,
                )
            continue
        act_sha = sha256_file(fpath, field=v_rel, phase=phase)
        if act_sha != v_sha:
            raise integrity_error(
                v_rel,
                f"Snapshot artifact SHA-256 mismatch for {fpath.name}: got {act_sha[:12]}, expected {v_sha[:12]}.",
                phase=phase,
            )
        if verified_sha_by_rel is not None:
            verified_sha_by_rel[v_rel] = act_sha

    snap_file_hashes = snap_doc["file_hashes"]
    snap_commit_seq = int(snap_doc["commit_seq"])
    snap_step_index = int(snap_doc["step_index"])

    snap_static_docs, snap_eval_protocol, snap_planned_total_steps = load_verified_static_config_docs(
        root_resolved,
        snap_file_hashes,
        manifest=manifest,
        phase=phase,
        missing_hash_field="snapshot.file_hashes",
    )
    if snap_eval_protocol.eval_protocol_digest != snap_doc.get("eval_protocol_digest"):
        raise integrity_error(
            "eval_protocol_digest",
            "Parent eval_protocol.json disagrees with snapshot.json.",
            phase=phase,
        )
    if snap_commit_seq > snap_planned_total_steps:
        raise integrity_error(
            "snapshot.commit_seq",
            f"Snapshot commit_seq ({snap_commit_seq}) exceeds planned schedule budget N ({snap_planned_total_steps}).",
            phase=phase,
        )
    sched_spec_dig = snap_static_docs["config/schedule_spec.json"].get("schedule_spec_digest")
    snap_compat = snap_doc.get("compatibility")
    if (
        isinstance(sched_spec_dig, str)
        and sched_spec_dig.strip()
        and isinstance(snap_compat, Mapping)
        and isinstance(snap_compat.get("schedule_spec_digest"), str)
        and snap_compat["schedule_spec_digest"].strip()
        and snap_compat["schedule_spec_digest"] != sched_spec_dig
    ):
        raise integrity_error(
            "snapshot.compatibility",
            "Snapshot compatibility schedule_spec_digest disagrees with config/schedule_spec.json.",
            phase=phase,
        )

    snap_root_seed = int(snap_static_docs["config/problem_spec.json"]["root_seed"])
    if (
        isinstance(snap_compat, Mapping)
        and snap_compat.get("root_seed") is not None
        and (not is_nonbool_int(snap_compat.get("root_seed")) or snap_compat["root_seed"] != snap_root_seed)
    ):
        raise integrity_error(
            "snapshot.compatibility.root_seed",
            "Snapshot compatibility root_seed disagrees with config/problem_spec.json.",
            phase=phase,
        )

    hd_rel = f"{expected_state_ref}/hard_decision.json"
    hd_doc, hd_act_sha = read_json_strict(root_resolved / hd_rel, field=hd_rel, phase=phase)
    if hd_act_sha != str(snap_file_hashes[hd_rel]) or not isinstance(hd_doc, Mapping):
        raise integrity_error(hd_rel, "Snapshot hard_decision.json is malformed or SHA mismatch.", phase=phase)
    verified_hd = reconstruct_hard_decision_strict(hd_doc, field=hd_rel, phase=phase)
    if verified_hd.step_index != snap_step_index:
        raise integrity_error(
            f"{hd_rel}.step_index",
            f"Snapshot hard_decision.json step_index ({verified_hd.step_index}) disagrees with snapshot ({snap_step_index}).",
            phase=phase,
        )

    sched_rel = f"{expected_state_ref}/schedule_state.json"
    sched_doc, sched_act_sha = read_json_strict(root_resolved / sched_rel, field="schedule_state", phase=phase)
    if sched_act_sha != str(snap_file_hashes[sched_rel]) or not isinstance(sched_doc, Mapping):
        raise integrity_error("schedule_state", "Snapshot schedule_state.json is malformed or SHA mismatch.", phase=phase)
    has_sched_extras = bool(snap_doc.get("schedule_arrays_relpath") or snap_doc.get("schedule_arrays_layout"))
    validated_sched_doc = validate_persisted_schedule_state_strict(
        sched_doc,
        expected_step_index=snap_step_index,
        expected_total_steps=snap_planned_total_steps,
        expected_schedule_digest=verified_hd.schedule_digest,
        has_schedule_extra_arrays=has_sched_extras,
        field="schedule_state",
        phase=phase,
    )

    rng_rel = f"{expected_state_ref}/rng_state.json"
    rng_doc, rng_act_sha = read_json_strict(root_resolved / rng_rel, field="rng_state", phase=phase)
    if rng_act_sha != str(snap_file_hashes[rng_rel]) or not isinstance(rng_doc, Mapping):
        raise integrity_error("rng_state", "Snapshot rng_state.json is malformed or SHA mismatch.", phase=phase)
    validated_rng_doc = validate_persisted_rng_state_strict(
        rng_doc,
        expected_root_seed=snap_root_seed,
        expected_step_index=snap_step_index,
        expected_rep_key_digest=verified_hd.rng_key_digest,
        field="rng_state",
        phase=phase,
    )

    hist_rel = f"{expected_state_ref}/parent_history.json"
    hist_doc, hist_act_sha = read_json_strict(root_resolved / hist_rel, field="parent_history", phase=phase)
    if hist_act_sha != str(snap_file_hashes[hist_rel]) or not isinstance(hist_doc, Mapping):
        raise integrity_error("parent_history", "Snapshot parent_history.json is malformed or SHA mismatch.", phase=phase)
    hist_ver = hist_doc.get("version")
    if not is_nonbool_int(hist_ver) or hist_ver != SCHEMA_VERSION:
        raise integrity_error("parent_history", "Snapshot parent_history.json has invalid version.", phase=phase)
    hist_cseq = hist_doc.get("commit_seq")
    if not is_nonbool_int(hist_cseq) or hist_cseq != snap_commit_seq:
        raise integrity_error(
            "parent_history",
            "Snapshot parent_history.json commit_seq disagrees with snapshot.json.",
            phase=phase,
        )
    ph_commits_raw = hist_doc.get("commits")
    if not isinstance(ph_commits_raw, list) or not ph_commits_raw:
        raise integrity_error("parent_history", "Snapshot parent_history.json has empty or missing commits.", phase=phase)
    if not isinstance(hist_doc.get("final_eval"), Mapping) or not isinstance(hist_doc.get("best_eval"), Mapping):
        raise integrity_error(
            "parent_history",
            "Snapshot parent_history.json is missing valid final_eval or best_eval mapping.",
            phase=phase,
        )

    snap_disk_commits: list[dict[str, Any]] = []
    snap_commit_fields: list[str] = []
    for c_seq in range(snap_commit_seq + 1):
        c_rel = f"commits/commit_{c_seq:06d}.json"
        c_doc, c_act_sha = read_json_strict(root_resolved / c_rel, field=c_rel, phase=phase)
        if c_act_sha != str(snap_file_hashes[c_rel]) or not isinstance(c_doc, Mapping):
            raise integrity_error(c_rel, f"Parent commit {c_rel} disagrees with snapshot file_hashes.", phase=phase)
        snap_disk_commits.append(dict(c_doc))
        snap_commit_fields.append(c_rel)

    snap_disk_opt_steps: list[dict[str, Any]] = []
    snap_opt_fields: list[str] = []
    for s_idx in range(snap_step_index):
        o_rel = f"opt_steps/step_{s_idx:06d}.json"
        o_doc, o_act_sha = read_json_strict(root_resolved / o_rel, field=o_rel, phase=phase)
        if o_act_sha != str(snap_file_hashes[o_rel]) or not isinstance(o_doc, Mapping):
            raise integrity_error(o_rel, f"Parent opt_step {o_rel} disagrees with snapshot file_hashes.", phase=phase)
        snap_disk_opt_steps.append(dict(o_doc))
        snap_opt_fields.append(o_rel)

    snap_problem_state_ids = sorted(
        str(st["state_id"]) for st in snap_static_docs["config/problem_spec.json"]["states"]
    )
    snap_evals, _snap_auth_final, _snap_auth_best = validate_commit_and_opt_prefix(
        commit_docs=snap_disk_commits,
        opt_step_docs=snap_disk_opt_steps,
        eval_protocol=snap_eval_protocol,
        expected_last_commit_seq=snap_commit_seq,
        require_opt_steps=True,
        expected_state_ids=snap_problem_state_ids,
        expected_final_doc=hist_doc["final_eval"],
        expected_best_doc=hist_doc["best_eval"],
        parent_history_docs=ph_commits_raw,
        commit_fields=snap_commit_fields,
        opt_step_fields=snap_opt_fields,
        phase=phase,
    )
    _verify_evals_distogram_bindings(
        root_resolved,
        snap_evals,
        problem_state_ids=snap_problem_state_ids,
        indexed_hashes=snap_file_hashes,
        verified_sha_by_rel=verified_sha_by_rel,
        phase=phase,
    )

    return VerifiedSnapshotDetails(
        snap_doc=dict(snap_doc),
        manifest_relpath=expected_snap_rel,
        manifest_sha256=actual_snap_sha,
        static_docs=snap_static_docs,
        eval_protocol=snap_eval_protocol,
        planned_total_steps=snap_planned_total_steps,
        hard_decision=verified_hd,
        schedule_state_doc=dict(validated_sched_doc),
        rng_state_doc=dict(validated_rng_doc),
        parent_history_doc=dict(hist_doc),
        disk_commit_docs=snap_disk_commits,
        disk_opt_step_docs=snap_disk_opt_steps,
    )


def verify_confirmed_snapshot_files(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    snap_entry: Mapping[str, Any],
    *,
    expected_snap_path: Path | None = None,
    phase: str = "storage.integrity",
    verified_sha_by_rel: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Strictly read-only, pure-stdlib recursive verification of one confirmed snapshot entry."""
    details = verify_confirmed_snapshot_detailed(
        Path(run_dir),
        manifest,
        snap_entry,
        expected_snap_path=expected_snap_path,
        phase=phase,
        verified_sha_by_rel=verified_sha_by_rel,
    )
    return details.snap_doc, details.manifest_relpath, details.manifest_sha256


def verify_all_confirmed_snapshots(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
    verified_sha_by_rel: dict[str, str] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Strictly read-only, pure-stdlib recursive verification of every confirmed snapshot in ``manifest``."""
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    if not isinstance(artifacts, Mapping):
        raise integrity_error("artifacts", "Manifest missing artifacts index.", phase=phase)
    snapshots = artifacts.get("snapshots")
    if not isinstance(snapshots, (list, tuple)):
        raise integrity_error("artifacts.snapshots", "Manifest has malformed snapshots index.", phase=phase)

    shared_verified = verified_sha_by_rel if verified_sha_by_rel is not None else {}
    seen_ids: set[str] = set()
    docs: list[dict[str, Any]] = []
    for i, snap_entry in enumerate(snapshots):
        if not isinstance(snap_entry, Mapping):
            raise integrity_error(
                f"artifacts.snapshots[{i}]",
                "Confirmed snapshot entry must be a mapping.",
                phase=phase,
            )
        sid = snap_entry.get("snapshot_id")
        if isinstance(sid, str) and sid in seen_ids:
            raise integrity_error(
                "artifacts.snapshots",
                f"Manifest contains duplicate confirmed snapshot_id '{sid}'.",
                phase=phase,
            )
        snap_doc, _rel, _sha = verify_confirmed_snapshot_files(
            run_dir,
            manifest,
            snap_entry,
            phase=phase,
            verified_sha_by_rel=shared_verified,
        )
        seen_ids.add(str(snap_doc["snapshot_id"]))
        docs.append(snap_doc)
    return tuple(docs)


def verify_manifest_artifacts(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any],
    *,
    phase: str = "storage.integrity",
) -> dict[str, str]:
    """Verify SHA-256 of every manifest-indexed artifact AND recursively every confirmed snapshot."""
    root_resolved = Path(run_dir).resolve()
    verified_sha_by_rel: dict[str, str] = {}
    for relpath, expected_sha, label in iter_manifest_indexed_artifacts(manifest, phase=phase):
        prev = verified_sha_by_rel.get(relpath)
        if prev is not None:
            if prev != expected_sha:
                raise integrity_error(
                    label,
                    f"Conflicting SHA-256 digests recorded for {label}.",
                    phase=phase,
                )
            continue
        _, fpath = resolve_contained_path(
            root_resolved,
            relpath,
            field=label,
            phase=phase,
            escape_message=f"Artifact path '{label}' escapes job directory.",
        )
        actual = sha256_file(fpath, field=label, phase=phase)
        if actual != expected_sha:
            raise integrity_error(
                label,
                f"Artifact SHA-256 mismatch for {fpath.name}: got {actual[:12]}, expected {expected_sha[:12]}.",
                phase=phase,
            )
        verified_sha_by_rel[relpath] = actual

    verify_all_confirmed_snapshots(
        root_resolved,
        manifest,
        phase=phase,
        verified_sha_by_rel=verified_sha_by_rel,
    )

    run_status = validate_committed_manifest_semantics(manifest, phase=phase)
    artifacts = manifest["artifacts"]
    static_files = artifacts["static_files"]
    commits_idx = artifacts["commits"]
    opt_steps_idx = artifacts["opt_steps"]
    distograms_idx = artifacts["distograms"]
    num_commits = int(manifest["num_commits"])

    if manifest_requires_static_config_index(manifest, run_status=run_status):
        static_docs, eval_protocol, planned_total_steps = load_verified_static_config_docs(
            root_resolved,
            static_files,
            manifest=manifest,
            phase=phase,
            missing_hash_field="artifacts.static_files",
        )
        validate_committed_manifest_semantics(
            manifest,
            planned_total_steps=planned_total_steps,
            require_static_config_index=True,
            phase=phase,
        )

        if num_commits >= 1:
            problem_state_ids = sorted(
                str(st["state_id"]) for st in static_docs["config/problem_spec.json"]["states"]
            )
            disk_commits: list[dict[str, Any]] = []
            commit_fields: list[str] = []
            for seq, c_entry in enumerate(commits_idx):
                c_rel = str(c_entry["relpath"])
                c_sha = str(c_entry["sha256"])
                c_doc, c_act = read_json_strict(root_resolved / c_rel, field=c_rel, phase=phase)
                if c_act != c_sha or not isinstance(c_doc, Mapping):
                    raise integrity_error(c_rel, f"Commit file {c_rel} disagrees with manifest SHA-256.", phase=phase)
                validate_commit_index_entry_against_doc(
                    c_entry,
                    c_doc,
                    expected_seq=seq,
                    field_prefix=f"artifacts.commits[{seq}]",
                    phase=phase,
                )
                disk_commits.append(dict(c_doc))
                commit_fields.append(c_rel)

            disk_opt_steps: list[dict[str, Any]] = []
            opt_fields: list[str] = []
            for o_entry in opt_steps_idx:
                o_rel = str(o_entry["relpath"])
                o_sha = str(o_entry["sha256"])
                o_doc, o_act = read_json_strict(root_resolved / o_rel, field=o_rel, phase=phase)
                if o_act != o_sha or not isinstance(o_doc, Mapping):
                    raise integrity_error(
                        o_rel,
                        f"Optimization step file {o_rel} disagrees with manifest SHA-256.",
                        phase=phase,
                    )
                disk_opt_steps.append(dict(o_doc))
                opt_fields.append(o_rel)

            final_res = manifest.get("final_result")
            best_res = manifest.get("best_result")
            requires_complete = (run_status == RunStatus.COMPLETED) or (
                run_status == RunStatus.STOPPED and manifest.get("exportable") is True
            )
            commit_evals, auth_final, auth_best = validate_commit_and_opt_prefix(
                commit_docs=disk_commits,
                opt_step_docs=disk_opt_steps,
                eval_protocol=eval_protocol,
                expected_last_commit_seq=num_commits - 1,
                require_opt_steps=requires_complete,
                expected_state_ids=problem_state_ids,
                expected_final_doc=final_res["candidate_eval"] if isinstance(final_res, Mapping) else None,
                expected_best_doc=best_res["candidate_eval"] if isinstance(best_res, Mapping) else None,
                commit_fields=commit_fields,
                opt_step_fields=opt_fields,
                phase=phase,
            )
            verify_result_role_bindings(
                final_res,
                best_res,
                auth_final,
                auth_best,
                eval_protocol=eval_protocol,
                phase=phase,
            )
            _verify_evals_distogram_bindings(
                root_resolved,
                commit_evals,
                problem_state_ids=problem_state_ids,
                indexed_hashes=distograms_idx,
                verified_sha_by_rel=verified_sha_by_rel,
                phase=phase,
            )

    return verified_sha_by_rel


def load_and_verify_opt_steps_prefix(
    run_dir: str | os.PathLike[str],
    manifest: Mapping[str, Any] | None,
    *,
    step_index: int,
    file_hashes: Mapping[str, str] | None = None,
    phase: str = "storage.resume",
) -> tuple[tuple[int, dict[str, Any]], ...]:
    """Strictly read-only loader & validator for contiguous ``opt_steps/step_000000..step_{k-1}.json``."""
    if not is_nonbool_int(step_index) or step_index < 0:
        raise integrity_error(
            "opt_steps",
            f"Invalid requested opt_steps prefix length ({step_index!r}).",
            phase=phase,
        )
    if step_index == 0:
        return ()

    root_resolved = Path(run_dir).resolve()
    manifest_opt_by_step: dict[int, Mapping[str, Any]] = {}
    if isinstance(manifest, Mapping):
        artifacts = manifest.get("artifacts")
        if isinstance(artifacts, Mapping):
            raw_opt = artifacts.get("opt_steps")
            if raw_opt is not None:
                if not isinstance(raw_opt, (list, tuple)):
                    raise integrity_error(
                        "artifacts.opt_steps",
                        "Parent manifest artifacts.opt_steps must be a list.",
                        phase=phase,
                    )
                for idx, entry in enumerate(raw_opt):
                    if not isinstance(entry, Mapping):
                        if file_hashes is None or idx < step_index:
                            raise integrity_error(
                                f"artifacts.opt_steps[{idx}]",
                                "Malformed opt_steps entry in parent manifest.",
                                phase=phase,
                            )
                        continue
                    s_val = entry.get("source_step")
                    if not is_nonbool_int(s_val) or s_val != idx:
                        if file_hashes is None or idx < step_index:
                            raise integrity_error(
                                f"artifacts.opt_steps[{idx}].source_step",
                                f"Parent manifest opt_steps[{idx}] source_step ({s_val!r}) must equal {idx}.",
                                phase=phase,
                            )
                        continue
                    if "commit_seq" in entry:
                        c_val = entry.get("commit_seq")
                        if not is_nonbool_int(c_val) or c_val != idx + 1:
                            if file_hashes is None or idx < step_index:
                                raise integrity_error(
                                    f"artifacts.opt_steps[{idx}].commit_seq",
                                    f"Parent manifest opt_steps[{idx}] commit_seq ({c_val!r}) must equal {idx + 1}.",
                                    phase=phase,
                                )
                    manifest_opt_by_step[idx] = entry

    seen_rels: set[str] = set()
    verified: list[tuple[int, dict[str, Any]]] = []
    for s_idx in range(step_index):
        canonical_rel = f"opt_steps/step_{s_idx:06d}.json"
        if file_hashes is not None:
            exp_sha = file_hashes.get(canonical_rel)
            if not is_valid_sha256_hex(exp_sha):
                raise integrity_error(
                    canonical_rel,
                    f"Snapshot file_hashes is missing valid SHA-256 for required {canonical_rel}.",
                    phase=phase,
                )
            rel = canonical_rel
            m_entry = manifest_opt_by_step.get(s_idx)
            if m_entry is not None:
                m_rel = m_entry.get("relpath")
                m_sha = m_entry.get("sha256")
                if m_rel != rel or not is_valid_sha256_hex(m_sha) or str(m_sha) != str(exp_sha):
                    raise integrity_error(
                        canonical_rel,
                        f"Parent manifest opt_steps[{s_idx}] disagrees with snapshot file_hashes.",
                        phase=phase,
                    )
        else:
            m_entry = manifest_opt_by_step.get(s_idx)
            if m_entry is None:
                raise integrity_error(
                    canonical_rel,
                    f"Parent manifest is missing required opt_step record {s_idx} (needed for prefix [0..{step_index - 1}]).",
                    phase=phase,
                )
            rel = validate_safe_relative_posix_path(
                m_entry.get("relpath"),
                field=f"artifacts.opt_steps[{s_idx}].relpath",
                phase=phase,
            )
            exp_sha = m_entry.get("sha256")
            if not is_valid_sha256_hex(exp_sha):
                raise integrity_error(
                    rel,
                    f"Parent manifest opt_steps[{s_idx}] is missing valid SHA-256 digest.",
                    phase=phase,
                )

        if rel in seen_rels:
            raise integrity_error(rel, f"Duplicate opt_step relpath {rel}.", phase=phase)
        seen_rels.add(rel)

        _, fpath = resolve_contained_path(
            root_resolved,
            rel,
            field=rel,
            phase=phase,
            escape_message=f"Parent opt_step path '{rel}' escapes parent job directory.",
        )
        step_obj, actual_sha = read_json_strict(fpath, field=rel, phase=phase)
        if actual_sha != str(exp_sha):
            raise integrity_error(
                rel,
                f"Parent opt_step {fpath.name} SHA-256 mismatch: got {actual_sha[:12]}, expected {str(exp_sha)[:12]}.",
                phase=phase,
            )
        validated = validate_opt_step_record(
            step_obj,
            expected_source_step=s_idx,
            field=rel,
            phase=phase,
        )
        verified.append((s_idx, validated))

    return tuple(verified)
