"""Pure-stdlib path safety, artifact bindings, static config, and manifest integrity checks.

Owns destination isolation, safe relative POSIX paths, problem blob and distogram
bindings, schedule step budget checks, static config bundle verification, and
manifest/snapshot artifact indexing and semantic checks. Depends only on stdlib,
_contracts_base, and _contracts_records.
"""

from __future__ import annotations

from enum import Enum
from functools import partial
import os
from pathlib import Path
from typing import Any, Final, Literal, Mapping, Sequence

from hallucination_lab._contracts_base import (
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    TERMINAL_RUN_STATUSES,
    VALID_MSA_SAMPLING_MODES,
    _integrity_error,
    _is_nonbool_int,
    _is_nonempty_plain_str,
    _is_plain_str,
    _is_strict_finite_real,
    _is_strict_int,
    _is_valid_sha256_hex_str,
    _parse_known_production_valid_scope,
    canonical_typed_json_equal,
    sha256_canonical_json,
    validate_canonical_json_mapping,
    validate_path_value,
)
from hallucination_lab._contracts_records import (
    reconstruct_eval_protocol_strict,
    reconstruct_result_strict,
)


# ---------------------------------------------------------------------------
# Path containment, destination isolation, and safe relative POSIX paths
# ---------------------------------------------------------------------------

def _resolve_path_strict_false(
    path: str | os.PathLike[str],
    *,
    field: str,
    phase: str,
) -> Path:
    try:
        raw = os.fspath(path)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("Path must be a non-empty string.")
        return Path(raw).resolve(strict=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.DESTINATION,
                phase=phase,
                field=field,
                impact="Destination or source path cannot be resolved safely.",
                message=f"Unable to resolve path safely ({type(exc).__name__}).",
            )
        ) from exc


def is_path_within_directory(
    candidate: str | os.PathLike[str],
    root: str | os.PathLike[str],
) -> bool:
    """Resolve symlinks and ``..`` on both paths; return True iff candidate == root or inside root."""
    cand_resolved = Path(os.fspath(candidate)).resolve(strict=False)
    root_resolved = Path(os.fspath(root)).resolve(strict=False)
    return cand_resolved == root_resolved or cand_resolved.is_relative_to(root_resolved)


def validate_destination_outside_sources(
    destination: str | os.PathLike[str],
    source_dirs: Sequence[str | os.PathLike[str]],
    *,
    field: str = "output_dir",
    phase: str = "destination.isolation",
) -> Path:
    """Resolve symlinks/``..`` and reject if ``destination`` is any source dir or inside its subtree.

    Strictly read-only (performs no filesystem writes) and depends only on Python stdlib so
    ``storage``, ``reports``, ``runtime``, and ``api`` share one authoritative path constraint
    without violating the dependency DAG.

    Returns the resolved destination ``Path``. Raises ``HallucinationLabError(ErrorCode.DESTINATION)``
    with a safe diagnostic message (never embedding full paths) on containment violation or
    unresolvable paths (e.g. symlink loops).
    """
    if isinstance(source_dirs, (str, bytes, os.PathLike)):
        raise TypeError(
            "source_dirs must be a sequence of path-like items (e.g. (source_dir,)), not a bare path."
        )
    dest_resolved = _resolve_path_strict_false(destination, field=field, phase=phase)
    for src in source_dirs:
        src_resolved = _resolve_path_strict_false(src, field=field, phase=phase)
        if dest_resolved == src_resolved or dest_resolved.is_relative_to(src_resolved):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.DESTINATION,
                    phase=phase,
                    field=field,
                    impact="Destination conflicts with a read-only source job directory.",
                    message="Destination must be a new directory outside the source job tree.",
                )
            )
    return dest_resolved


def validate_safe_relative_posix_path(
    relpath: Any,
    *,
    field: str,
    phase: str = "integrity",
) -> str:
    """Validate that ``relpath`` is an OS-encodable, canonical relative POSIX path.

    Rejects non-strings, empty/whitespace strings, NUL bytes, OS-unencodable strings
    (e.g. lone high surrogates ``\ud800``), leading ``/`` or ``\\``, backslashes,
    and empty/``.``/``..`` segments with ``ErrorCode.INTEGRITY``. Preserves legal
    POSIX ``surrogateescape`` filenames (``\udc80.. \udcff``), Unicode, and spaces.
    """
    if not isinstance(relpath, str) or isinstance(relpath, Enum):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored relative path is missing or has invalid type.",
                message=f"Relative path for {field} must be a string.",
            )
        )
    checked, path_err = validate_path_value(relpath)
    if path_err is not None or checked is None:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact=f"Stored relative path is invalid for filesystem resolution ({path_err}).",
                message=f"Relative path for {field} is invalid ({path_err}).",
            )
        )
    if checked.startswith("/") or checked.startswith("\\") or "\\" in checked:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored path must be a safe relative POSIX path.",
                message=f"Relative path for {field} must be a safe POSIX relative path.",
            )
        )
    parts = checked.split("/")
    if any(seg in ("", ".", "..") for seg in parts):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Stored relative path contains illegal traversal or empty segments.",
                message=f"Relative path for {field} contains illegal path segments.",
            )
        )
    return checked


def _validate_safe_manifest_relpath(
    relpath: Any,
    *,
    label: str,
    phase: str,
) -> str:
    return validate_safe_relative_posix_path(relpath, field=label, phase=phase)


# ---------------------------------------------------------------------------
# Problem blob and distogram artifact paths and binding
# ---------------------------------------------------------------------------

PROBLEM_BLOB_DIR_RELPATH: Final[str] = "artifacts/problem_blobs"


def problem_blob_relpath(sha256_hex: str) -> str:
    """Return canonical job-relative blob path ``artifacts/problem_blobs/<sha256>.bin``."""
    if not _is_valid_sha256_hex_str(sha256_hex):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="storage.blob",
                field="problem_blob",
                impact="Problem blob path requires a valid 64-hex SHA-256 digest.",
                message="Problem blob SHA-256 digest must be a 64-character lowercase hex string.",
            )
        )
    return f"{PROBLEM_BLOB_DIR_RELPATH}/{sha256_hex}.bin"


def parse_problem_blob_relpath(
    relpath: str,
    *,
    field: str = "problem_blob",
    phase: str = "storage.integrity",
) -> str:
    """Validate canonical ``artifacts/problem_blobs/<64-hex>.bin`` path and return its SHA-256 hex."""
    if not isinstance(relpath, str):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob relative path must be a canonical path string.",
                message="Problem blob relative path must be a string.",
            )
        )
    prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    if not relpath.startswith(prefix) or not relpath.endswith(".bin"):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob relative path disagrees with canonical artifacts/problem_blobs/<sha256>.bin layout.",
                message="Problem blob relative path does not match canonical artifacts/problem_blobs/<sha256>.bin layout.",
            )
        )
    sha_part = relpath[len(prefix):-4]
    if not _is_valid_sha256_hex_str(sha_part):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Problem blob filename does not contain a valid 64-hex SHA-256 digest.",
                message="Problem blob filename does not contain a valid 64-hex SHA-256 digest.",
            )
        )
    return sha_part


DISTOGRAM_REQUIRED_ARRAY_KEYS: Final[tuple[str, ...]] = (
    "logits",
    "probs",
    "bin_edges",
    "contact_probs",
    "pair_valid_mask",
)


def compute_distogram_key_digest(
    *,
    state_id: str,
    seq_digest: str,
    eval_protocol_digest: str,
    topology_digest: str,
    atom_map_digest: str,
    identity_digest: str,
    bin_endpoint_convention: str,
    content_digest: str,
) -> str:
    """Compute the authoritative content-addressed Distogram artifact key digest."""
    return sha256_canonical_json({
        "state_id": state_id,
        "seq_digest": seq_digest,
        "eval_protocol_digest": eval_protocol_digest,
        "topology_digest": topology_digest,
        "atom_map_digest": atom_map_digest,
        "identity_digest": identity_digest,
        "bin_endpoint_convention": bin_endpoint_convention,
        "content_digest": content_digest,
    })


def expected_distogram_relpaths(state_id: str, key_digest: str) -> tuple[str, str]:
    """Return canonical short (16-hex) and full (64-hex collision fallback) Distogram ``.npz`` relpaths."""
    safe_sid = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in state_id)
    return (
        f"artifacts/distograms/{safe_sid}_{key_digest[:16]}.npz",
        f"artifacts/distograms/{safe_sid}_{key_digest}.npz",
    )


def distogram_meta_relpath(
    npz_relpath: Any,
    *,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> str:
    """Validate canonical Distogram ``.npz`` relpath and return its paired ``.meta.json`` sidecar relpath."""
    rel = validate_safe_relative_posix_path(npz_relpath, field=field, phase=phase)
    if (
        not rel.startswith("artifacts/distograms/")
        or not rel.endswith(".npz")
        or len(rel) <= len("artifacts/distograms/.npz")
        or rel.count("/") != 2
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=field,
                impact="Distogram artifact relpath violates canonical artifacts/distograms/<name>.npz layout.",
                message=f"Distogram relpath for {field} must lie directly under artifacts/distograms/*.npz.",
            )
        )
    return rel[:-4] + ".meta.json"


def resolve_distogram_ref_paths(
    ref_info: Any,
    *,
    indexed_hashes: Mapping[str, Any] | None = None,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> tuple[str, str, str, str]:
    """Validate Distogram ref path/SHA fields and paired ``.meta.json`` index entry.

    Returns ``(npz_relpath, npz_sha256, meta_relpath, meta_sha256)``. When
    ``indexed_hashes`` is ``None``, ``meta_sha256`` is returned as ``""``.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(ref_info, Mapping):
        raise _err(field, "Malformed Distogram reference entry.", f"Distogram reference for {field} must be a mapping.")
    npz_rel = validate_safe_relative_posix_path(ref_info.get("relpath"), field=f"{field}.relpath", phase=phase)
    meta_rel = distogram_meta_relpath(npz_rel, field=f"{field}.relpath", phase=phase)
    npz_sha = ref_info.get("sha256")
    if not _is_valid_sha256_hex_str(npz_sha):
        raise _err(
            f"{field}.sha256",
            "Distogram reference lacks a valid 64-hex lowercase SHA-256 digest.",
            f"Distogram reference for {field} has invalid sha256.",
        )

    meta_sha = ""
    if indexed_hashes is not None:
        if not isinstance(indexed_hashes, Mapping):
            raise _err(
                "artifacts.distograms",
                "Distogram SHA-256 index is missing or malformed.",
                "Distogram artifact index must be a mapping.",
            )
        idx_npz = indexed_hashes.get(npz_rel)
        if not _is_valid_sha256_hex_str(idx_npz) or idx_npz != npz_sha:
            raise _err(
                field,
                "Distogram reference NPZ relpath/SHA disagrees with verified artifact index.",
                f"Distogram NPZ {npz_rel} for {field} is missing or mismatched in artifact index.",
            )
        idx_meta = indexed_hashes.get(meta_rel)
        if not _is_valid_sha256_hex_str(idx_meta):
            raise _err(
                f"{field}.meta",
                "Distogram sidecar metadata (.meta.json) is missing or has invalid SHA-256 in artifact index.",
                f"Distogram sidecar {meta_rel} for {field} is missing or mismatched in artifact index.",
            )
        meta_sha = str(idx_meta)
    return npz_rel, str(npz_sha), meta_rel, meta_sha


def validate_distogram_ref_binding(
    ref_info: Any,
    *,
    state_id: str,
    seq_digest: str,
    eval_protocol_digest: str,
    expected_topology_digest: str,
    expected_atom_map_digest: str,
    expected_identity_digest: str,
    indexed_hashes: Mapping[str, Any] | None = None,
    meta_doc: Mapping[str, Any] | None = None,
    require_meta_doc: bool = True,
    field: str = "distogram_refs",
    phase: str = "integrity",
) -> tuple[str, str, str, str]:
    """Pure-contract atomic binding check for a persisted Distogram reference and its ``.meta.json`` sidecar.

    Enforces atomic binding without decoding NPZ files in stdlib:
    - Exact schema version, ``state_id``, 64-hex ``sha256`` & ``content_digest``, and required
      5-array descriptor structure (``logits``, ``probs``, ``bin_edges``, ``contact_probs``,
      ``pair_valid_mask``).
    - Exact agreement of ``topology_digest``, ``atom_map_digest``, and ``identity_digest`` with
      the parent commit's ``CandidateEval``.
    - Content-addressed ``relpath`` consistency against recomputed ``compute_distogram_key_digest``
      binding ``(state_id, seq_digest, eval_protocol_digest, topology_digest, atom_map_digest,
      identity_digest, bin_endpoint_convention, content_digest)``.
    - Indexed ``.npz`` and ``.meta.json`` SHA-256 verification when ``indexed_hashes`` is supplied.
    - Exact typed JSON equality between ``ref_info`` and the SHA-verified ``meta_doc`` sidecar.
    """
    _err = partial(_integrity_error, phase)

    npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
        ref_info,
        indexed_hashes=indexed_hashes,
        field=field,
        phase=phase,
    )
    assert isinstance(ref_info, Mapping)

    ver = ref_info.get("version")
    if not _is_strict_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "Distogram reference has missing or unsupported schema version.",
            f"Distogram reference for {field} has invalid version ({ver!r}).",
        )
    ref_sid = ref_info.get("state_id")
    if not _is_plain_str(ref_sid) or ref_sid != state_id:
        raise _err(
            f"{field}.state_id",
            "Distogram reference state_id disagrees with commit state.",
            f"Distogram reference state_id ({ref_sid!r}) disagrees with state {state_id!r}.",
        )
    content_digest = ref_info.get("content_digest")
    if not _is_valid_sha256_hex_str(content_digest):
        raise _err(
            f"{field}.content_digest",
            "Distogram reference lacks a valid 64-hex lowercase SHA-256 content_digest.",
            f"Distogram reference for {field} has invalid content_digest.",
        )
    bin_conv = ref_info.get("bin_endpoint_convention")
    if not _is_nonempty_plain_str(bin_conv):
        raise _err(
            f"{field}.bin_endpoint_convention",
            "Distogram reference is missing a valid bin_endpoint_convention.",
            f"Distogram reference for {field} has invalid bin_endpoint_convention.",
        )

    for d_key, exp_val in (
        ("topology_digest", expected_topology_digest),
        ("atom_map_digest", expected_atom_map_digest),
        ("identity_digest", expected_identity_digest),
    ):
        got_val = ref_info.get(d_key)
        if not _is_nonempty_plain_str(got_val) or not _is_nonempty_plain_str(exp_val) or got_val != exp_val:
            raise _err(
                f"{field}.{d_key}",
                f"Distogram {d_key} disagrees with commit CandidateEval for state {state_id!r}.",
                f"Distogram {d_key} mismatch for {field}.",
            )

    arrays_meta = ref_info.get("arrays")
    if not isinstance(arrays_meta, Mapping) or set(arrays_meta.keys()) != set(DISTOGRAM_REQUIRED_ARRAY_KEYS):
        raise _err(
            f"{field}.arrays",
            "Distogram reference arrays descriptor is missing required Distogram array entries.",
            f"Distogram reference for {field} has invalid arrays metadata.",
        )
    for ak in DISTOGRAM_REQUIRED_ARRAY_KEYS:
        am = arrays_meta.get(ak)
        if not isinstance(am, Mapping):
            raise _err(
                f"{field}.arrays",
                f"Distogram array descriptor '{ak}' must be a mapping.",
                f"Distogram reference for {field} has malformed arrays.{ak}.",
            )
        adtype = am.get("dtype")
        sdtype = am.get("stored_dtype")
        ashape = am.get("shape")
        if (
            not _is_nonempty_plain_str(adtype)
            or (sdtype is not None and not _is_nonempty_plain_str(sdtype))
            or not isinstance(ashape, (list, tuple))
            or any(not _is_strict_int(dim) or dim < 0 for dim in ashape)
        ):
            raise _err(
                f"{field}.arrays",
                f"Distogram array descriptor '{ak}' has invalid dtype or shape.",
                f"Distogram reference for {field} has invalid arrays.{ak} shape/dtype.",
            )

    if not _is_nonempty_plain_str(seq_digest) or not _is_nonempty_plain_str(eval_protocol_digest):
        raise _err(
            field,
            "Commit record lacks valid seq_digest or eval_protocol_digest for Distogram binding.",
            f"Missing seq_digest or eval_protocol_digest while binding {field}.",
        )
    expected_key_dig = compute_distogram_key_digest(
        state_id=state_id,
        seq_digest=seq_digest,
        eval_protocol_digest=eval_protocol_digest,
        topology_digest=expected_topology_digest,
        atom_map_digest=expected_atom_map_digest,
        identity_digest=expected_identity_digest,
        bin_endpoint_convention=bin_conv,
        content_digest=content_digest,
    )
    short_rel, full_rel = expected_distogram_relpaths(state_id, expected_key_dig)
    if npz_rel not in (short_rel, full_rel):
        raise _err(
            f"{field}.relpath",
            "Distogram reference relpath disagrees with content-addressed commit/state/sequence/eval/content key.",
            f"Distogram relpath {npz_rel!r} disagrees with expected content-addressed binding for state {state_id!r}.",
        )

    if require_meta_doc or meta_doc is not None:
        if not isinstance(meta_doc, Mapping):
            raise _err(
                f"{field}.meta",
                "Distogram sidecar metadata (.meta.json) is missing or malformed.",
                f"Distogram sidecar metadata for {field} must be a JSON object.",
            )
        if not canonical_typed_json_equal(ref_info, meta_doc):
            raise _err(
                f"{field}.meta",
                "Distogram reference disagrees with verified on-disk .meta.json sidecar.",
                f"Distogram reference for {field} disagrees with verified sidecar {meta_rel}.",
            )

    return npz_rel, npz_sha, meta_rel, meta_sha


def _validate_manifest_relpath_and_sha(
    relpath: Any,
    sha256_hex: Any,
    *,
    label: str,
    phase: str,
) -> tuple[str, str]:
    relpath = _validate_safe_manifest_relpath(relpath, label=label, phase=phase)
    if not _is_valid_sha256_hex_str(sha256_hex):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=label,
                impact="Manifest artifact index entry lacks a valid 64-hex SHA-256 digest.",
                message=f"Artifact index entry for {label} has invalid SHA-256 digest.",
            )
        )
    if relpath == PROBLEM_BLOB_DIR_RELPATH or relpath.startswith(f"{PROBLEM_BLOB_DIR_RELPATH}/"):
        fname_sha = parse_problem_blob_relpath(relpath, field=label, phase=phase)
        if fname_sha != sha256_hex:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Problem blob relative path disagrees with canonical artifacts/problem_blobs/<sha256>.bin layout.",
                    message=f"Problem blob index entry for {label} disagrees with recorded SHA-256.",
                )
            )
    return relpath, sha256_hex


# ---------------------------------------------------------------------------
# Schedule step budget and static config document bundle validation
# ---------------------------------------------------------------------------

REQUIRED_STATIC_CONFIG_RELPATHS: Final[tuple[str, ...]] = (
    "config/resolved_config.json",
    "config/problem_spec.json",
    "config/schedule_spec.json",
    "config/eval_protocol.json",
)

SCHEDULE_SPEC_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {"version", "planned_total_steps", "schedule_spec_digest"}
)


def compute_schedule_total_steps(
    schedule_cfg: Mapping[str, Any],
    *,
    field: str = "schedule",
    phase: str = "integrity",
) -> int:
    """Single pure-host authoritative schedule planned-step budget matching ``core/schedule.py``.

    Supports all 5 built-in schedule kinds (``constant``, ``phased`` incl. ``terminal_spec`` and
    empty ``phases``, ``colabdesign_3stage``, ``bindcraft2_3stage``, ``switchcraft_4stage``) plus
    the ``AdaptivePlateauSchedule`` wrapper (which preserves ``base_schedule.total_steps``).
    No I/O and no NumPy/JAX imports; reusable across ``contracts``, ``storage``, ``reports``,
    ``config``, and ``api``.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(schedule_cfg, Mapping):
        raise _err(field, "Schedule configuration must be a JSON object.", f"{field} must be a mapping.")

    ap = schedule_cfg.get("adaptive_plateau")
    if ap is not None:
        if not isinstance(ap, Mapping):
            raise _err(
                f"{field}.adaptive_plateau",
                "Schedule adaptive_plateau must be a mapping or null.",
                f"{field}.adaptive_plateau must be a mapping or null.",
            )
        if "enabled" in ap and not isinstance(ap.get("enabled"), bool):
            raise _err(
                f"{field}.adaptive_plateau.enabled",
                "Schedule adaptive_plateau.enabled must be a boolean.",
                f"{field}.adaptive_plateau.enabled must be bool.",
            )

    raw_kind = schedule_cfg.get("kind", "phased")
    if not isinstance(raw_kind, str) or not raw_kind.strip():
        raise _err(f"{field}.kind", "Schedule kind must be a non-empty string.", f"Invalid {field}.kind.")
    kind = raw_kind

    if kind == "constant":
        if "total_steps" not in schedule_cfg:
            raise _err(
                f"{field}.total_steps",
                "Constant schedule requires total_steps.",
                f"Missing {field}.total_steps for constant schedule.",
            )
        ts = schedule_cfg.get("total_steps")
        if not _is_nonbool_int(ts) or ts < 0:
            raise _err(
                f"{field}.total_steps",
                "Constant schedule total_steps must be a non-negative non-bool integer.",
                f"Invalid {field}.total_steps ({ts!r}).",
            )
        return int(ts)

    if kind == "phased":
        phases = schedule_cfg.get("phases")
        if not isinstance(phases, (list, tuple)):
            raise _err(
                f"{field}.phases",
                "Phased schedule requires a phases list.",
                f"{field}.phases must be a list.",
            )
        total = 0
        for idx, ph in enumerate(phases):
            if not isinstance(ph, Mapping):
                raise _err(
                    f"{field}.phases[{idx}]",
                    "Phased schedule entry must be a mapping.",
                    f"{field}.phases[{idx}] must be a mapping.",
                )
            steps = ph.get("steps")
            if not _is_nonbool_int(steps) or steps < 1:
                raise _err(
                    f"{field}.phases[{idx}].steps",
                    "Each schedule phase requires steps >= 1 (non-bool int).",
                    f"{field}.phases[{idx}].steps must be a positive integer.",
                )
            total += int(steps)

        terminal_rule = schedule_cfg.get("terminal_rule", "last_phase_end")
        if not isinstance(terminal_rule, str) or terminal_rule not in ("last_phase_end", "explicit"):
            raise _err(
                f"{field}.terminal_rule",
                "Unsupported phased schedule terminal_rule.",
                f"{field}.terminal_rule must be 'last_phase_end' or 'explicit'.",
            )
        term_spec = schedule_cfg.get("terminal_spec")
        if term_spec is not None and not isinstance(term_spec, Mapping):
            raise _err(
                f"{field}.terminal_spec",
                "Schedule terminal_spec must be a mapping or null.",
                f"{field}.terminal_spec must be a mapping or null.",
            )
        if total == 0 and term_spec is None:
            raise _err(
                f"{field}.terminal_spec",
                "Zero-step phased schedule requires an explicit terminal_spec.",
                f"{field} with empty phases requires non-null terminal_spec.",
            )
        if total > 0 and terminal_rule == "explicit" and term_spec is None:
            raise _err(
                f"{field}.terminal_spec",
                "Explicit terminal_rule requires a non-null terminal_spec.",
                f"{field} with terminal_rule='explicit' requires terminal_spec.",
            )
        return total

    preset_iter_defaults: dict[str, tuple[tuple[str, int], ...]] = {
        "colabdesign_3stage": (("soft_iters", 300), ("temp_iters", 100), ("hard_iters", 10)),
        "bindcraft2_3stage": (("logit_iters", 75), ("anneal_iters", 45), ("hard_iters", 15)),
        "switchcraft_4stage": (
            ("warmup_iters", 30),
            ("explore_iters", 100),
            ("anneal_iters", 100),
            ("hard_iters", 10),
        ),
    }
    if kind in preset_iter_defaults:
        total = 0
        for key, default_val in preset_iter_defaults[kind]:
            val = schedule_cfg.get(key, default_val)
            if not _is_nonbool_int(val) or val < 0:
                raise _err(
                    f"{field}.{key}",
                    f"Preset schedule {key} must be a non-negative non-bool integer.",
                    f"Invalid {field}.{key} ({val!r}).",
                )
            total += int(val)
        if total < 1:
            raise _err(
                field,
                f"Preset schedule {kind!r} requires total planned steps >= 1.",
                f"{field} ({kind!r}) has zero total planned steps.",
            )
        return total

    raise _err(f"{field}.kind", "Unsupported schedule.kind.", f"Unsupported schedule.kind: {kind!r}.")


def resolve_planned_total_steps(
    schedule_spec_doc: Mapping[str, Any],
    *,
    effective_schedule_cfg: Mapping[str, Any] | None = None,
    field: str = "config/schedule_spec.json",
    phase: str = "integrity",
) -> int:
    """Resolve and strictly cross-check the global planned update budget ``N`` from ``schedule_spec.json``.

    Validates ``version == SCHEMA_VERSION``, strips ``SCHEDULE_SPEC_METADATA_KEYS`` to verify exact
    typed equality with ``effective_schedule_cfg`` when provided, computes ``N`` via
    ``compute_schedule_total_steps``, and checks consistency with optional ``planned_total_steps``
    and ``schedule_spec_digest`` metadata recorded from the constructed ``core`` schedule.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(schedule_spec_doc, Mapping):
        raise _err(field, "schedule_spec.json must be a JSON object.", f"{field} must be a mapping.")
    ver = schedule_spec_doc.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err(
            f"{field}.version",
            "schedule_spec.json has missing or unsupported version.",
            f"Invalid {field}.version ({ver!r}); expected {SCHEMA_VERSION}.",
        )

    spec_body = {
        k: v for k, v in schedule_spec_doc.items() if k not in SCHEDULE_SPEC_METADATA_KEYS
    }
    if effective_schedule_cfg is not None:
        if not isinstance(effective_schedule_cfg, Mapping):
            raise _err(
                "config/resolved_config.json",
                "resolved_config.json effective.schedule must be a mapping.",
                "resolved_config.json effective.schedule must be a mapping.",
            )
        if not canonical_typed_json_equal(spec_body, effective_schedule_cfg):
            raise _err(
                field,
                "schedule_spec.json disagrees with resolved_config.json effective.schedule.",
                "Persisted schedule_spec.json does not match resolved_config.json effective.schedule.",
            )

    computed = compute_schedule_total_steps(spec_body, field=field, phase=phase)

    if "planned_total_steps" in schedule_spec_doc:
        recorded = schedule_spec_doc.get("planned_total_steps")
        if not _is_nonbool_int(recorded) or recorded < 0:
            raise _err(
                f"{field}.planned_total_steps",
                "schedule_spec.json planned_total_steps must be a non-negative non-bool integer.",
                f"Invalid {field}.planned_total_steps ({recorded!r}).",
            )
        if recorded != computed:
            raise _err(
                f"{field}.planned_total_steps",
                "schedule_spec.json planned_total_steps disagrees with schedule specification.",
                f"{field}.planned_total_steps ({recorded}) != computed schedule budget ({computed}).",
            )

    if "schedule_spec_digest" in schedule_spec_doc:
        sdig = schedule_spec_doc.get("schedule_spec_digest")
        if sdig is not None and (not isinstance(sdig, str) or not sdig.strip()):
            raise _err(
                f"{field}.schedule_spec_digest",
                "schedule_spec.json schedule_spec_digest must be a non-empty string or null.",
                f"Invalid {field}.schedule_spec_digest.",
            )

    return computed


def validate_static_config_docs(
    *,
    manifest: Mapping[str, Any],
    resolved_config_doc: Mapping[str, Any],
    problem_spec_doc: Mapping[str, Any],
    schedule_spec_doc: Mapping[str, Any],
    eval_protocol_doc: Mapping[str, Any],
    phase: str = "integrity",
) -> tuple[EvalProtocol, int]:
    """Validate all 4 required persisted static config JSON documents against ``manifest``.

    Pure stdlib, no I/O. Verifies:
    - ``config/resolved_config.json``: ``version == 1``, recomputed
      ``sha256_canonical_json(effective) == config_digest == manifest["config_digest"]``.
    - ``config/problem_spec.json``: ``version == 1``, required identity fields, canonical
      ``init_vars_blob_rel`` bound in ``manifest.artifacts.static_files`` when present, and
      optional ``problem_digest == manifest["input_digest"]``.
    - ``config/schedule_spec.json``: exact typed match against ``effective["schedule"]``,
      single pure-host planned update budget ``N``, and optional ``planned_total_steps`` /
      ``schedule_spec_digest`` consistency.
    - ``config/eval_protocol.json``: strict non-bool reconstruction and digest binding against
      ``manifest["eval_protocol_digest"]``.

    Returns ``(eval_protocol, planned_total_steps)``.
    """
    _err = partial(_integrity_error, phase)

    # 1. config/resolved_config.json
    if not isinstance(resolved_config_doc, Mapping):
        raise _err("config/resolved_config.json", "resolved_config.json must be a JSON object.", "Invalid resolved_config.json.")
    rc_ver = resolved_config_doc.get("version")
    if not _is_nonbool_int(rc_ver) or rc_ver != SCHEMA_VERSION:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json has missing or unsupported version.",
            f"Invalid resolved_config.json version ({rc_ver!r}).",
        )
    effective = resolved_config_doc.get("effective")
    if not isinstance(effective, Mapping) or not effective:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json is missing non-empty effective configuration.",
            "resolved_config.json missing effective mapping.",
        )
    if not isinstance(effective.get("schedule"), Mapping):
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json effective configuration is missing schedule mapping.",
            "resolved_config.json effective.schedule must be a mapping.",
        )
    try:
        recomputed_cfg_digest = sha256_canonical_json(effective)
    except (TypeError, ValueError) as exc:
        raise _err(
            "config/resolved_config.json",
            "resolved_config.json effective configuration contains non-canonical JSON values.",
            f"Cannot hash resolved_config.json effective ({type(exc).__name__}).",
        ) from exc
    claimed_cfg_digest = resolved_config_doc.get("config_digest")
    if (
        not _is_valid_sha256_hex_str(claimed_cfg_digest)
        or claimed_cfg_digest != recomputed_cfg_digest
        or claimed_cfg_digest != manifest.get("config_digest")
    ):
        raise _err(
            "config_digest",
            "Recomputed resolved_config.json effective digest disagrees with config_digest or manifest.",
            "Source resolved_config.json effective digest mismatch.",
        )

    # 2. config/problem_spec.json
    if not isinstance(problem_spec_doc, Mapping):
        raise _err("config/problem_spec.json", "problem_spec.json must be a JSON object.", "Invalid problem_spec.json.")
    ps_ver = problem_spec_doc.get("version")
    if not _is_nonbool_int(ps_ver) or ps_ver != SCHEMA_VERSION:
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json has missing or unsupported version.",
            f"Invalid problem_spec.json version ({ps_ver!r}).",
        )
    aa_alpha = problem_spec_doc.get("aa_alphabet")
    if (
        not isinstance(aa_alpha, (list, tuple))
        or not aa_alpha
        or any(not isinstance(tok, str) or not tok for tok in aa_alpha)
    ):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid aa_alphabet.",
            "Invalid problem_spec.json aa_alphabet.",
        )
    if not _is_nonbool_int(problem_spec_doc.get("root_seed")):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid integer root_seed.",
            "Invalid problem_spec.json root_seed.",
        )
    eff_run = effective.get("run")
    if isinstance(eff_run, Mapping) and "root_seed" in eff_run:
        eff_rseed = eff_run.get("root_seed")
        if not _is_nonbool_int(eff_rseed) or eff_rseed != problem_spec_doc["root_seed"]:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json root_seed disagrees with resolved_config.json effective.run.root_seed.",
                "problem_spec.json root_seed mismatch against resolved_config.json.",
            )
    init_mode = problem_spec_doc.get("init_mode")
    if not isinstance(init_mode, str) or not init_mode.strip():
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing valid init_mode.",
            "Invalid problem_spec.json init_mode.",
        )
    design_vars = problem_spec_doc.get("design_vars")
    if not isinstance(design_vars, Mapping) or any(
        not isinstance(vk, str) or not vk.strip() or not _is_nonbool_int(vl) or vl < 1
        for vk, vl in design_vars.items()
    ):
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json has missing or malformed design_vars mapping.",
            "Invalid problem_spec.json design_vars.",
        )
    states = problem_spec_doc.get("states")
    if not isinstance(states, (list, tuple)) or not states:
        raise _err(
            "config/problem_spec.json",
            "problem_spec.json is missing non-empty states list.",
            "Invalid problem_spec.json states.",
        )
    seen_sids: set[str] = set()
    for si, st in enumerate(states):
        if not isinstance(st, Mapping):
            raise _err(
                f"config/problem_spec.json.states[{si}]",
                "problem_spec.json state entry must be a mapping.",
                f"Invalid problem_spec.json states[{si}].",
            )
        sid = st.get("state_id")
        if not isinstance(sid, str) or not sid.strip() or sid in seen_sids:
            raise _err(
                f"config/problem_spec.json.states[{si}].state_id",
                "problem_spec.json state entry has missing or duplicate state_id.",
                f"Invalid or duplicate state_id in problem_spec.json states[{si}].",
            )
        seen_sids.add(sid)

    iv_blob_rel = problem_spec_doc.get("init_vars_blob_rel")
    if iv_blob_rel is not None:
        iv_sha = parse_problem_blob_relpath(
            iv_blob_rel,
            field="config/problem_spec.json.init_vars_blob_rel",
            phase=phase,
        )
        static_files = manifest.get("artifacts", {}).get("static_files") if isinstance(manifest.get("artifacts"), Mapping) else None
        if not isinstance(static_files, Mapping) or static_files.get(iv_blob_rel) != iv_sha:
            raise _err(
                "config/problem_spec.json.init_vars_blob_rel",
                "problem_spec.json init_vars_blob_rel is missing or mismatched in manifest artifacts.static_files.",
                "init_vars_blob_rel is not consistently indexed in manifest artifacts.static_files.",
            )

    eff_model = effective.get("model")
    eff_msa_sampling = (
        eff_model.get("msa_sampling", "af3")
        if isinstance(eff_model, Mapping)
        else "af3"
    )
    if not isinstance(eff_msa_sampling, str) or eff_msa_sampling not in VALID_MSA_SAMPLING_MODES:
        raise _err(
            "model.msa_sampling",
            "resolved_config.json effective.model.msa_sampling has an unsupported value.",
            "Invalid resolved_config.json model.msa_sampling.",
        )
    if "msa_sampling" in problem_spec_doc:
        ps_msa = problem_spec_doc.get("msa_sampling")
        if not isinstance(ps_msa, str) or ps_msa not in VALID_MSA_SAMPLING_MODES:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json msa_sampling has an unsupported value.",
                "Invalid problem_spec.json msa_sampling.",
            )
        if ps_msa != eff_msa_sampling:
            raise _err(
                "model.msa_sampling",
                "problem_spec.json msa_sampling disagrees with resolved_config.json effective.model.msa_sampling.",
                "problem_spec.json msa_sampling mismatch against resolved_config.json.",
            )
    elif eff_msa_sampling == "fixed":
        raise _err(
            "model.msa_sampling",
            "problem_spec.json is missing required msa_sampling='fixed' binding.",
            "problem_spec.json missing msa_sampling for fixed MSA strategy.",
        )
    if "msa_num_msa" in problem_spec_doc:
        ps_num_msa = problem_spec_doc.get("msa_num_msa")
        if not _is_nonbool_int(ps_num_msa) or ps_num_msa < 1:
            raise _err(
                "config/problem_spec.json",
                "problem_spec.json msa_num_msa must be a positive integer.",
                "Invalid problem_spec.json msa_num_msa.",
            )
        if isinstance(eff_model, Mapping) and "num_msa" in eff_model:
            eff_num_msa = eff_model.get("num_msa")
            if not _is_nonbool_int(eff_num_msa) or eff_num_msa != ps_num_msa:
                raise _err(
                    "model.num_msa",
                    "problem_spec.json msa_num_msa disagrees with resolved_config.json effective.model.num_msa.",
                    "problem_spec.json msa_num_msa mismatch against resolved_config.json.",
                )
    elif eff_msa_sampling == "fixed":
        raise _err(
            "model.num_msa",
            "problem_spec.json is missing required msa_num_msa budget for fixed MSA strategy.",
            "problem_spec.json missing msa_num_msa for fixed MSA strategy.",
        )

    if "problem_digest" in problem_spec_doc and problem_spec_doc.get("problem_digest") is not None:
        pdig = problem_spec_doc.get("problem_digest")
        if not _is_valid_sha256_hex_str(pdig) or pdig != manifest.get("input_digest"):
            raise _err(
                "input_digest",
                "problem_spec.json problem_digest disagrees with run manifest input_digest.",
                "Source problem_spec.json problem_digest mismatch.",
            )

    # 3. config/schedule_spec.json (bound strictly to effective["schedule"])
    planned_total_steps = resolve_planned_total_steps(
        schedule_spec_doc,
        effective_schedule_cfg=effective["schedule"],
        field="config/schedule_spec.json",
        phase=phase,
    )

    # 4. config/eval_protocol.json
    eval_protocol = reconstruct_eval_protocol_strict(
        eval_protocol_doc,
        field="config/eval_protocol.json",
        phase=phase,
    )
    if eval_protocol.eval_protocol_digest != manifest.get("eval_protocol_digest"):
        raise _err(
            "eval_protocol_digest",
            "Source eval_protocol.json digest disagrees with run manifest eval_protocol_digest.",
            "Source eval_protocol.json digest disagrees with run manifest eval_protocol_digest.",
        )

    return eval_protocol, planned_total_steps


# ---------------------------------------------------------------------------
# Manifest and snapshot artifact indexing and semantic validation
# ---------------------------------------------------------------------------

def iter_manifest_indexed_artifacts(
    manifest: Mapping[str, Any],
    *,
    phase: str = "integrity",
) -> tuple[tuple[str, str, str], ...]:
    """Enumerate all confirmed indexed artifact references ``(relpath, sha256, label)`` in a manifest.

    Single authoritative pure-contract rule shared by ``storage._verify_manifest_artifacts`` (``status``)
    and ``reports.verify_exportable_run`` (``export`` / ``check(export)``) without violating the DAG.
    Covers: ``static_files``, ``commits`` (+ commit ``distogram_refs``), ``opt_steps``, ``distograms``,
    ``snapshots``, and ``final_result`` / ``best_result`` ``distogram_refs``.

    Pure stdlib (no filesystem I/O): validates container types, safe relative paths, 64-char lowercase
    hex SHA-256 strings, canonical ``artifacts/problem_blobs/<sha>.bin`` naming, and cross-section SHA
    consistency for duplicate ``relpath`` references. Raises ``HallucinationLabError(ErrorCode.INTEGRITY)``
    on any missing, malformed, or conflicting index entry.
    """
    artifacts = manifest.get("artifacts") if isinstance(manifest, Mapping) else None
    if not isinstance(artifacts, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="artifacts",
                impact="Manifest is missing required artifacts index.",
                message="Manifest missing artifacts index.",
            )
        )

    static_files = artifacts.get("static_files")
    commits_idx = artifacts.get("commits")
    opt_steps_idx = artifacts.get("opt_steps")
    distograms_idx = artifacts.get("distograms")
    snapshots_idx = artifacts.get("snapshots")
    if (
        not isinstance(static_files, Mapping)
        or not isinstance(commits_idx, (list, tuple))
        or not isinstance(opt_steps_idx, (list, tuple))
        or not isinstance(distograms_idx, Mapping)
        or not isinstance(snapshots_idx, (list, tuple))
    ):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field="artifacts",
                impact="Manifest artifacts index has missing or malformed container types.",
                message="Manifest artifacts index has missing or malformed container types.",
            )
        )

    out: list[tuple[str, str, str]] = []
    seen_sha_by_rel: dict[str, str] = {}

    def _record(rel: Any, sha: Any, label: str) -> None:
        v_rel, v_sha = _validate_manifest_relpath_and_sha(rel, sha, label=label, phase=phase)
        prev = seen_sha_by_rel.get(v_rel)
        if prev is not None and prev != v_sha:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Manifest records conflicting SHA-256 digests for the same artifact path.",
                    message=f"Conflicting SHA-256 digests recorded in manifest for {label}.",
                )
            )
        seen_sha_by_rel[v_rel] = v_sha
        out.append((v_rel, v_sha, label))

    def _require_pair(entry: Any, rel_key: str, sha_key: str, label: str) -> tuple[str, str]:
        if not isinstance(entry, Mapping):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=label,
                    impact="Malformed artifact index entry in manifest.",
                    message=f"Malformed artifact index entry for {label}.",
                )
            )
        return _validate_manifest_relpath_and_sha(
            entry.get(rel_key),
            entry.get(sha_key),
            label=label,
            phase=phase,
        )

    for rel, sha in sorted(static_files.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "artifacts.static_files"
        _record(rel, sha, lbl)

    for i, c_entry in enumerate(commits_idx):
        c_label = f"artifacts.commits[{i}]"
        c_rel, c_sha = _require_pair(c_entry, "relpath", "sha256", c_label)
        _record(c_rel, c_sha, c_rel)
        drefs = c_entry.get("distogram_refs", {})
        if drefs is not None:
            if not isinstance(drefs, Mapping):
                raise HallucinationLabError(
                    Diagnostic(
                        code=ErrorCode.INTEGRITY,
                        phase=phase,
                        field=f"{c_rel}.distogram_refs",
                        impact="Commit artifact entry has malformed distogram_refs.",
                        message=f"Malformed distogram_refs for {c_rel}.",
                    )
                )
            for sid, d_info in sorted(drefs.items(), key=lambda kv: str(kv[0])):
                if isinstance(d_info, Mapping) and ("relpath" in d_info or "sha256" in d_info):
                    d_rel, d_sha = _require_pair(
                        d_info, "relpath", "sha256", f"{c_rel}.distogram_refs.{sid}"
                    )
                    _record(d_rel, d_sha, d_rel)

    for i, o_entry in enumerate(opt_steps_idx):
        o_rel, o_sha = _require_pair(o_entry, "relpath", "sha256", f"artifacts.opt_steps[{i}]")
        _record(o_rel, o_sha, o_rel)

    for rel, sha in sorted(distograms_idx.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "artifacts.distograms"
        _record(rel, sha, lbl)

    for i, snap in enumerate(snapshots_idx):
        s_rel, s_sha = _require_pair(snap, "manifest_relpath", "manifest_sha256", f"artifacts.snapshots[{i}]")
        _record(s_rel, s_sha, s_rel)

    for role_key in ("final_result", "best_result"):
        res_obj = manifest.get(role_key)
        if isinstance(res_obj, Mapping):
            ce = res_obj.get("candidate_eval")
            if isinstance(ce, Mapping) and isinstance(ce.get("distogram_refs"), Mapping):
                for sid, d_info in sorted(ce["distogram_refs"].items(), key=lambda kv: str(kv[0])):
                    if isinstance(d_info, Mapping) and ("relpath" in d_info or "sha256" in d_info):
                        d_rel, d_sha = _require_pair(
                            d_info, "relpath", "sha256", f"{role_key}.distogram_refs.{sid}"
                        )
                        _record(d_rel, d_sha, d_rel)

    return tuple(out)


def iter_snapshot_indexed_artifacts(
    snap_doc: Mapping[str, Any],
    *,
    snap_entry: Mapping[str, Any],
    expected_run_id: str,
    phase: str = "integrity",
) -> tuple[tuple[str, str, str], ...]:
    """Validate confirmed snapshot metadata/completeness and enumerate ``(relpath, sha256, label)``.

    Single authoritative pure-contract, zero-I/O rule shared by ``storage.verify_confirmed_snapshot_files``
    (``status`` / ``control`` / ``resume``) and ``reports.verify_exportable_run`` (standalone ``export`` /
    ``check(export)``) without violating the one-way DAG.

    Validates:
    - ``snap_entry`` identity, canonical ``state_ref == 'snapshots/<snapshot_id>'`` and
      ``manifest_relpath == '<state_ref>/snapshot.json'`` binding, non-bool integer ``commit_seq`` /
      ``step_index``, and digest fields.
    - ``snap_doc`` ``version == SCHEMA_VERSION``, exact metadata agreement with ``expected_run_id``
      and ``snap_entry``, and recomputed ``integrity_digest``.
    - Complete required ``file_hashes`` coverage: 7 snapshot internal files, 4 ``config/*.json``
      static files, contiguous ``commits/commit_{0..commit_seq:06d}.json``, and optional
      ``optimizer_arrays_relpath`` / ``schedule_arrays_relpath`` (rejecting non-empty ``*_arrays_meta``
      when the corresponding relpath is ``None``).
    - Every ``(relpath, sha256)`` in ``file_hashes``: safe POSIX relative path, 64-hex lowercase
      SHA-256, and canonical ``artifacts/problem_blobs/<sha256>.bin`` naming.

    Raises ``HallucinationLabError(ErrorCode.INTEGRITY, phase=phase, field=...)`` on any violation.
    """
    _err = partial(_integrity_error, phase)

    if not isinstance(expected_run_id, str) or not expected_run_id.strip():
        raise _err(
            "manifest.run_id",
            "Committed manifest is missing a valid run_id.",
            "Committed manifest is missing a valid run_id.",
        )
    if not isinstance(snap_entry, Mapping):
        raise _err(
            "snapshot",
            "Confirmed snapshot manifest entry must be a mapping.",
            "Confirmed snapshot manifest entry must be a mapping.",
        )

    snap_id = snap_entry.get("snapshot_id")
    if (
        not isinstance(snap_id, str)
        or not snap_id.strip()
        or "/" in snap_id
        or "\\" in snap_id
        or "\x00" in snap_id
        or snap_id in (".", "..")
    ):
        raise _err(
            "snapshot.snapshot_id",
            "Confirmed snapshot entry has an invalid snapshot_id.",
            "Confirmed snapshot entry has invalid snapshot_id.",
        )

    entry_run_id = snap_entry.get("run_id")
    if entry_run_id is not None and entry_run_id != expected_run_id:
        raise _err(
            "snapshot.run_id",
            "Confirmed snapshot entry run_id disagrees with committed manifest.",
            "Confirmed snapshot entry run_id disagrees with manifest.",
        )

    entry_commit_seq = snap_entry.get("commit_seq")
    entry_step_index = snap_entry.get("step_index")
    if isinstance(entry_commit_seq, bool) or not isinstance(entry_commit_seq, int) or entry_commit_seq < 0:
        raise _err(
            "snapshot.commit_seq",
            "Confirmed snapshot entry has an invalid commit_seq.",
            "Confirmed snapshot entry has invalid commit_seq.",
        )
    if (
        isinstance(entry_step_index, bool)
        or not isinstance(entry_step_index, int)
        or entry_step_index < 0
        or entry_step_index != entry_commit_seq
    ):
        raise _err(
            "snapshot.step_index",
            "Confirmed snapshot entry step_index is invalid or disagrees with commit_seq.",
            f"Confirmed snapshot entry step_index ({entry_step_index!r}) must equal commit_seq ({entry_commit_seq}).",
        )

    entry_eval_proto = snap_entry.get("eval_protocol_digest")
    entry_alpha = snap_entry.get("alphabet_digest")
    entry_prec = snap_entry.get("precision_policy_digest")
    entry_integrity = snap_entry.get("integrity_digest")
    if (
        not isinstance(entry_eval_proto, str)
        or not entry_eval_proto
        or not isinstance(entry_alpha, str)
        or not entry_alpha
        or not isinstance(entry_prec, str)
        or not entry_prec
        or not _is_valid_sha256_hex_str(entry_integrity)
    ):
        raise _err(
            "snapshot",
            "Confirmed snapshot entry is missing required digest metadata.",
            "Confirmed snapshot entry is missing required digest metadata.",
        )

    expected_state_ref = _validate_safe_manifest_relpath(
        snap_entry.get("state_ref"),
        label="snapshot.state_ref",
        phase=phase,
    )
    if expected_state_ref != f"snapshots/{snap_id}":
        raise _err(
            "snapshot.state_ref",
            "Confirmed snapshot state_ref does not match canonical snapshots/<snapshot_id> layout.",
            "Confirmed snapshot state_ref must equal 'snapshots/<snapshot_id>'.",
        )
    expected_snap_rel, _expected_snap_sha = _validate_manifest_relpath_and_sha(
        snap_entry.get("manifest_relpath"),
        snap_entry.get("manifest_sha256"),
        label="snapshot.manifest_relpath",
        phase=phase,
    )
    if expected_snap_rel != f"{expected_state_ref}/snapshot.json":
        raise _err(
            "snapshot.manifest_relpath",
            "Confirmed snapshot manifest_relpath does not match '<state_ref>/snapshot.json'.",
            "Confirmed snapshot manifest_relpath must equal '<state_ref>/snapshot.json'.",
        )

    snap_ver = snap_doc.get("version") if isinstance(snap_doc, Mapping) else None
    if (
        not isinstance(snap_doc, Mapping)
        or not _is_strict_int(snap_ver)
        or snap_ver != SCHEMA_VERSION
    ):
        raise _err(
            "snapshot.version",
            "Unsupported or malformed snapshot.json schema version.",
            "Unsupported or malformed snapshot.json version.",
        )

    snap_commit_seq = snap_doc.get("commit_seq")
    snap_step_index = snap_doc.get("step_index")
    if (
        snap_doc.get("run_id") != expected_run_id
        or snap_doc.get("snapshot_id") != snap_id
        or snap_doc.get("state_ref") != expected_state_ref
        or not _is_strict_int(snap_commit_seq)
        or snap_commit_seq != entry_commit_seq
        or not _is_strict_int(snap_step_index)
        or snap_step_index != entry_step_index
        or snap_doc.get("eval_protocol_digest") != entry_eval_proto
        or snap_doc.get("alphabet_digest") != entry_alpha
        or snap_doc.get("precision_policy_digest") != entry_prec
    ):
        raise _err(
            "snapshot",
            "Snapshot manifest metadata disagrees with committed run manifest.",
            "Snapshot metadata disagrees with committed manifest.",
        )

    claimed_digest = snap_doc.get("integrity_digest")
    body_without_digest = {k: v for k, v in snap_doc.items() if k != "integrity_digest"}
    recomputed_digest = sha256_canonical_json(body_without_digest)
    if (
        not _is_valid_sha256_hex_str(claimed_digest)
        or claimed_digest != recomputed_digest
        or claimed_digest != entry_integrity
    ):
        raise _err(
            "snapshot.integrity_digest",
            "Snapshot integrity_digest does not match canonical snapshot body or committed manifest.",
            "Snapshot integrity_digest mismatch (snapshot manifest tampered).",
        )

    file_hashes = snap_doc.get("file_hashes")
    if not isinstance(file_hashes, Mapping) or not file_hashes:
        raise _err(
            "snapshot.file_hashes",
            "Snapshot manifest is missing required file_hashes index.",
            "Snapshot missing file_hashes.",
        )

    required_rels = [
        f"{expected_state_ref}/design_vars.npz",
        f"{expected_state_ref}/design_vars_meta.json",
        f"{expected_state_ref}/optimizer_state.json",
        f"{expected_state_ref}/schedule_state.json",
        f"{expected_state_ref}/rng_state.json",
        f"{expected_state_ref}/hard_decision.json",
        f"{expected_state_ref}/parent_history.json",
        "config/resolved_config.json",
        "config/problem_spec.json",
        "config/schedule_spec.json",
        "config/eval_protocol.json",
    ]
    for c_seq in range(entry_commit_seq + 1):
        required_rels.append(f"commits/commit_{c_seq:06d}.json")
    for s_idx in range(entry_step_index):
        required_rels.append(f"opt_steps/step_{s_idx:06d}.json")

    opt_arr_rel = snap_doc.get("optimizer_arrays_relpath")
    if opt_arr_rel is not None:
        required_rels.append(
            _validate_safe_manifest_relpath(
                opt_arr_rel,
                label="snapshot.optimizer_arrays_relpath",
                phase=phase,
            )
        )
    elif snap_doc.get("optimizer_arrays_meta"):
        raise _err(
            "snapshot.optimizer_arrays_relpath",
            "Snapshot declares optimizer_arrays_meta without optimizer_arrays_relpath.",
            "Snapshot declares optimizer_arrays_meta without optimizer_arrays_relpath.",
        )

    sched_arr_rel = snap_doc.get("schedule_arrays_relpath")
    if sched_arr_rel is not None:
        required_rels.append(
            _validate_safe_manifest_relpath(
                sched_arr_rel,
                label="snapshot.schedule_arrays_relpath",
                phase=phase,
            )
        )
    elif snap_doc.get("schedule_arrays_meta"):
        raise _err(
            "snapshot.schedule_arrays_relpath",
            "Snapshot declares schedule_arrays_meta without schedule_arrays_relpath.",
            "Snapshot declares schedule_arrays_relpath missing despite non-empty schedule_arrays_meta.",
        )

    for req_rel in required_rels:
        if req_rel not in file_hashes:
            raise _err(
                req_rel,
                "Snapshot file_hashes omits a required snapshot or committed history artifact.",
                f"Snapshot file_hashes is missing required artifact '{req_rel}'.",
            )

    out: list[tuple[str, str, str]] = []
    for rel, exp_sha in sorted(file_hashes.items(), key=lambda kv: (str(kv[0]), type(kv[0]).__name__)):
        lbl = rel if isinstance(rel, str) and rel else "snapshot.file_hashes"
        v_rel, v_sha = _validate_manifest_relpath_and_sha(rel, exp_sha, label=lbl, phase=phase)
        out.append((v_rel, v_sha, v_rel))

    return tuple(out)


def validate_confirmed_snapshot_index(
    snapshots_idx: Any,
    *,
    num_commits: int,
    latest_commit_seq: int | None,
    phase: str = "integrity",
) -> dict[str, int]:
    """Validate manifest ``artifacts.snapshots`` index entries and map ``snapshot_id -> commit_seq``."""
    _err = partial(_integrity_error, phase)

    if not isinstance(snapshots_idx, (list, tuple)):
        raise _err(
            "artifacts.snapshots",
            "Committed manifest artifacts.snapshots must be a list.",
            "Manifest artifacts.snapshots must be a list.",
        )
    if num_commits == 0:
        if len(snapshots_idx) != 0:
            raise _err(
                "artifacts.snapshots",
                "Zero-commit manifest cannot contain confirmed snapshot entries.",
                "Manifest artifacts.snapshots must be empty when num_commits is 0.",
            )
        return {}

    confirmed: dict[str, int] = {}
    for si, s_entry in enumerate(snapshots_idx):
        s_field = f"artifacts.snapshots[{si}]"
        if not isinstance(s_entry, Mapping):
            raise _err(s_field, "Malformed snapshot index entry.", f"{s_field} must be a mapping.")
        sid = s_entry.get("snapshot_id")
        if not _is_nonempty_plain_str(sid):
            raise _err(
                f"{s_field}.snapshot_id",
                "Confirmed snapshot entry has missing or invalid snapshot_id.",
                f"{s_field} has invalid snapshot_id.",
            )
        if sid in confirmed:
            raise _err(
                "artifacts.snapshots",
                "Committed manifest contains duplicate confirmed snapshot_id.",
                f"{s_field} duplicates an earlier confirmed snapshot_id.",
            )
        scseq = s_entry.get("commit_seq")
        if (
            not _is_strict_int(scseq)
            or scseq < 0
            or (latest_commit_seq is not None and scseq > latest_commit_seq)
        ):
            raise _err(
                f"{s_field}.commit_seq",
                "Confirmed snapshot entry commit_seq is invalid or outside confirmed commit range.",
                f"{s_field}.commit_seq is invalid for confirmed commit history.",
            )
        if "step_index" in s_entry:
            sstep = s_entry.get("step_index")
            if not _is_strict_int(sstep) or sstep != scseq:
                raise _err(
                    f"{s_field}.step_index",
                    "Confirmed snapshot entry step_index disagrees with commit_seq.",
                    f"{s_field}.step_index must equal commit_seq ({scseq}).",
                )
        confirmed[sid] = scseq
    return confirmed


def validate_done_checkpoint_snapshot_binding(
    entry: Mapping[str, Any],
    *,
    confirmed_snap_commit_seq: Mapping[str, int],
    field: str = "control_requests",
    phase: str = "integrity",
) -> None:
    """Verify that a committed DONE checkpoint request binds to an existing snapshot and matching commit_seq.

    Preserves optional ``commit_seq`` (absent or ``None``) while enforcing exact equality with the
    bound snapshot's ``commit_seq`` whenever ``commit_seq`` is recorded (not forcing equality with
    ``latest_commit_seq`` so historical snapshots remain valid under subsequent commits).
    """
    c_kind = entry.get("kind")
    c_status = entry.get("status")
    if c_kind != "checkpoint" or c_status not in (RequestStatus.DONE.value, RequestStatus.DONE):
        return
    c_sid = entry.get("snapshot_id")
    if not _is_nonempty_plain_str(c_sid) or c_sid not in confirmed_snap_commit_seq:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase=phase,
                field=f"{field}.snapshot_id",
                impact="Committed DONE checkpoint request is not bound to a confirmed snapshot.",
                message=f"{field} DONE checkpoint lacks matching confirmed snapshot in manifest.",
            )
        )
    c_cseq = entry.get("commit_seq")
    if c_cseq is not None:
        snap_cseq = confirmed_snap_commit_seq[c_sid]
        if not _is_strict_int(c_cseq):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=f"{field}.commit_seq",
                    impact="Committed DONE checkpoint request has non-integer commit_seq.",
                    message=f"{field} DONE checkpoint commit_seq must be an integer.",
                )
            )
        if c_cseq != snap_cseq:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.INTEGRITY,
                    phase=phase,
                    field=f"{field}.commit_seq",
                    impact="Committed DONE checkpoint request commit_seq disagrees with its bound snapshot commit_seq.",
                    message=(
                        f"{field} DONE checkpoint commit_seq ({c_cseq}) disagrees with "
                        f"bound snapshot commit_seq ({snap_cseq})."
                    ),
                )
            )


def validate_committed_manifest_semantics(
    manifest: Mapping[str, Any],
    *,
    planned_total_steps: int | None = None,
    require_static_config_index: bool = False,
    phase: str = "integrity",
) -> RunStatus:
    """Check the in-memory manifest before writing, reading or exporting a run.

    Commit 0 is the initial evaluation. A complete run with N updates therefore
    needs N + 1 contiguous commits and two available results. Interrupted runs
    may have no commits at all. Check the timeline before trusting references
    into it, including checkpoint requests, final and best.
    """
    run_status = _validate_manifest_header(manifest, phase)
    requires_complete_results = run_status == RunStatus.COMPLETED or (
        run_status == RunStatus.STOPPED and manifest["exportable"]
    )
    _validate_manifest_history(
        manifest, run_status, phase,
        planned_total_steps=planned_total_steps,
        require_static_config_index=require_static_config_index,
        requires_complete_results=requires_complete_results,
    )
    _validate_parent_ref(manifest, planned_total_steps, phase)
    if "final_result" not in manifest or "best_result" not in manifest:
        raise _integrity_error(
            phase,
            "results",
            "Committed manifest must explicitly declare final_result and best_result fields.",
            "Committed manifest is missing final_result or best_result.",
        )
    _validate_manifest_controls(manifest, run_status, phase)
    _validate_manifest_results(manifest, run_status, phase, requires_complete_results=requires_complete_results)
    return run_status


def _validate_manifest_header(manifest: Mapping[str, Any], phase: str) -> RunStatus:
    """Check the run identity, lifecycle flags and the link to the input digest."""
    _err = partial(_integrity_error, phase)
    if not isinstance(manifest, Mapping):
        raise _err("manifest", "Committed manifest must be a JSON object.", "Committed manifest must be a mapping.")

    ver = manifest.get("version")
    if not _is_nonbool_int(ver) or ver != SCHEMA_VERSION:
        raise _err("version", "Unsupported or malformed committed manifest version.", "Committed manifest has invalid version.")

    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise _err("run_id", "Committed manifest is missing a valid run_id.", "Committed manifest has invalid run_id.")

    rev = manifest.get("revision")
    if not _is_nonbool_int(rev) or rev < 1:
        raise _err("revision", "Committed manifest has an invalid revision number.", "Committed manifest has invalid revision.")

    raw_status = manifest.get("run_status")
    if not isinstance(raw_status, str):
        raise _err("run_status", "Committed manifest is missing a valid run_status.", "Committed manifest has invalid run_status.")
    try:
        run_status = RunStatus(raw_status)
    except ValueError as exc:
        raise _err("run_status", "Committed manifest contains an unrecognized run_status.", "Unrecognized run_status in committed manifest.") from exc

    expected_terminal = run_status in TERMINAL_RUN_STATUSES
    is_terminal = manifest.get("is_terminal")
    if not isinstance(is_terminal, bool) or is_terminal is not expected_terminal:
        raise _err(
            "is_terminal",
            "Committed manifest is_terminal flag is missing or disagrees with run_status.",
            f"Committed manifest is_terminal must be {expected_terminal!r} for run_status={run_status.value}.",
        )

    stopped_early = manifest.get("stopped_early")
    if not isinstance(stopped_early, bool):
        raise _err(
            "stopped_early",
            "Committed manifest is missing a boolean stopped_early flag.",
            "Committed manifest stopped_early must be a boolean.",
        )
    if run_status == RunStatus.STOPPED and stopped_early is not True:
        raise _err(
            "stopped_early",
            "STOPPED manifest must explicitly declare stopped_early=true.",
            "STOPPED run manifest must record stopped_early=true.",
        )
    if run_status != RunStatus.STOPPED and stopped_early is not False:
        raise _err(
            "stopped_early",
            f"{run_status.value} manifest cannot declare stopped_early=true.",
            f"{run_status.value} run manifest must record stopped_early=false.",
        )

    exportable = manifest.get("exportable")
    if not isinstance(exportable, bool):
        raise _err(
            "exportable",
            "Committed manifest is missing a boolean exportable flag.",
            "Committed manifest exportable must be a boolean.",
        )
    if run_status == RunStatus.COMPLETED and exportable is not True:
        raise _err(
            "exportable",
            "COMPLETED manifest cannot claim exportable=false; complete runs must carry verifiable exportable results.",
            "COMPLETED run manifest must record exportable=true.",
        )
    if run_status in (RunStatus.RUNNING, RunStatus.INTERRUPTED, RunStatus.FAILED) and exportable is not False:
        raise _err(
            "exportable",
            f"{run_status.value} manifest cannot claim exportable=true.",
            f"{run_status.value} run manifest must record exportable=false.",
        )

    resumable_raw = manifest.get("resumable")
    if not isinstance(resumable_raw, bool):
        raise _err(
            "resumable",
            "Committed manifest is missing a boolean resumable flag.",
            "Committed manifest resumable must be a boolean.",
        )

    if "non_resumable_reasons" in manifest:
        nrr = manifest.get("non_resumable_reasons")
        if not isinstance(nrr, (list, tuple)) or any(not _is_plain_str(r) for r in nrr):
            raise _err(
                "non_resumable_reasons",
                "Committed manifest non_resumable_reasons must be a list of strings.",
                "Committed manifest non_resumable_reasons must be a list of strings.",
            )

    if "elapsed_seconds" in manifest:
        el_sec = manifest.get("elapsed_seconds")
        if not _is_strict_finite_real(el_sec) or float(el_sec) < 0.0:
            raise _err(
                "elapsed_seconds",
                "Committed manifest elapsed_seconds must be a non-negative finite number.",
                "Committed manifest elapsed_seconds must be a non-negative finite number (not bool).",
            )

    if "stop_reason" in manifest and manifest.get("stop_reason") is not None:
        if not _is_nonempty_plain_str(manifest.get("stop_reason")):
            raise _err(
                "stop_reason",
                "Committed manifest stop_reason must be a non-empty string or null.",
                "Committed manifest stop_reason must be a non-empty string or null.",
            )

    raw_input_digest = manifest.get("input_digest")
    if "input_digest" not in manifest or not _is_valid_sha256_hex_str(raw_input_digest):
        raise _err(
            "input_digest",
            "Committed manifest is missing a valid 64-hex lowercase SHA-256 input_digest.",
            "Committed manifest input_digest must be a 64-character lowercase hexadecimal SHA-256 digest.",
        )
    manifest_input_digest = str(raw_input_digest)

    if "provenance" not in manifest:
        raise _err(
            "provenance",
            "Committed manifest is missing required provenance mapping.",
            "Committed manifest is missing required provenance.",
        )
    raw_provenance = manifest.get("provenance")
    if not isinstance(raw_provenance, Mapping) or len(raw_provenance) == 0:
        raise _err(
            "provenance",
            "Committed manifest provenance must be a non-empty JSON object.",
            "Committed manifest provenance must be a non-empty mapping.",
        )
    try:
        plain_provenance = validate_canonical_json_mapping(raw_provenance, field="provenance")
    except (TypeError, ValueError) as exc:
        raise _err(
            "provenance",
            "Committed manifest provenance is not valid finite canonical JSON.",
            f"Committed manifest provenance is invalid ({type(exc).__name__}).",
        ) from exc
    prov_digests = plain_provenance.get("digests")
    if isinstance(prov_digests, Mapping) and "problem_digest" in prov_digests:
        prov_prob_digest = prov_digests.get("problem_digest")
        if not _is_valid_sha256_hex_str(prov_prob_digest) or prov_prob_digest != manifest_input_digest:
            raise _err(
                "provenance.digests.problem_digest",
                "Manifest provenance.digests.problem_digest is invalid or disagrees with input_digest.",
                "Manifest provenance.digests.problem_digest disagrees with manifest input_digest.",
            )

    return run_status


def _validate_manifest_history(
    manifest: Mapping[str, Any],
    run_status: RunStatus,
    phase: str,
    *,
    planned_total_steps: int | None,
    require_static_config_index: bool,
    requires_complete_results: bool,
) -> None:
    """Check the schedule budget and the indexes of commits and updates."""
    _err = partial(_integrity_error, phase)
    exportable = manifest["exportable"]
    rev = manifest["revision"]
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        raise _err("artifacts", "Committed manifest is missing required artifacts index.", "Manifest missing artifacts index.")
    static_files_idx = artifacts.get("static_files")
    commits_idx = artifacts.get("commits")
    opt_steps_idx = artifacts.get("opt_steps")
    snapshots_idx = artifacts.get("snapshots")
    if (
        not isinstance(static_files_idx, Mapping)
        or not isinstance(commits_idx, (list, tuple))
        or not isinstance(opt_steps_idx, (list, tuple))
        or not isinstance(artifacts.get("distograms"), Mapping)
        or not isinstance(snapshots_idx, (list, tuple))
    ):
        raise _err(
            "artifacts",
            "Committed manifest artifacts index has missing or malformed container types.",
            "Manifest artifacts index has malformed container types.",
        )
    if planned_total_steps is not None:
        if not _is_nonbool_int(planned_total_steps) or planned_total_steps < 0:
            raise _err(
                "config/schedule_spec.json",
                "Planned total_steps budget must be a non-negative non-bool integer.",
                f"Invalid planned_total_steps ({planned_total_steps!r}).",
            )

    num_commits = manifest.get("num_commits")
    if not _is_nonbool_int(num_commits) or num_commits < 0:
        raise _err("num_commits", "Committed manifest has missing or invalid num_commits.", "Manifest num_commits must be a non-negative integer.")
    if "latest_commit_seq" not in manifest:
        raise _err("latest_commit_seq", "Committed manifest is missing latest_commit_seq.", "Manifest missing latest_commit_seq.")
    latest_commit_seq = manifest.get("latest_commit_seq")

    num_opt_steps = manifest.get("num_opt_steps")
    if not _is_nonbool_int(num_opt_steps) or num_opt_steps < 0:
        raise _err("num_opt_steps", "Committed manifest has missing or invalid num_opt_steps.", "Manifest num_opt_steps must be a non-negative integer.")

    must_index_static_configs = (
        require_static_config_index
        or requires_complete_results
        or run_status in (RunStatus.RUNNING, RunStatus.STOPPED)
        or num_commits >= 1
        or len(snapshots_idx) > 0
        or rev >= 2
        or ("config/eval_protocol.json" in static_files_idx)
    )
    if must_index_static_configs:
        for req_static_rel in REQUIRED_STATIC_CONFIG_RELPATHS:
            req_sha = static_files_idx.get(req_static_rel)
            if not _is_valid_sha256_hex_str(req_sha):
                raise _err(
                    "artifacts.static_files",
                    f"Committed manifest is missing required static artifact index entry for {req_static_rel}.",
                    f"Manifest artifacts.static_files is missing valid SHA-256 for required {req_static_rel}.",
                )

    if planned_total_steps is not None:
        if run_status == RunStatus.COMPLETED:
            if num_opt_steps != planned_total_steps:
                raise _err(
                    "num_opt_steps",
                    "COMPLETED run manifest update count disagrees with planned schedule budget N.",
                    f"COMPLETED manifest records num_opt_steps={num_opt_steps}, but planned schedule budget requires N={planned_total_steps}.",
                )
            if num_commits != planned_total_steps + 1:
                raise _err(
                    "num_commits",
                    "COMPLETED run manifest commit count disagrees with planned schedule budget N + 1.",
                    f"COMPLETED manifest records num_commits={num_commits}, but planned schedule budget requires N + 1 = {planned_total_steps + 1}.",
                )
        else:
            if num_opt_steps > planned_total_steps:
                raise _err(
                    "num_opt_steps",
                    f"{run_status.value} run manifest update count exceeds planned schedule budget N.",
                    f"{run_status.value} manifest num_opt_steps ({num_opt_steps}) exceeds planned budget N ({planned_total_steps}).",
                )
            if num_commits > planned_total_steps + 1:
                raise _err(
                    "num_commits",
                    f"{run_status.value} run manifest commit count exceeds planned schedule budget N + 1.",
                    f"{run_status.value} manifest num_commits ({num_commits}) exceeds planned budget N + 1 ({planned_total_steps + 1}).",
                )

    if num_commits == 0:
        if requires_complete_results:
            raise _err(
                "num_commits",
                f"{run_status.value} manifest requires at least one confirmed commit.",
                f"Cannot declare {run_status.value} (exportable={exportable}) with zero confirmed commits.",
            )
        if latest_commit_seq is not None:
            raise _err(
                "latest_commit_seq",
                "Zero-commit manifest must record latest_commit_seq=null.",
                "Manifest latest_commit_seq must be null when num_commits is 0.",
            )
        if len(commits_idx) != 0:
            raise _err(
                "artifacts.commits",
                "Zero-commit manifest cannot contain commit index entries.",
                "Manifest artifacts.commits length disagrees with num_commits=0.",
            )
        if num_opt_steps != 0 or len(opt_steps_idx) != 0:
            raise _err(
                "num_opt_steps",
                "Zero-commit manifest cannot contain optimization step records.",
                "Manifest num_opt_steps and artifacts.opt_steps must be empty when num_commits is 0.",
            )
        return

    if not _is_nonbool_int(latest_commit_seq) or latest_commit_seq != num_commits - 1:
        raise _err(
            "latest_commit_seq",
            "Manifest latest_commit_seq disagrees with num_commits.",
            f"Manifest latest_commit_seq must equal num_commits - 1 ({num_commits - 1}).",
        )
    if len(commits_idx) != num_commits:
        raise _err(
            "artifacts.commits",
            "Manifest artifacts.commits length disagrees with num_commits.",
            f"Manifest artifacts.commits must contain exactly {num_commits} contiguous entries.",
        )
    seen_commit_rels: set[str] = set()
    for seq, c_entry in enumerate(commits_idx):
        if not isinstance(c_entry, Mapping):
            raise _err(f"artifacts.commits[{seq}]", "Malformed commit index entry.", f"artifacts.commits[{seq}] must be a mapping.")
        cseq = c_entry.get("commit_seq")
        if not _is_nonbool_int(cseq) or cseq != seq:
            raise _err(
                f"artifacts.commits[{seq}].commit_seq",
                "Commit index sequence is non-contiguous or out of order.",
                f"artifacts.commits[{seq}].commit_seq must equal {seq}.",
            )
        if "source_step" in c_entry:
            cstep = c_entry.get("source_step")
            if not _is_nonbool_int(cstep) or cstep != seq:
                raise _err(
                    f"artifacts.commits[{seq}].source_step",
                    "Commit index source_step disagrees with commit_seq.",
                    f"artifacts.commits[{seq}].source_step must equal {seq}.",
                )
        crel = c_entry.get("relpath")
        if not isinstance(crel, str) or not crel or crel in seen_commit_rels:
            raise _err(
                f"artifacts.commits[{seq}].relpath",
                "Commit index entry has missing or duplicate relpath.",
                f"artifacts.commits[{seq}] must have a unique non-empty relpath.",
            )
        seen_commit_rels.add(crel)
        if "eval_score" in c_entry and not _is_strict_finite_real(c_entry.get("eval_score")):
            raise _err(
                f"artifacts.commits[{seq}].eval_score",
                "Commit index eval_score must be a finite real number (not bool).",
                f"artifacts.commits[{seq}].eval_score must be a finite non-bool number.",
            )
        if "seq_digest" in c_entry and not _is_valid_sha256_hex_str(c_entry.get("seq_digest")):
            raise _err(
                f"artifacts.commits[{seq}].seq_digest",
                "Commit index seq_digest must be a valid 64-hex SHA-256 digest.",
                f"artifacts.commits[{seq}].seq_digest must be a 64-hex lowercase SHA-256 string.",
            )

    if len(opt_steps_idx) != num_opt_steps:
        raise _err(
            "artifacts.opt_steps",
            "Manifest artifacts.opt_steps length disagrees with num_opt_steps.",
            f"Manifest artifacts.opt_steps must contain exactly {num_opt_steps} entries.",
        )
    if requires_complete_results:
        if num_opt_steps != num_commits - 1:
            raise _err(
                "num_opt_steps",
                "Complete trajectory manifest must record exactly num_commits - 1 optimization steps.",
                f"Manifest num_opt_steps ({num_opt_steps}) must equal num_commits - 1 ({num_commits - 1}).",
            )
    elif num_opt_steps > num_commits:
        raise _err(
            "num_opt_steps",
            "Manifest num_opt_steps exceeds possible step count for confirmed commits.",
            f"Manifest num_opt_steps ({num_opt_steps}) cannot exceed num_commits ({num_commits}).",
        )

    seen_opt_rels: set[str] = set()
    for idx, o_entry in enumerate(opt_steps_idx):
        if not isinstance(o_entry, Mapping):
            raise _err(f"artifacts.opt_steps[{idx}]", "Malformed opt_steps entry.", f"artifacts.opt_steps[{idx}] must be a mapping.")
        ostep = o_entry.get("source_step")
        if not _is_nonbool_int(ostep) or ostep != idx:
            raise _err(
                f"artifacts.opt_steps[{idx}].source_step",
                "Optimization step index is non-contiguous, duplicated, or out of order.",
                f"artifacts.opt_steps[{idx}].source_step must equal {idx}.",
            )
        if "commit_seq" in o_entry:
            ocseq = o_entry.get("commit_seq")
            if not _is_nonbool_int(ocseq) or ocseq != idx + 1:
                raise _err(
                    f"artifacts.opt_steps[{idx}].commit_seq",
                    "Optimization step commit_seq binding disagrees with resulting commit.",
                    f"artifacts.opt_steps[{idx}].commit_seq must equal {idx + 1}.",
                )
        orel = o_entry.get("relpath")
        if not isinstance(orel, str) or not orel or orel in seen_opt_rels:
            raise _err(
                f"artifacts.opt_steps[{idx}].relpath",
                "Optimization step entry has missing or duplicate relpath.",
                f"artifacts.opt_steps[{idx}] must have a unique non-empty relpath.",
            )
        seen_opt_rels.add(orel)


def _validate_parent_ref(
    manifest: Mapping[str, Any], planned_total_steps: int | None, phase: str
) -> None:
    """A resumed run inherits the parent's global step number."""
    _err = partial(_integrity_error, phase)
    num_commits = manifest["num_commits"]
    latest_commit_seq = manifest["latest_commit_seq"]
    parent_ref = manifest.get("parent_ref")
    if parent_ref is None:
        return
    if not isinstance(parent_ref, Mapping):
        raise _err("parent_ref", "Manifest parent_ref must be a mapping or null.", "Manifest parent_ref must be a mapping or null.")
    p_run_id = parent_ref.get("parent_run_id")
    p_snap_id = parent_ref.get("parent_snapshot_id")
    p_cseq = parent_ref.get("parent_commit_seq")
    p_step = parent_ref.get("parent_step_index")
    if not isinstance(p_run_id, str) or not p_run_id.strip():
        raise _err("parent_ref.parent_run_id", "Manifest parent_ref is missing valid parent_run_id.", "Invalid parent_ref.parent_run_id.")
    if not isinstance(p_snap_id, str) or not p_snap_id.strip():
        raise _err("parent_ref.parent_snapshot_id", "Manifest parent_ref is missing valid parent_snapshot_id.", "Invalid parent_ref.parent_snapshot_id.")
    if not _is_nonbool_int(p_cseq) or p_cseq < 0:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq must be a non-negative integer.", "Invalid parent_ref.parent_commit_seq.")
    if not _is_nonbool_int(p_step) or p_step != p_cseq:
        raise _err("parent_ref.parent_step_index", "Manifest parent_ref.parent_step_index disagrees with parent_commit_seq.", "Invalid parent_ref.parent_step_index.")
    if num_commits >= 1 and p_cseq > latest_commit_seq:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq exceeds latest_commit_seq.", "parent_ref.parent_commit_seq exceeds latest_commit_seq.")
    if planned_total_steps is not None and p_cseq > planned_total_steps:
        raise _err("parent_ref.parent_commit_seq", "Manifest parent_ref.parent_commit_seq exceeds planned schedule budget N.", f"parent_ref.parent_commit_seq ({p_cseq}) exceeds global planned budget N ({planned_total_steps}).")


def _validate_manifest_controls(manifest: Mapping[str, Any], run_status: RunStatus, phase: str) -> None:
    """Bind completed checkpoints to confirmed snapshots and stop requests to terminal state."""
    _err = partial(_integrity_error, phase)
    run_id = manifest["run_id"]
    rev = manifest["revision"]
    num_commits = manifest["num_commits"]
    latest_commit_seq = manifest["latest_commit_seq"]
    snapshots_idx = manifest["artifacts"]["snapshots"]
    confirmed_snap_commit_seq = validate_confirmed_snapshot_index(
        snapshots_idx,
        num_commits=num_commits,
        latest_commit_seq=latest_commit_seq,
        phase=phase,
    )

    if "control_requests" not in manifest:
        return
    ctrl_raw = manifest.get("control_requests")
    if not isinstance(ctrl_raw, (list, tuple)):
        raise _err(
            "control_requests",
            "Committed manifest control_requests must be a list.",
            "Committed manifest control_requests must be a list.",
        )
    seen_ctrl_ids: set[str] = set()
    for ci, c_rec in enumerate(ctrl_raw):
        c_field = f"control_requests[{ci}]"
        if not isinstance(c_rec, Mapping):
            raise _err(c_field, "Control request entry must be a mapping.", f"{c_field} must be a mapping.")
        c_rid = c_rec.get("request_id")
        if not _is_nonempty_plain_str(c_rid) or c_rid in seen_ctrl_ids:
            raise _err(
                f"{c_field}.request_id",
                "Control request entry has missing, invalid, or duplicate request_id.",
                f"{c_field} has invalid or duplicate request_id.",
            )
        seen_ctrl_ids.add(c_rid)
        c_kind = c_rec.get("kind")
        if not _is_plain_str(c_kind) or c_kind not in ("checkpoint", "stop"):
            raise _err(f"{c_field}.kind", "Control request entry has unsupported kind.", f"{c_field} has invalid kind.")
        c_status_raw = c_rec.get("status")
        if not _is_plain_str(c_status_raw):
            raise _err(f"{c_field}.status", "Control request entry has invalid status.", f"{c_field} has invalid status.")
        try:
            c_status = RequestStatus(c_status_raw)
        except ValueError as exc:
            raise _err(f"{c_field}.status", "Control request entry has unrecognized status.", f"{c_field} has invalid status.") from exc
        if "version" in c_rec:
            c_ver = c_rec.get("version")
            if not _is_strict_int(c_ver) or c_ver != SCHEMA_VERSION:
                raise _err(f"{c_field}.version", "Control request entry has invalid schema version.", f"{c_field}.version must equal {SCHEMA_VERSION}.")
        if "run_id" in c_rec and c_rec.get("run_id") is not None:
            if not _is_plain_str(c_rec.get("run_id")) or c_rec.get("run_id") != run_id:
                raise _err(f"{c_field}.run_id", "Control request entry run_id disagrees with manifest run_id.", f"{c_field}.run_id disagrees with manifest.")
        if "manifest_revision" in c_rec and c_rec.get("manifest_revision") is not None:
            c_mrev = c_rec.get("manifest_revision")
            if not _is_strict_int(c_mrev) or c_mrev < 1 or c_mrev > rev:
                raise _err(
                    f"{c_field}.manifest_revision",
                    "Control request manifest_revision is invalid or exceeds manifest revision.",
                    f"{c_field}.manifest_revision must be an integer in [1, {rev}].",
                )
        if "commit_seq" in c_rec and c_rec.get("commit_seq") is not None:
            c_cseq = c_rec.get("commit_seq")
            if (
                not _is_strict_int(c_cseq)
                or c_cseq < 0
                or num_commits == 0
                or (latest_commit_seq is not None and c_cseq > latest_commit_seq)
            ):
                raise _err(
                    f"{c_field}.commit_seq",
                    "Control request commit_seq is invalid or outside confirmed commit range.",
                    f"{c_field}.commit_seq is invalid for confirmed commit history.",
                )
        if c_status == RequestStatus.ACCEPTED and run_status in TERMINAL_RUN_STATUSES:
            raise _err(
                f"{c_field}.status",
                f"Terminal {run_status.value} manifest cannot retain unsettled ACCEPTED control request.",
                f"{c_field} cannot remain ACCEPTED in terminal {run_status.value} manifest.",
            )
        if c_kind == "stop" and c_status == RequestStatus.DONE and run_status != RunStatus.STOPPED:
            raise _err(
                f"{c_field}.status",
                f"{run_status.value} manifest cannot record a fulfilled DONE stop request.",
                f"{c_field} stop=DONE contradicts run_status={run_status.value}.",
            )
        validate_done_checkpoint_snapshot_binding(
            c_rec,
            confirmed_snap_commit_seq=confirmed_snap_commit_seq,
            field=c_field,
            phase=phase,
        )


def _validate_manifest_results(
    manifest: Mapping[str, Any],
    run_status: RunStatus,
    phase: str,
    *,
    requires_complete_results: bool,
) -> None:
    """An available best must have an available final from the same evaluation scope."""
    _err = partial(_integrity_error, phase)
    stopped_early = manifest["stopped_early"]
    exportable = manifest["exportable"]
    latest_commit_seq = manifest["latest_commit_seq"]
    final_res = manifest.get("final_result")
    best_res = manifest.get("best_result")

    def _validate_result_entry(
        res_obj: Any,
        *,
        role: Literal["final", "best"],
        field_name: str,
        require_available: bool,
    ) -> tuple[bool, tuple[str, int | None] | None]:
        if not isinstance(res_obj, Mapping):
            raise _err(field_name, f"Manifest {field_name} must be a valid Result object.", f"Manifest {field_name} is missing or malformed.")
        if "version" in res_obj:
            rver = res_obj.get("version")
            if not _is_nonbool_int(rver) or rver != SCHEMA_VERSION:
                raise _err(f"{field_name}.version", f"Manifest {field_name} has invalid schema version.", f"Invalid {field_name}.version.")
        if res_obj.get("role") != role:
            raise _err(f"{field_name}.role", f"Manifest {field_name} role disagrees with expected {role!r}.", f"Manifest {field_name}.role must be {role!r}.")
        rid = res_obj.get("result_id")
        if not isinstance(rid, str) or not rid.strip():
            raise _err(f"{field_name}.result_id", f"Manifest {field_name} is missing a valid result_id.", f"Manifest {field_name} requires a non-empty result_id.")
        avail = res_obj.get("available")
        if not isinstance(avail, bool):
            raise _err(f"{field_name}.available", f"Manifest {field_name}.available must be a boolean.", f"Manifest {field_name}.available must be bool.")
        if require_available and avail is not True:
            raise _err(
                f"{field_name}.available",
                f"{run_status.value} manifest requires an available {role} result.",
                f"Manifest {field_name} must have available=true for {run_status.value}.",
            )
        rcseq = res_obj.get("commit_seq")
        if not _is_nonbool_int(rcseq) or rcseq < 0 or (latest_commit_seq is not None and rcseq > latest_commit_seq):
            raise _err(
                f"{field_name}.commit_seq",
                f"Manifest {field_name}.commit_seq lies outside confirmed commit range.",
                f"Invalid {field_name}.commit_seq for confirmed commit history.",
            )
        if role == "final" and latest_commit_seq is not None and rcseq != latest_commit_seq:
            raise _err(
                f"{field_name}.commit_seq",
                "Manifest final_result.commit_seq must reference the latest confirmed commit.",
                f"Manifest final_result.commit_seq ({rcseq}) must equal latest_commit_seq ({latest_commit_seq}).",
            )
        reconstructed = reconstruct_result_strict(res_obj, field=field_name, phase=phase)
        if reconstructed.candidate_eval.source_step != rcseq:
            raise _err(
                f"{field_name}.candidate_eval.source_step",
                f"Manifest {field_name}.candidate_eval.source_step disagrees with {field_name}.commit_seq.",
                f"Manifest {field_name}.candidate_eval.source_step ({reconstructed.candidate_eval.source_step}) != commit_seq ({rcseq}).",
            )
        manifest_ep_dig = manifest.get("eval_protocol_digest")
        if (
            isinstance(manifest_ep_dig, str)
            and manifest_ep_dig
            and reconstructed.candidate_eval.eval_protocol_digest != manifest_ep_dig
        ):
            raise _err(
                f"{field_name}.candidate_eval.eval_protocol_digest",
                f"Manifest {field_name} eval_protocol_digest disagrees with run manifest eval_protocol_digest.",
                f"Manifest {field_name} eval_protocol_digest disagrees with run manifest.",
            )
        known_scope = _parse_known_production_valid_scope(reconstructed.valid_scope)
        if known_scope is not None:
            skind, sk_end = known_scope
            if skind == "completed_full":
                if (
                    run_status != RunStatus.COMPLETED
                    or stopped_early is not False
                    or avail is not True
                    or exportable is not True
                    or latest_commit_seq is None
                    or sk_end != latest_commit_seq
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts terminal state or confirmed trajectory range.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/latest_commit_seq={latest_commit_seq}.",
                    )
            elif skind == "stopped_partial":
                if (
                    run_status != RunStatus.STOPPED
                    or stopped_early is not True
                    or avail is not True
                    or latest_commit_seq is None
                    or sk_end != latest_commit_seq
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts early-stop state or confirmed trajectory range.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/latest_commit_seq={latest_commit_seq}.",
                    )
            elif skind == "stopped_incomplete":
                if (
                    run_status != RunStatus.STOPPED
                    or stopped_early is not True
                    or avail is not False
                    or exportable is not False
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts incomplete early-stop availability.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/available={avail}/exportable={exportable}.",
                    )
            elif skind == "incomplete_unconfirmed":
                if (
                    run_status == RunStatus.COMPLETED
                    or avail is not False
                    or exportable is not False
                ):
                    raise _err(
                        f"{field_name}.valid_scope",
                        f"Manifest {field_name}.valid_scope contradicts confirmed/exportable result state.",
                        f"Manifest {field_name}.valid_scope={reconstructed.valid_scope!r} contradicts run_status={run_status.value}/available={avail}/exportable={exportable}.",
                    )
        return avail, known_scope

    if run_status in (RunStatus.RUNNING, RunStatus.INTERRUPTED, RunStatus.FAILED):
        if final_res is not None or best_res is not None:
            raise _err(
                "results",
                f"{run_status.value} manifest must not publish formal final_result or best_result.",
                f"{run_status.value} run manifest must keep final_result and best_result null.",
            )
        return
    if manifest["num_commits"] == 0:
        if final_res is not None or best_res is not None:
            raise _err(
                "results",
                "Zero-commit STOPPED manifest must keep final_result and best_result null.",
                "Zero-commit STOPPED manifest cannot populate final_result or best_result.",
            )
        return

    # A stopped, non-exportable run can have incomplete or absent results.
    final_avail, final_scope = False, None
    best_avail, best_scope = False, None
    if requires_complete_results or final_res is not None:
        final_avail, final_scope = _validate_result_entry(
            final_res, role="final", field_name="final_result", require_available=requires_complete_results
        )
    if requires_complete_results or best_res is not None:
        best_avail, best_scope = _validate_result_entry(
            best_res, role="best", field_name="best_result", require_available=requires_complete_results
        )
    if best_avail and not final_avail:
        raise _err(
            "best_result",
            "Manifest cannot publish an available best_result when final_result is missing or unavailable.",
            "Manifest best_result cannot be available without an available final_result.",
        )
    if final_scope is not None and best_scope is not None and final_scope != best_scope:
        raise _err(
            "results.valid_scope",
            "Manifest final_result and best_result declare contradictory production valid_scope markers.",
            "final_result.valid_scope and best_result.valid_scope disagree.",
        )
