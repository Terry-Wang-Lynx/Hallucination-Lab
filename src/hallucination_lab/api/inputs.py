"""Strict input file parsing and config-to-core builders for problems, schedules, and candidates.

Input and candidate parsing subsystem under ``api/``. Handles:
* Strict UTF-8 text, JSON (no duplicate keys, no NaN/Infinity), and pickle-free
  NPZ array file loading.
* Problem external-read prechecks, ``_build_problem_input_spec``, and
  prepared-problem initialization finiteness checks.
* Candidate file decoding, materialization (``build_candidate_from_var_seqs``,
  ``build_fixed_candidate``), and problem binding.
* Schedule and ``EvalProtocol`` construction from resolved v1 configs.

Dependencies: stdlib, ``contracts``, ``config``, and ``storage`` (NumPy and
``core.*`` are imported lazily inside functions; zero eager heavy imports).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tomllib
from typing import Any, Callable, Mapping

from hallucination_lab.config import (
    check_path_readable,
    read_bytes_strict,
    validate_init_vars_mapping,
    validate_reference_atom_mask,
    validate_reference_coordinates,
)
from hallucination_lab.config.schema import _schema_default
from hallucination_lab.config.validation import _is_int_str_digits_limit_error
from hallucination_lab.contracts import (
    ChainId,
    DesignBinding,
    Diagnostic,
    DiscreteCandidate,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    LigandSpec,
    LossProtocol,
    PrecisionPolicy,
    PreparedProblem,
    ReferenceStructure,
    ResolvedConfig,
    SCHEMA_VERSION,
    ScheduleProtocol,
    SeqRepresentationParams,
    StateId,
    ValidatedCandidateInput,
    VarId,
    find_af3_precision_policy_violation,
    validate_aa_bias_shapes,
    validate_allowed_aa_mask_shapes,
    validate_candidate_input_contract,
    verify_candidate_integrity,
)
from hallucination_lab.storage import (
    load_arrays_npz_strict,
    problem_blob_relpath,
)

def _usage_err(field: str, message: str, *, phase: str = "api.usage") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase=phase,
            field=field,
            impact="Invalid request structure or arguments.",
            message=message,
        )
    )


def _config_err(field: str, message: str, *, phase: str = "api.config") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONFIG,
            phase=phase,
            field=field,
            impact="Invalid configuration value.",
            message=message,
        )
    )


def _contract_err(field: str, message: str, *, phase: str = "api.contract") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.CONTRACT,
            phase=phase,
            field=field,
            impact="Contract or extension declaration requirement violated.",
            message=message,
        )
    )


def _integrity_err(field: str, message: str, *, phase: str = "api.integrity") -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(
            code=ErrorCode.INTEGRITY,
            phase=phase,
            field=field,
            impact="Stored manifest, snapshot, or identity failed integrity verification.",
            message=message,
        )
    )


def _thaw_api(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {str(k): _thaw_api(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_thaw_api(v) for v in value]
    return value


def _strict_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")



# ---------------------------------------------------------------------------
# Candidate materialization helpers (standalone pure-hard scoring)
# ---------------------------------------------------------------------------

def build_candidate_from_var_seqs(
    prepared: PreparedProblem,
    var_seqs: Mapping[VarId, str],
) -> DiscreteCandidate:
    """Materialize a verified ``DiscreteCandidate`` from explicit editable ``var_seqs``.

    Keep the prepared fixed residues and ligand digests. For a standalone
    score with no editable residues, pass an empty ``var_seqs`` mapping.
    """
    from hallucination_lab.core.multistate import resolve_state_binding_indices
    import numpy as np

    space = prepared.design_space
    space.verify_digest()

    if any(not isinstance(k, str) for k in var_seqs.keys()) or set(var_seqs.keys()) != set(space.vars.keys()):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.candidate",
                field="var_seqs",
                impact="Provided var_seqs keys disagree with DesignSpace.",
                message=(
                    f"Provided var_seqs keys disagree with configured DesignSpace "
                    f"(expected {len(space.vars)} variable(s), got {len(var_seqs)})."
                ),
            )
        )
    valid_aa = set(space.aa_alphabet)
    clean_var_seqs: dict[VarId, str] = {}
    for vid, length in space.vars.items():
        seq = var_seqs[vid]
        if not isinstance(seq, str):
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence must be a string matching DesignSpace length.",
                    message=f"Candidate variable sequence must be a string of length {length}.",
                )
            )
        if len(seq) != length:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence must be a string matching DesignSpace length.",
                    message=f"Candidate variable sequence has invalid length (expected {length}, got {len(seq)}).",
                )
            )
        bad = set(seq) - valid_aa
        if bad:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONTRACT,
                    phase="api.candidate",
                    field="var_seqs",
                    impact="Variable sequence contains invalid amino acids.",
                    message=(
                        f"Candidate variable sequence contains {len(bad)} invalid character(s) "
                        "outside the configured amino-acid alphabet."
                    ),
                )
            )
        clean_var_seqs[vid] = seq

    aa_alphabet = space.aa_alphabet
    state_chain_seqs: dict[StateId, dict[ChainId, str]] = {}
    ligand_digests: dict[StateId, dict[ChainId, str]] = {}

    for sid in sorted(prepared.topology_maps.keys()):
        topo = prepared.topology_maps[sid]
        static_s = prepared.state_statics[sid]
        masks_s = prepared.static_masks[sid]
        fixed_mask = np.asarray(masks_s.fixed_residue_mask, dtype=bool)
        fixed_aa = np.asarray(static_s.fixed_protein_aa, dtype=np.int64)

        chars: list[str] = [""] * topo.num_residues
        for r_idx in range(topo.num_residues):
            if fixed_mask[r_idx]:
                chars[r_idx] = aa_alphabet[int(fixed_aa[r_idx])]

        resolved = resolve_state_binding_indices(topo, masks_s, static_s, space.vars)
        for vid, var_idxs, global_idxs in resolved:
            vseq = clean_var_seqs[vid]
            for v_i, g_i in zip(var_idxs.tolist(), global_idxs.tolist()):
                chars[g_i] = vseq[v_i]

        chain_seqs: dict[ChainId, str] = {}
        lig_digs: dict[ChainId, str] = {}
        for chain in topo.chains:
            if chain.kind == "protein":
                assert chain.residue_span is not None
                s0, s1 = chain.residue_span
                chain_seqs[chain.chain_id] = "".join(chars[s0:s1])
            else:
                assert chain.ligand_spec is not None
                lig_digs[chain.chain_id] = chain.ligand_spec.verify_digest()
        state_chain_seqs[sid] = chain_seqs
        ligand_digests[sid] = lig_digs

    return DiscreteCandidate(
        var_seqs=clean_var_seqs,
        state_chain_seqs=state_chain_seqs,
        ligand_digests=ligand_digests,
        alphabet_digest=space.alphabet_digest,
    )


def build_fixed_candidate(prepared: PreparedProblem) -> DiscreteCandidate:
    """Materialize the unique ``DiscreteCandidate`` for a zero-editable-variable problem."""
    if prepared.design_space.vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONTRACT,
                phase="api.candidate",
                field="design_space.vars",
                impact="Cannot construct fixed-only candidate when editable variables exist.",
                message=(
                    f"Problem defines {len(prepared.design_space.vars)} editable design variable(s); "
                    "pass an explicit DiscreteCandidate or use build_candidate_from_var_seqs."
                ),
            )
        )
    return build_candidate_from_var_seqs(prepared, {})


def _ensure_prepared_problem(problem: Any) -> PreparedProblem:
    if isinstance(problem, PreparedProblem):
        return problem
    from hallucination_lab.core.inputs import InputPrepare, ProblemInputSpec

    if isinstance(problem, ProblemInputSpec):
        return InputPrepare().prepare(problem)
    raise HallucinationLabError(
        Diagnostic(
            code=ErrorCode.USAGE,
            phase="api.problem",
            field="problem",
            impact="Unsupported problem input type.",
            message=f"Expected PreparedProblem or ProblemInputSpec, got {type(problem).__name__}.",
        )
    )


# ---------------------------------------------------------------------------
# Config -> Core Builders (ProblemInputSpec, ScheduleProtocol, EvalProtocol, AF3Adapter)
# ---------------------------------------------------------------------------

def _read_utf8_text_input(path: str | Path, *, field: str) -> tuple[str, bytes]:
    raw_bytes = read_bytes_strict(path, field=field, phase="read.inputs")
    try:
        return raw_bytes.decode("utf-8", errors="strict"), raw_bytes
    except UnicodeDecodeError as exc:
        raise _config_err(
            field,
            f"Input text file for {field} is not valid UTF-8.",
            phase="config.decode",
        ) from exc


_SAFE_NUMPY_DTYPE_RE = re.compile(
    r"^(?:[|<>]?[bBiIuUfFcCmMOSUV][0-9]{1,3}|bool|object|str|bytes|void|"
    r"bfloat16|float(?:16|32|64|128)|u?int(?:8|16|32|64)|complex(?:64|128|256))$"
)


def _safe_npz_config_error_message(raw_msg: str, *, field: str) -> str:
    """Build a safe configuration error message from NPZ loader diagnostics without leaking paths or keys."""
    if "Non-finite" in raw_msg:
        return f"NPZ array input for {field} contains non-finite numeric values."
    marker = "Disallowed array dtype '"
    if marker in raw_msg:
        rest = raw_msg.split(marker, 1)[1]
        dtype_tok = rest.split("'", 1)[0]
        if _SAFE_NUMPY_DTYPE_RE.fullmatch(dtype_tok):
            return (
                f"NPZ array input for {field} uses unsupported dtype {dtype_tok!r}; "
                "supply a standard numeric NPZ, Hallucination-Lab encoded bfloat16 NPZ, or JSON array file."
            )
        return (
            f"NPZ array input for {field} uses an unsupported array dtype; "
            "supply a standard numeric NPZ, Hallucination-Lab encoded bfloat16 NPZ, or JSON array file."
        )
    return f"Failed to decode pickle-free numeric NPZ array file for {field}."


class _DuplicateJsonKeyError(ValueError):
    """Raised by strict JSON object_pairs_hook on duplicate keys (never carries raw key text)."""


def _strict_json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateJsonKeyError("Duplicate JSON key is not allowed.")
        out[k] = v
    return out


def _contains_python_bool(val: Any) -> bool:
    """Detect Python bool scalars inside nested lists/tuples before NumPy promotes them to float."""
    if isinstance(val, bool):
        return True
    if isinstance(val, (list, tuple)):
        return any(_contains_python_bool(x) for x in val)
    return False


def _all_python_bool(val: Any) -> bool:
    """Return True iff every leaf inside nested Python lists/tuples is a strict Python bool."""
    if isinstance(val, bool):
        return True
    if isinstance(val, (list, tuple)):
        return all(_all_python_bool(x) for x in val)
    return False


def _array_to_json_list(val: Any, *, field: str, allow_bool: bool = True) -> Any:
    """Convert a numeric/bool array to plain finite JSON-safe Python lists/primitives.

    Widens ``bfloat16`` (and other floating dtypes) explicitly through ``np.float64`` before
    ``.tolist()`` so every finite ``bfloat16`` bit pattern (all 65,280 values) embeds
    bit-for-bit losslessly into Python ``float`` without depending on ``ml_dtypes``
    scalar ``.tolist()`` behavior across versions.
    """
    import numpy as np  # noqa: PLC0415

    if not allow_bool and _contains_python_bool(val):
        raise _config_err(
            field,
            f"Boolean values are not allowed in numeric input for {field}.",
            phase="config.inputs",
        )
    try:
        arr = np.asarray(val)
    except (TypeError, ValueError) as exc:
        raise _config_err(
            field,
            f"Malformed array shape or element type in input for {field}.",
            phase="config.inputs",
        ) from exc

    dname = str(arr.dtype)
    if dname == "bfloat16":
        np_bf = np.ascontiguousarray(arr) if arr.ndim > 0 else arr
        raw_u16 = np_bf.view(np.uint16)
        if not bool(np.all((raw_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80))):
            raise _config_err(
                field,
                f"Array input for {field} contains non-finite bfloat16 values.",
                phase="config.inputs",
            )
        return np_bf.astype(np.float64).tolist()
    if np.issubdtype(arr.dtype, np.floating):
        if not bool(np.all(np.isfinite(arr))):
            raise _config_err(
                field,
                f"Array input for {field} contains non-finite floating-point values.",
                phase="config.inputs",
            )
        return arr.astype(np.float64).tolist()
    if np.issubdtype(arr.dtype, np.bool_):
        if not allow_bool:
            raise _config_err(
                field,
                f"Boolean array dtype is not allowed in numeric input for {field}.",
                phase="config.inputs",
            )
        return arr.tolist()
    if np.issubdtype(arr.dtype, np.integer):
        return arr.tolist()
    msg = (
        f"Unsupported array dtype {dname!r} in input for {field}."
        if _SAFE_NUMPY_DTYPE_RE.fullmatch(dname)
        else f"Unsupported array dtype in input for {field}."
    )
    raise _config_err(field, msg, phase="config.inputs")


def _load_structured_array_file(path: Path, *, field: str) -> tuple[dict[str, Any], bytes, bool]:
    """Read an explicit .npz (allow_pickle=False) or strict UTF-8 .json array map (no duplicate keys)."""
    raw_bytes = read_bytes_strict(path, field=field, phase="read.inputs")
    suffix = path.suffix.lower()
    if suffix == ".npz":
        try:
            arrays = load_arrays_npz_strict(path, field=field, phase="config.inputs")
        except HallucinationLabError as exc:
            if exc.diagnostic.code == ErrorCode.INTEGRITY:
                err = _config_err(
                    field,
                    _safe_npz_config_error_message(exc.diagnostic.message, field=field),
                    phase="config.inputs",
                )
                err._hl_sanitized = True  # type: ignore[attr-defined]
                raise err from exc
            raise
        return arrays, raw_bytes, True
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
        parsed = json.loads(
            text,
            parse_constant=_strict_json_constant,
            object_pairs_hook=_strict_json_object_pairs,
        )
    except _DuplicateJsonKeyError as exc:
        raise _config_err(
            field,
            f"Duplicate JSON key in array file for {field}.",
            phase="config.inputs",
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise _config_err(
            field,
            f"Failed to parse JSON array file for {field}: {type(exc).__name__}.",
            phase="config.inputs",
        ) from exc
    if not isinstance(parsed, dict):
        raise _config_err(field, f"Expected top-level mapping in {field}.", phase="config.inputs")
    return parsed, raw_bytes, False


def _collect_problem_external_read_paths(
    effective_cfg: Mapping[str, Any],
) -> list[tuple[str, Any]]:
    """Collect all declared problem-level external file paths in lexicographic field order (pure stdlib)."""
    prob_cfg = effective_cfg.get("problem")
    if not isinstance(prob_cfg, Mapping):
        return []
    checks: list[tuple[str, Any]] = []
    if prob_cfg.get("init_vars_path") is not None:
        checks.append(("problem.init_vars_path", prob_cfg["init_vars_path"]))
    states = prob_cfg.get("states")
    if not isinstance(states, (list, tuple)):
        states = ()
    for si, st in enumerate(states):
        if not isinstance(st, Mapping):
            continue
        if st.get("user_ccd_path") is not None:
            checks.append((f"problem.states[{si}].user_ccd_path", st["user_ccd_path"]))
        chains = st.get("chains")
        if not isinstance(chains, (list, tuple)):
            chains = ()
        for ci, ch in enumerate(chains):
            if not isinstance(ch, Mapping):
                continue
            ch_kind = ch.get("kind")
            if ch_kind == "protein":
                for pk in ("paired_msa_path", "unpaired_msa_path"):
                    if ch.get(pk) is not None:
                        checks.append((f"problem.states[{si}].chains[{ci}].{pk}", ch[pk]))
                templates = ch.get("templates")
                if isinstance(templates, (list, tuple)):
                    for ti, tpl in enumerate(templates):
                        if isinstance(tpl, Mapping) and tpl.get("mmcif_path") is not None:
                            checks.append(
                                (f"problem.states[{si}].chains[{ci}].templates[{ti}].mmcif_path", tpl["mmcif_path"])
                            )
            elif ch_kind == "ligand":
                if ch.get("user_ccd_path") is not None:
                    checks.append((f"problem.states[{si}].chains[{ci}].user_ccd_path", ch["user_ccd_path"]))
        refs = st.get("reference_structures")
        if isinstance(refs, Mapping):
            for _rname, rspec in sorted(refs.items()):
                if isinstance(rspec, Mapping) and rspec.get("coordinates_path") is not None:
                    checks.append(
                        (f"problem.states[{si}].reference_structures.<name>.coordinates_path", rspec["coordinates_path"])
                    )
    return sorted(checks, key=lambda item: item[0])


def _path_is_blocked_by_structure_error(field_path: str, blockers: tuple[str, ...]) -> bool:
    """Return True iff ``field_path`` equals a blocker or lies inside a blocked container subtree."""
    for b in blockers:
        if field_path == b:
            return True
        if field_path.startswith(b) and field_path[len(b)] in (".", "["):
            return True
    return False


def _precheck_problem_external_reads(
    effective_cfg: Mapping[str, Any],
    *,
    blocked_paths: tuple[str, ...] = (),
) -> None:
    """Precheck determinable problem-level external file paths in lexicographic field-path order."""
    for field_path, raw_p in _collect_problem_external_read_paths(effective_cfg):
        if blocked_paths and _path_is_blocked_by_structure_error(field_path, blocked_paths):
            continue
        check_path_readable(raw_p, field=field_path, phase="read.inputs")


def _make_pre_merged_read_hook(*, check_weights_path: bool) -> Callable[..., None]:
    """Build a pure-stdlib READ hook run after path parsing/merge and before unrelated CONFIG checks."""

    def _hook(
        effective_cfg: Mapping[str, Any],
        *,
        blocked_paths: tuple[str, ...] = (),
    ) -> None:
        active_blockers = (
            blocked_paths
            if check_weights_path
            else tuple(b for b in blocked_paths if b != "model.weights_path")
        )
        if check_weights_path:
            model_cfg = effective_cfg.get("model")
            wpath = model_cfg.get("weights_path") if isinstance(model_cfg, Mapping) else None
            if wpath is not None and not _path_is_blocked_by_structure_error("model.weights_path", active_blockers):
                check_path_readable(
                    wpath,
                    field="model.weights_path",
                    allow_dir_or_file=True,
                    phase="read.weights",
                )
        _precheck_problem_external_reads(effective_cfg, blocked_paths=active_blockers)

    return _hook


def _make_extra_merged_check_hook(
    *,
    require_default_af3: bool,
    candidate_raw: Any = None,
    validate_candidate: bool = False,
    parsed_candidate_out: list[ValidatedCandidateInput | None] | None = None,
) -> Callable[[Mapping[str, Any], PrecisionPolicy | None, Any], None]:
    """Build a pure-stdlib hook collecting adapter-scoped & candidate CONFIG checks into merged_errs in lexical order."""

    def _hook(
        effective_cfg: Mapping[str, Any],
        precision_policy: PrecisionPolicy | None,
        merged_errs: Any,
    ) -> None:
        if validate_candidate:
            try:
                parsed = validate_candidate_input_contract(candidate_raw)
                if parsed_candidate_out is not None:
                    parsed_candidate_out[0] = parsed
            except HallucinationLabError as exc:
                if exc.diagnostic.code == ErrorCode.CONFIG and exc.diagnostic.phase == "config.version":
                    raise
                merged_errs.add_error(exc)
        if require_default_af3:
            model_cfg = effective_cfg.get("model")
            wpath = model_cfg.get("weights_path") if isinstance(model_cfg, Mapping) else None
            if wpath is None:
                merged_errs.add(
                    "model.weights_path",
                    "Official AF3 weights_path is required when no adapter instance is provided.",
                )
            if precision_policy is not None:
                violation = find_af3_precision_policy_violation(precision_policy)
                if violation is not None:
                    merged_errs.add(violation[0], violation[1])

    return _hook


def _inline_text_file_field(
    target: dict[str, Any],
    *,
    path_key: str,
    text_key: str,
    field: str,
    input_blobs: dict[str, bytes],
) -> None:
    """If ``target[path_key]`` is set, read UTF-8 text into ``text_key``, record blob SHA, and clear ``path_key``."""
    raw_path = target.get(path_key)
    if raw_path is None:
        return
    txt, raw_b = _read_utf8_text_input(raw_path, field=field)
    input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
    target[text_key] = txt
    target[path_key] = None


def _build_problem_input_spec(
    effective_cfg: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy,
    allow_zero_design_vars: bool = False,
    from_snapshot_problem_doc: Mapping[str, Any] | None = None,
    parent_run_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, bytes]]:
    """Build ``core.inputs.ProblemInputSpec`` and a self-contained ``problem_spec_doc``."""
    import numpy as np  # noqa: PLC0415
    from hallucination_lab.core.inputs import (  # noqa: PLC0415
        LigandChainInput,
        ProblemInputSpec,
        ProteinChainInput,
        StateInputSpec,
        TemplateInputSpec,
    )

    input_blobs: dict[str, bytes] = {}

    if from_snapshot_problem_doc is not None:
        prob_doc = _thaw_api(from_snapshot_problem_doc)
    else:
        prob_cfg = _thaw_api(effective_cfg["problem"])
        run_cfg = effective_cfg["run"]

        # Precheck all declared problem-level external file paths in lexicographic field-path order (READ)
        _precheck_problem_external_reads(effective_cfg)

        # Resolve any external files NOW (strict READ classification before CONTRACT/DESTINATION)
        resolved_init_vars: dict[str, Any] | None = None
        init_vars_blob_rel: str | None = None
        if prob_cfg.get("init_vars_path") is not None:
            iv_path = Path(prob_cfg["init_vars_path"])
            iv_map, raw_b, iv_is_npz = _load_structured_array_file(iv_path, field="problem.init_vars_path")
            b_sha = hashlib.sha256(raw_b).hexdigest()
            input_blobs[b_sha] = raw_b
            init_vars_blob_rel = problem_blob_relpath(b_sha)
            if iv_is_npz:
                iv_plain = {
                    k: _array_to_json_list(v, field="problem.init_vars_path", allow_bool=False)
                    for k, v in sorted(iv_map.items(), key=lambda kv: str(kv[0]))
                }
            else:
                iv_plain = iv_map
            active_iv_dtype = (
                precision_policy.param_dtype
                if prob_cfg.get("init_mode") == "explicit" and bool(prob_cfg.get("design_vars"))
                else None
            )
            resolved_init_vars = validate_init_vars_mapping(
                iv_plain,
                field="problem.init_vars_path",
                phase="config.inputs",
                param_dtype=active_iv_dtype,
            )
        elif prob_cfg.get("init_vars") is not None:
            resolved_init_vars = _thaw_api(prob_cfg["init_vars"])

        resolved_states: list[dict[str, Any]] = []
        for si, st in enumerate(prob_cfg["states"]):
            st_copy = dict(st)
            _inline_text_file_field(
                st_copy,
                path_key="user_ccd_path",
                text_key="user_ccd_mmcif",
                field=f"problem.states[{si}].user_ccd_path",
                input_blobs=input_blobs,
            )

            new_chains: list[dict[str, Any]] = []
            for ci, ch in enumerate(st["chains"]):
                ch_copy = dict(ch)
                if ch["kind"] == "protein":
                    for msa_k in ("unpaired_msa", "paired_msa"):
                        pk = f"{msa_k}_path"
                        _inline_text_file_field(
                            ch_copy,
                            path_key=pk,
                            text_key=msa_k,
                            field=f"problem.states[{si}].chains[{ci}].{pk}",
                            input_blobs=input_blobs,
                        )
                    new_tpls: list[dict[str, Any]] = []
                    for ti, tpl in enumerate(ch.get("templates", [])):
                        tpl_copy = dict(tpl)
                        _inline_text_file_field(
                            tpl_copy,
                            path_key="mmcif_path",
                            text_key="mmcif",
                            field=f"problem.states[{si}].chains[{ci}].templates[{ti}].mmcif_path",
                            input_blobs=input_blobs,
                        )
                        new_tpls.append(tpl_copy)
                    ch_copy["templates"] = new_tpls
                else:
                    _inline_text_file_field(
                        ch_copy,
                        path_key="user_ccd_path",
                        text_key="user_ccd_mmcif",
                        field=f"problem.states[{si}].chains[{ci}].user_ccd_path",
                        input_blobs=input_blobs,
                    )
                new_chains.append(ch_copy)
            st_copy["chains"] = new_chains

            new_refs: dict[str, dict[str, Any]] = {}
            for rname, rspec in sorted(st.get("reference_structures", {}).items()):
                r_copy = dict(rspec)
                if rspec.get("coordinates_path") is not None:
                    coords_field = f"problem.states[{si}].reference_structures.<name>.coordinates_path"
                    mask_field = f"problem.states[{si}].reference_structures.<name>.atom_mask"
                    r_map, raw_b, r_is_npz = _load_structured_array_file(
                        Path(rspec["coordinates_path"]),
                        field=coords_field,
                    )
                    input_blobs[hashlib.sha256(raw_b).hexdigest()] = raw_b
                    if "coordinates" not in r_map:
                        raise _config_err(
                            coords_field,
                            "Reference structure file must contain 'coordinates'.",
                        )
                    raw_coords = (
                        _array_to_json_list(r_map["coordinates"], field=coords_field, allow_bool=False)
                        if r_is_npz
                        else r_map["coordinates"]
                    )
                    norm_coords, coords_shape = validate_reference_coordinates(
                        raw_coords,
                        field=coords_field,
                        phase="config.inputs",
                    )
                    r_copy["coordinates"] = norm_coords
                    if r_copy.get("atom_mask") is None:
                        if "atom_mask" not in r_map:
                            raise _config_err(
                                mask_field,
                                "Reference structure file requires 'atom_mask'.",
                            )
                        raw_mask = (
                            _array_to_json_list(r_map["atom_mask"], field=mask_field, allow_bool=True)
                            if r_is_npz
                            else r_map["atom_mask"]
                        )
                    else:
                        raw_mask = r_copy["atom_mask"]
                    norm_mask, _ = validate_reference_atom_mask(
                        raw_mask,
                        expected_shape=coords_shape[:-1],
                        field=mask_field,
                        phase="config.inputs",
                    )
                    r_copy["atom_mask"] = norm_mask
                    r_copy["coordinates_path"] = None
                new_refs[str(rname)] = r_copy
            st_copy["reference_structures"] = new_refs
            resolved_states.append(st_copy)

        model_cfg = effective_cfg.get("model", {})
        prob_doc = {
            "version": SCHEMA_VERSION,
            "aa_alphabet": list(prob_cfg["aa_alphabet"]),
            "root_seed": int(run_cfg["root_seed"]),
            "msa_sampling": str(model_cfg.get("msa_sampling", _schema_default("model.msa_sampling"))),
            "msa_num_msa": int(model_cfg.get("num_msa", _schema_default("model.num_msa"))),
            "init_mode": str(prob_cfg["init_mode"]),
            "init_std": float(prob_cfg["init_std"]),
            "init_sequence_logit": float(prob_cfg["init_sequence_logit"]),
            "init_sequences": prob_cfg.get("init_sequences"),
            "init_vars": resolved_init_vars,
            "init_vars_blob_rel": init_vars_blob_rel,
            "design_vars": {str(k): int(v) for k, v in sorted(prob_cfg.get("design_vars", {}).items())},
            "states": resolved_states,
            "allow_zero_design_vars": bool(allow_zero_design_vars),
        }

    # Materialize core dataclasses from self-contained prob_doc
    state_specs: list[StateInputSpec] = []
    for si, st in enumerate(prob_doc["states"]):
        chain_objs: list[ProteinChainInput | LigandChainInput] = []
        for ch in st["chains"]:
            if ch["kind"] == "protein":
                fixed_map = (
                    None
                    if ch.get("fixed_residues") is None
                    else {int(k): str(v) for k, v in ch["fixed_residues"].items()}
                )
                tpl_objs: list[TemplateInputSpec] = []
                for tpl in ch.get("templates", []):
                    if "query_to_template_map" in tpl and tpl["query_to_template_map"] is not None:
                        q2t = {int(k): int(v) for k, v in tpl["query_to_template_map"].items()}
                    else:
                        q2t = {int(q): int(t) for q, t in zip(tpl["query_indices"], tpl["template_indices"])}
                    tpl_objs.append(TemplateInputSpec(mmcif=str(tpl["mmcif"]), query_to_template_map=q2t))
                chain_objs.append(
                    ProteinChainInput(
                        chain_id=str(ch["chain_id"]),
                        business_entity_id=ch.get("business_entity_id"),
                        copy_index=int(ch.get("copy_index", 1)),
                        sequence=ch.get("sequence"),
                        length=None if ch.get("length") is None else int(ch["length"]),
                        fixed_residues=fixed_map,
                        unpaired_msa=str(ch.get("unpaired_msa", "")),
                        paired_msa=str(ch.get("paired_msa", "")),
                        homolog_site_mask=ch.get("homolog_site_mask"),
                        templates=tuple(tpl_objs),
                        ptms=(),
                    )
                )
            else:
                lig_spec = LigandSpec(
                    kind=ch["ligand_kind"],
                    ccd_ids=tuple(ch.get("ccd_ids", ())),
                    smiles=ch.get("smiles"),
                    user_ccd_mmcif=ch.get("user_ccd_mmcif"),
                    description=ch.get("description"),
                )
                chain_objs.append(
                    LigandChainInput(
                        chain_id=str(ch["chain_id"]),
                        ligand_spec=lig_spec,
                        business_entity_id=ch.get("business_entity_id"),
                        copy_index=int(ch.get("copy_index", 1)),
                    )
                )

        binding_objs = tuple(
            DesignBinding(
                var_id=str(b["var_id"]),
                var_indices=tuple(int(i) for i in b["var_indices"]),
                chain_id=str(b["chain_id"]),
                residue_indices=tuple(int(i) for i in b["residue_indices"]),
            )
            for b in st.get("design_bindings", [])
        )
        bonded_objs = tuple(
            (
                (str(pair[0][0]), int(pair[0][1]), str(pair[0][2])),
                (str(pair[1][0]), int(pair[1][1]), str(pair[1][2])),
            )
            for pair in st.get("bonded_atom_pairs", [])
        )
        ref_objs: dict[str, ReferenceStructure] = {}
        for rname, rspec in sorted(st.get("reference_structures", {}).items()):
            try:
                norm_coords, coords_shape = validate_reference_coordinates(
                    rspec["coordinates"],
                    field=f"problem.states[{si}].reference_structures.<name>.coordinates",
                    phase="config.inputs",
                )
                norm_mask, _ = validate_reference_atom_mask(
                    rspec["atom_mask"],
                    expected_shape=coords_shape[:-1],
                    field=f"problem.states[{si}].reference_structures.<name>.atom_mask",
                    phase="config.inputs",
                )
            except (KeyError, HallucinationLabError) as exc:
                if from_snapshot_problem_doc is not None:
                    raise _integrity_err(
                        "config/problem_spec.json",
                        "Parent problem_spec.json contains invalid reference structure coordinates or atom_mask.",
                        phase="resume.integrity",
                    ) from exc
                if isinstance(exc, HallucinationLabError):
                    raise
                raise _config_err(
                    f"problem.states[{si}].reference_structures.<name>.coordinates",
                    "Reference structure is missing required coordinates or atom_mask.",
                    phase="config.inputs",
                ) from exc
            coords_arr = np.asarray(norm_coords, dtype=np.float32)
            mask_arr = np.asarray(norm_mask, dtype=np.bool_)
            ref_objs[str(rname)] = ReferenceStructure(
                name=str(rname),
                coordinates=coords_arr,
                atom_mask=mask_arr,
                token_indices=(
                    None if rspec.get("token_indices") is None else tuple(int(x) for x in rspec["token_indices"])
                ),
                metadata=dict(rspec.get("metadata", {})),
            )

        state_specs.append(
            StateInputSpec(
                state_id=str(st["state_id"]),
                chains=tuple(chain_objs),
                design_bindings=binding_objs,
                bonded_atom_pairs=bonded_objs,
                user_ccd_mmcif=st.get("user_ccd_mmcif"),
                reference_structures=ref_objs,
                need_msa_pairing=st.get("need_msa_pairing"),
                resolve_msa_overlaps=bool(st.get("resolve_msa_overlaps", True)),
                max_templates=int(st.get("max_templates", 4)),
                msa_crop_size=int(st.get("msa_crop_size", 16384)),
                max_paired_sequence_per_species=int(st.get("max_paired_sequence_per_species", 600)),
                token_buckets=(
                    None if st.get("token_buckets") is None else tuple(int(b) for b in st["token_buckets"])
                ),
                feature_seed=st.get("feature_seed"),
                conformer_max_iterations=st.get("conformer_max_iterations"),
                ref_max_modified_date=st.get("ref_max_modified_date"),
                drop_ligand_leaving_atoms=bool(st.get("drop_ligand_leaving_atoms", True)),
                fix_standalone_glycans=bool(st.get("fix_standalone_glycans", False)),
            )
        )

    if prob_doc.get("init_vars") is None:
        init_vars_np = None
    else:
        try:
            active_doc_iv_dtype = (
                precision_policy.param_dtype
                if prob_doc.get("init_mode") == "explicit" and bool(prob_doc.get("design_vars"))
                else None
            )
            validated_init = validate_init_vars_mapping(
                prob_doc["init_vars"],
                field="problem.init_vars",
                phase="config.inputs",
                param_dtype=active_doc_iv_dtype,
            )
        except HallucinationLabError as exc:
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json contains invalid init_vars.",
                    phase="resume.integrity",
                ) from exc
            raise
        init_vars_np = {str(k): np.asarray(v, dtype=np.float64) for k, v in validated_init.items()}
    raw_init_seqs = prob_doc.get("init_sequences")
    if raw_init_seqs is not None:
        if not isinstance(raw_init_seqs, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in raw_init_seqs.items()
        ):
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json contains malformed init_sequences.",
                    phase="resume.integrity",
                )
            raise _config_err(
                "problem.init_sequences",
                "problem.init_sequences must map string var_id to string sequence.",
                phase="config.inputs",
            )
        declared_dv = set(prob_doc["design_vars"].keys())
        if any(k not in declared_dv for k in raw_init_seqs.keys()):
            if from_snapshot_problem_doc is not None:
                raise _integrity_err(
                    "config/problem_spec.json",
                    "Parent problem_spec.json init_sequences references undeclared design variable.",
                    phase="resume.integrity",
                )
            raise _config_err(
                "problem.init_sequences",
                "problem.init_sequences contains undeclared design variable key.",
                phase="config.merged",
            )
    model_eff_for_spec = effective_cfg.get("model", {}) if isinstance(effective_cfg, Mapping) else {}
    eff_msa_sampling = str(prob_doc.get("msa_sampling", model_eff_for_spec.get("msa_sampling", _schema_default("model.msa_sampling"))))
    eff_msa_num_msa = int(prob_doc.get("msa_num_msa", model_eff_for_spec.get("num_msa", _schema_default("model.num_msa"))))
    spec = ProblemInputSpec(
        states=tuple(state_specs),
        design_vars=dict(prob_doc["design_vars"]),
        aa_alphabet=tuple(prob_doc["aa_alphabet"]),
        root_seed=int(prob_doc["root_seed"]),
        init_mode=prob_doc["init_mode"],
        init_vars=init_vars_np,
        init_sequences=prob_doc.get("init_sequences"),
        init_std=float(prob_doc["init_std"]),
        init_sequence_logit=float(prob_doc["init_sequence_logit"]),
        precision_policy=precision_policy,
        allow_zero_design_vars=bool(allow_zero_design_vars),
        msa_sampling=eff_msa_sampling,  # type: ignore[arg-type]
        msa_num_msa=eff_msa_num_msa,
    )
    return spec, prob_doc, input_blobs


def _validate_prepared_init_vars_finite(
    prepared: PreparedProblem,
    *,
    phase: str = "config.inputs",
    code: ErrorCode = ErrorCode.CONFIG,
) -> None:
    """Verify actual prepared.init_vars contain strictly finite values under active param_dtype."""
    if not prepared.init_vars:
        return
    import numpy as np  # noqa: PLC0415

    for _vid, arr in sorted(prepared.init_vars.items(), key=lambda kv: str(kv[0])):
        np_arr = np.asarray(arr)
        if str(np_arr.dtype) == "bfloat16":
            raw_u16 = np.ascontiguousarray(np_arr).view(np.uint16)
            all_finite = bool(np.all((raw_u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)))
        else:
            all_finite = bool(np.all(np.isfinite(np_arr)))
        if not all_finite:
            raise HallucinationLabError(
                Diagnostic(
                    code=code,
                    phase=phase,
                    field="problem.init_vars",
                    impact="Initialized design variables contain non-finite values under active precision policy.",
                    message="Prepared initial design variables contain non-finite values.",
                )
            )


def _to_param_curve_or_val(val: Any) -> Any:
    if isinstance(val, Mapping):
        from hallucination_lab.core.schedule import ParamCurve  # noqa: PLC0415

        return ParamCurve(
            start=float(val["start"]),
            end=float(val["end"]),
            curve=val["curve"],
            endpoint_convention=val["endpoint_convention"],
        )
    return val


def _resolve_bias_numpy_dtype(
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    """Choose host NumPy float dtype for aa_bias respecting explicit precision policy (never truncate float64)."""
    import numpy as np  # noqa: PLC0415

    eff_name = precision_policy.param_dtype if precision_policy is not None else param_dtype_name
    if eff_name is None or eff_name == "float64":
        return np.float64
    # core/schedule.py:_canonicalize_for_digest requires .tolist() to emit standard Python floats
    # (ml_dtypes.bfloat16 is not a Python float). float32 is exact for float32 and lossless for bfloat16,
    # and core/pytree.py:normalize_aa_bias casts explicitly to PrecisionPolicy.param_dtype.
    if eff_name in ("float32", "bfloat16"):
        return np.float32
    return np.float64


def _coerce_aa_bias(
    val: Any,
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    """Coerce global (20,) or per-VarId Mapping[VarId, (L_v, 20)] aa_bias respecting precision policy."""
    if val is None:
        return None
    import numpy as np  # noqa: PLC0415

    target_dtype = _resolve_bias_numpy_dtype(
        precision_policy=precision_policy,
        param_dtype_name=param_dtype_name,
    )

    def _to_arr(item: Any, field_name: str) -> Any:
        if _contains_python_bool(item):
            raise _config_err(
                field_name,
                f"{field_name} must be a finite numeric array (booleans are not allowed).",
                phase="config.schedule",
            )
        try:
            raw_arr = np.asarray(item)
        except (TypeError, ValueError) as exc:
            raise _config_err(
                field_name,
                f"Invalid numeric array for {field_name} ({type(exc).__name__}).",
                phase="config.schedule",
            ) from exc
        raw_dname = str(raw_arr.dtype)
        if (
            raw_arr.dtype == object
            or np.issubdtype(raw_arr.dtype, np.bool_)
            or not (
                raw_dname == "bfloat16"
                or np.issubdtype(raw_arr.dtype, np.floating)
                or np.issubdtype(raw_arr.dtype, np.integer)
            )
        ):
            raise _config_err(
                field_name,
                f"{field_name} must be a finite numeric array (got non-numeric dtype).",
                phase="config.schedule",
            )
        arr = raw_arr.astype(target_dtype, copy=False)
        if not bool(np.all(np.isfinite(arr))):
            raise _config_err(
                field_name,
                f"{field_name} must contain only finite numeric values.",
                phase="config.schedule",
            )
        return arr

    if isinstance(val, Mapping):
        return {
            str(k): _to_arr(v, "aa_bias")
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    return _to_arr(val, "aa_bias")


def _coerce_allowed_aa_mask(val: Any) -> Any:
    """Coerce per-VarId Mapping[VarId, BoolArray] allowed_aa_mask (rejects non-mapping values)."""
    if val is None:
        return None
    import numpy as np  # noqa: PLC0415

    if not isinstance(val, Mapping):
        raise _config_err(
            "allowed_aa_mask",
            "allowed_aa_mask must be a mapping from var_id to boolean mask arrays.",
            phase="config.schedule",
        )
    out: dict[str, Any] = {}
    for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, (list, tuple)) and not _all_python_bool(v):
            raise _config_err(
                "allowed_aa_mask",
                "allowed_aa_mask entries must contain strict booleans only.",
                phase="config.schedule",
            )
        try:
            arr = np.asarray(v)
        except (TypeError, ValueError) as exc:
            raise _config_err(
                "allowed_aa_mask",
                f"Invalid boolean mask for allowed_aa_mask ({type(exc).__name__}).",
                phase="config.schedule",
            ) from exc
        if arr.dtype != np.bool_:
            raise _config_err(
                "allowed_aa_mask",
                "allowed_aa_mask entries must have bool dtype.",
                phase="config.schedule",
            )
        out[str(k)] = arr
    return out


def _build_schedule_phase_spec(
    raw: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy | None = None,
    param_dtype_name: str | None = None,
) -> Any:
    from hallucination_lab.core.schedule import SchedulePhaseSpec  # noqa: PLC0415

    return SchedulePhaseSpec(
        phase_id=str(raw["phase_id"]),
        steps=int(raw.get("steps", 1)),
        mode=raw.get("mode", "auto"),
        alpha=_to_param_curve_or_val(raw.get("alpha", 2.0)),
        temperature=_to_param_curve_or_val(raw.get("temperature", 1.0)),
        soft_weight=_to_param_curve_or_val(raw.get("soft_weight", 1.0)),
        hard_weight=_to_param_curve_or_val(raw.get("hard_weight", 0.0)),
        atomic_feature_mode=raw.get("atomic_feature_mode", "dynamic_argmax"),
        recycle_count=_to_param_curve_or_val(raw.get("recycle_count", 0)),
        recycle_grad_mode=raw.get("recycle_grad_mode", "full"),
        bias_placement=raw.get("bias_placement", "pre_temp"),
        discrete_projection_mode=raw.get("discrete_projection_mode", "logits_argmax"),
        ste_backend=raw.get("ste_backend", "softmax"),
        logits_mask_zero=bool(raw.get("logits_mask_zero", True)),
        token_seq_source=raw.get("token_seq_source", "pseudo"),
        msa_query_source=raw.get("msa_query_source", "pseudo"),
        profile_source=raw.get("profile_source", "pseudo"),
        msa_query_grad=bool(raw.get("msa_query_grad", True)),
        profile_grad=bool(raw.get("profile_grad", True)),
        aa_bias=_coerce_aa_bias(
            raw.get("aa_bias"),
            precision_policy=precision_policy,
            param_dtype_name=param_dtype_name,
        ),
        allowed_aa_mask=_coerce_allowed_aa_mask(raw.get("allowed_aa_mask")),
        learning_rate=_to_param_curve_or_val(raw.get("learning_rate")),
        step_scale=_to_param_curve_or_val(raw.get("step_scale", 1.0)),
        temp_lr_scaling=bool(raw.get("temp_lr_scaling", False)),
        loss_params=_thaw_api(raw.get("loss_params", {})),
        opt_params=_thaw_api(raw.get("opt_params", {})),
    )


def _validate_schedule_rep_constraints(
    schedule: ScheduleProtocol,
    prepared: PreparedProblem,
) -> None:
    """Cross-check schedule aa_bias and allowed_aa_mask against DesignSpace BEFORE destination claim/weights load."""
    import numpy as np  # noqa: PLC0415

    checks: list[tuple[str, Any, Any]] = []
    base = getattr(schedule, "_base", schedule)
    phases = getattr(base, "phases", None)
    if phases is not None:
        for idx, ph in enumerate(phases):
            checks.append(
                (
                    f"schedule.phases[{idx}]",
                    getattr(ph, "aa_bias", None),
                    getattr(ph, "allowed_aa_mask", None),
                )
            )
        term_spec = getattr(base, "terminal_spec", None)
        if term_spec is not None:
            checks.append(
                (
                    "schedule.terminal_spec",
                    getattr(term_spec, "aa_bias", None),
                    getattr(term_spec, "allowed_aa_mask", None),
                )
            )
    init_state = schedule.initial_state()
    checks.append(
        (
            "schedule.initial_state",
            init_state.rep_params.aa_bias,
            init_state.rep_params.allowed_aa_mask,
        )
    )

    for prefix, aa_bias, allowed_aa_mask in checks:
        if aa_bias is not None:
            try:
                validate_aa_bias_shapes(aa_bias, prepared.design_space)
            except (ValueError, TypeError) as exc:
                raise _contract_err(
                    f"{prefix}.aa_bias",
                    "Schedule aa_bias keys or array shape disagree with configured DesignSpace.",
                    phase="api.contract.schedule",
                ) from exc
        if allowed_aa_mask is not None:
            try:
                validate_allowed_aa_mask_shapes(allowed_aa_mask, prepared.design_space)
            except (ValueError, TypeError) as exc:
                raise _contract_err(
                    f"{prefix}.allowed_aa_mask",
                    "Schedule allowed_aa_mask keys or array shape disagree with configured DesignSpace.",
                    phase="api.contract.schedule",
                ) from exc
            for _vid, mask in sorted(allowed_aa_mask.items(), key=lambda kv: str(kv[0])):
                arr = np.asarray(mask, dtype=np.bool_)
                if not bool(np.all(np.any(arr, axis=-1))):
                    raise _contract_err(
                        f"{prefix}.allowed_aa_mask",
                        "Schedule allowed_aa_mask has at least one position with zero allowed amino acids.",
                        phase="api.contract.schedule",
                    )


def _build_schedule(
    effective_cfg: Mapping[str, Any],
    *,
    precision_policy: PrecisionPolicy | None = None,
) -> tuple[ScheduleProtocol, dict[str, Any]]:
    """Build ``ScheduleProtocol`` from resolved ``[schedule]`` configuration."""
    from hallucination_lab.core.schedule import (  # noqa: PLC0415
        AdaptivePlateauSchedule,
        PhasedSchedule,
        bindcraft2_3stage_schedule,
        colabdesign_3stage_schedule,
        constant_schedule,
        switchcraft_4stage_schedule,
    )

    prec_cfg = effective_cfg.get("precision")
    param_dtype_name = (
        str(prec_cfg["param_dtype"])
        if precision_policy is None and isinstance(prec_cfg, Mapping) and "param_dtype" in prec_cfg
        else None
    )
    sched_cfg = _thaw_api(effective_cfg["schedule"])
    kind = str(sched_cfg.get("kind", "phased"))

    if kind == "phased":
        phases = tuple(
            _build_schedule_phase_spec(
                p,
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
            for p in sched_cfg.get("phases", [])
        )
        term_raw = sched_cfg.get("terminal_spec")
        term_spec = (
            None
            if term_raw is None
            else _build_schedule_phase_spec(
                term_raw,
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        )
        base_sched: ScheduleProtocol = PhasedSchedule(
            phases=phases,
            terminal_rule=sched_cfg.get("terminal_rule", _schema_default("schedule.terminal_rule")),
            terminal_spec=term_spec,
        )
    elif kind == "constant":
        rp_kwargs: dict[str, Any] = {}
        for rk in (
            "mode", "alpha", "temperature", "soft_weight", "hard_weight",
            "bias_placement", "discrete_projection_mode", "ste_backend",
            "logits_mask_zero", "token_seq_source", "msa_query_source",
            "profile_source", "msa_query_grad", "profile_grad",
        ):
            if rk in sched_cfg:
                rp_kwargs[rk] = sched_cfg[rk]
        if "aa_bias" in sched_cfg:
            rp_kwargs["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            rp_kwargs["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        rp = SeqRepresentationParams(**rp_kwargs)
        base_sched = constant_schedule(
            total_steps=int(sched_cfg["total_steps"]),
            rep_params=rp,
            atomic_feature_mode=sched_cfg.get("atomic_feature_mode", _schema_default("schedule.constant.atomic_feature_mode")),
            recycle_count=int(sched_cfg.get("recycle_count", _schema_default("schedule.constant.recycle_count"))),
            recycle_grad_mode=sched_cfg.get("recycle_grad_mode", _schema_default("schedule.constant.recycle_grad_mode")),
            learning_rate=sched_cfg.get("learning_rate"),
            loss_params=sched_cfg.get("loss_params"),
            opt_params=sched_cfg.get("opt_params"),
            phase_id=str(sched_cfg.get("phase_id", _schema_default("schedule.constant.phase_id"))),
        )
    elif kind in ("colabdesign_3stage", "bindcraft2_3stage", "switchcraft_4stage"):
        preset_factories = {
            "colabdesign_3stage": colabdesign_3stage_schedule,
            "bindcraft2_3stage": bindcraft2_3stage_schedule,
            "switchcraft_4stage": switchcraft_4stage_schedule,
        }
        kw = {
            k: v for k, v in sched_cfg.items()
            if k not in ("kind", "adaptive_plateau", "aa_bias", "allowed_aa_mask")
        }
        if "aa_bias" in sched_cfg:
            kw["aa_bias"] = _coerce_aa_bias(
                sched_cfg["aa_bias"],
                precision_policy=precision_policy,
                param_dtype_name=param_dtype_name,
            )
        if "allowed_aa_mask" in sched_cfg:
            kw["allowed_aa_mask"] = _coerce_allowed_aa_mask(sched_cfg["allowed_aa_mask"])
        base_sched = preset_factories[kind](**kw)
    else:
        raise _config_err("schedule.kind", "Unsupported schedule.kind.")

    ap = sched_cfg.get("adaptive_plateau")
    if isinstance(ap, Mapping) and ap.get("enabled", _schema_default("schedule.adaptive_plateau.enabled")):
        sched: ScheduleProtocol = AdaptivePlateauSchedule(
            base_schedule=base_sched,
            patience=int(ap.get("patience", _schema_default("schedule.adaptive_plateau.patience"))),
            decay_factor=float(ap.get("decay_factor", _schema_default("schedule.adaptive_plateau.decay_factor"))),
            min_lr_multiplier=float(ap.get("min_lr_multiplier", _schema_default("schedule.adaptive_plateau.min_lr_multiplier"))),
            min_delta=float(ap.get("min_delta", _schema_default("schedule.adaptive_plateau.min_delta"))),
        )
    else:
        sched = base_sched
    from hallucination_lab.core.schedule import get_schedule_spec_digest  # noqa: PLC0415

    sched_dig = get_schedule_spec_digest(sched, phase="schedule.spec_digest") or ""
    return sched, {
        "version": SCHEMA_VERSION,
        **sched_cfg,
        "planned_total_steps": int(sched.total_steps),
        "schedule_spec_digest": sched_dig,
    }


def _build_eval_protocol_from_cfg(
    resolved_config: ResolvedConfig,
    eval_loss_fn: LossProtocol,
) -> EvalProtocol:
    eval_cfg = resolved_config.effective["eval"]
    meta = eval_loss_fn.metadata
    return EvalProtocol(
        atomic_feature_mode=eval_cfg["atomic_feature_mode"],
        recycle_count=int(eval_cfg["recycle_count"]),
        eval_rng_policy=eval_cfg["rng_policy"],
        eval_direction=meta.direction,
        precision_policy=resolved_config.precision_policy,
        loss_id=meta.loss_id,
        loss_version=meta.loss_version,
        loss_params=_thaw_api(meta.params),
        comparability_scope=meta.comparability_scope,
    )


def _validate_default_af3_precision_policy(
    precision_policy: PrecisionPolicy,
    *,
    phase: str = "config.merged",
) -> None:
    """Validate default official AF3 adapter precision capability (stdlib-only, without loading weights or JAX)."""
    violation = find_af3_precision_policy_violation(precision_policy)
    if violation is not None:
        field, message = violation
        raise _config_err(field, message, phase=phase)



def _decode_and_parse_candidate_file(
    cand_path: Any,
    *,
    config_path: Any = None,
) -> Any:
    """Decode and check syntax for ``inputs.candidate_path`` (ordered lexically with ``inputs.config_path``)."""
    p = Path(os.fspath(cand_path))
    raw_bytes = read_bytes_strict(p, field="inputs.candidate_path", phase="read.candidate")
    try:
        cand_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise _config_err(
            "inputs.candidate_path",
            "Candidate file is not valid UTF-8.",
            phase="config.decode",
        ) from exc
    # Ensure config_path UTF-8 decode errors also precede candidate_path syntax errors
    if config_path is not None:
        cfg_bytes = read_bytes_strict(Path(os.fspath(config_path)), field="inputs.config_path", phase="read.config")
        try:
            cfg_bytes.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise _config_err(
                "inputs.config_path",
                f"Configuration file is not valid UTF-8 (byte offset {exc.start}).",
                phase="config.decode",
            ) from exc
    if p.suffix.lower() == ".toml":
        try:
            return tomllib.loads(cand_text)
        except tomllib.TOMLDecodeError as exc:
            raise _config_err(
                "inputs.candidate_path",
                f"Candidate TOML syntax error: {type(exc).__name__}.",
                phase="config.syntax",
            ) from exc
        except ValueError as exc:
            if not _is_int_str_digits_limit_error(exc):
                raise
            raise _config_err(
                "inputs.candidate_path",
                "Candidate TOML file contains an integer exceeding the supported decimal digit limit.",
                phase="config.syntax",
            ) from exc
    try:
        return json.loads(
            cand_text,
            parse_constant=_strict_json_constant,
            object_pairs_hook=_strict_json_object_pairs,
        )
    except _DuplicateJsonKeyError as exc:
        raise _config_err(
            "inputs.candidate_path",
            "Candidate JSON syntax error: duplicate key is not allowed.",
            phase="config.syntax",
        ) from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise _config_err(
            "inputs.candidate_path",
            f"Candidate JSON syntax error: {type(exc).__name__}.",
            phase="config.syntax",
        ) from exc


def _bind_candidate_to_problem(
    *,
    parsed_candidate: ValidatedCandidateInput | None,
    prepared: PreparedProblem,
    required: bool,
) -> DiscreteCandidate | None:
    """Bind a pre-parsed candidate against ``PreparedProblem`` with contract and integrity checks."""
    from hallucination_lab.core.engine import validate_discrete_candidate_against_problem  # noqa: PLC0415

    if parsed_candidate is None:
        if not prepared.design_space.vars:
            return build_fixed_candidate(prepared)
        if required:
            raise _usage_err(
                "inputs.candidate",
                "Operation 'score' requires inputs.candidate or inputs.candidate_path when design_vars is non-empty.",
            )
        return None

    if parsed_candidate.form == "typed":
        assert parsed_candidate.candidate is not None
        verify_candidate_integrity(parsed_candidate.candidate, phase="api.score.candidate")
        cand = parsed_candidate.candidate
    elif parsed_candidate.form == "full_mapping":
        assert parsed_candidate.state_chain_seqs is not None
        assert parsed_candidate.ligand_digests is not None
        assert parsed_candidate.alphabet_digest is not None
        assert parsed_candidate.seq_digest is not None
        try:
            cand = DiscreteCandidate(
                version=parsed_candidate.version,
                var_seqs=parsed_candidate.var_seqs,
                state_chain_seqs=parsed_candidate.state_chain_seqs,
                ligand_digests=parsed_candidate.ligand_digests,
                alphabet_digest=parsed_candidate.alphabet_digest,
                seq_digest=parsed_candidate.seq_digest,
            )
            cand.verify_digest()
        except ValueError as exc:
            raise _integrity_err(
                "candidate.seq_digest",
                "Candidate payload disagrees with its declared seq_digest.",
                phase="api.score.candidate",
            ) from exc
    else:
        cand = build_candidate_from_var_seqs(prepared, parsed_candidate.var_seqs)
    validate_discrete_candidate_against_problem(cand, prepared, phase="api.score.candidate")
    return cand
