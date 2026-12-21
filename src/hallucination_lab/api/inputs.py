"""Convert a resolved task into engine inputs without loading AF3 or model weights."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from hallucination_lab.config.schedule import _PRESETS, _phased, _preset
from hallucination_lab.contracts import (
    CUDA_IMPLEMENTATIONS,
    DesignBinding,
    DesignSpace,
    EvalProtocol,
    LigandSpec,
    PrecisionPolicy,
    ReferenceStructure,
    ScheduleProtocol,
    validate_aa_bias_shapes,
    validate_allowed_aa_mask_shapes,
)
from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3, compute_alphabet_digest
from hallucination_lab.engine.schedule import AdaptivePlateauSchedule
from hallucination_lab.engine.specs import (
    LigandChainInput,
    ProblemInputSpec,
    ProteinChainInput,
    StateInputSpec,
    TemplateInputSpec,
)


def _unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate key {key!r}.")
        result[key] = value
    return result


def _index_map(raw):
    """Convert TOML and JSON keys without silently merging indices like '0' and '00'."""

    def index(key):
        if type(key) is int or (isinstance(key, str) and key.isascii() and key.isdigit()):
            return int(key)
        raise ValueError(f"Expected an integer index, got {key!r}.")

    return _unique_pairs((index(key), value) for key, value in raw.items())


def _arrays(path: Path, files: list[Path]):
    files.append(path)
    if path.suffix.lower() == ".npz":
        try:
            with np.load(path, allow_pickle=False) as archive:
                return _unique_pairs((key, archive[key]) for key in archive.files)
        except (BadZipFile, EOFError, TypeError, ValueError) as error:
            raise ValueError(f"Cannot read array archive {path}: {error}") from error
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_pairs)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of array names to arrays.")
    return data


def _numeric(values, name, dtype, *, allow_bool=False):
    """Reject mixed booleans before NumPy can promote them into a numeric array."""
    if not allow_bool and isinstance(values, (list, tuple)):
        if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(values, dtype=object).flat):
            raise ValueError(f"{name} cannot contain booleans.")
    arr = np.asarray(values)
    if not arr.size or (
        arr.dtype.kind not in ("biuf" if allow_bool else "iuf") and arr.dtype.name != "bfloat16"
    ):
        raise ValueError(f"{name} must be a nonempty real array.")
    with np.errstate(over="ignore", invalid="ignore"):
        # Check a numeric mask before bool conversion, where even NaN would become True.
        result = arr if allow_bool else arr.astype(dtype, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite.")
    return result.astype(dtype, copy=False)


def _text(record, key, files, *, path_key=None, default=None):
    path_key = path_key or f"{key}_path"
    source = record.get(path_key)
    if source is None:
        return record.get(key, default)
    if record.get(key) not in (None, ""):
        raise ValueError(f"Specify either {key} or {path_key}.")
    path = Path(source)
    files.append(path)
    return path.read_bytes().decode("utf-8")


def _template(raw, files):
    mmcif = _text(raw, "mmcif", files)
    if raw.get("query_to_template_map") is None:
        return TemplateInputSpec.from_indices(mmcif, raw["query_indices"], raw["template_indices"])
    if raw.get("query_indices") is not None or raw.get("template_indices") is not None:
        raise ValueError("Template indices conflict with query_to_template_map.")
    return TemplateInputSpec(mmcif=mmcif, query_to_template_map=_index_map(raw["query_to_template_map"]))


def _chain(raw, files):
    common = dict(
        chain_id=raw["chain_id"],
        business_entity_id=raw.get("business_entity_id"),
        copy_index=raw.get("copy_index", 1),
    )
    if raw["kind"] == "protein":
        fixed = raw.get("fixed_residues")
        return ProteinChainInput(
            **common,
            sequence=raw.get("sequence"),
            length=raw.get("length"),
            fixed_residues=_index_map(fixed) if fixed is not None else None,
            unpaired_msa=_text(raw, "unpaired_msa", files, default=""),
            paired_msa=_text(raw, "paired_msa", files, default=""),
            homolog_site_mask=raw.get("homolog_site_mask"),
            templates=tuple(_template(t, files) for t in raw.get("templates", ())),
            ptms=raw.get("ptms", ()),
        )
    if raw["kind"] != "ligand":
        raise ValueError(f"Unknown chain kind {raw['kind']!r}.")
    ligand = LigandSpec(
        kind=raw["ligand_kind"],
        ccd_ids=tuple(raw.get("ccd_ids", ())),
        smiles=raw.get("smiles"),
        description=raw.get("description"),
        user_ccd_mmcif=_text(raw, "user_ccd_mmcif", files, path_key="user_ccd_path"),
    )
    return LigandChainInput(**common, ligand_spec=ligand)


def _reference(name, raw, files):
    if raw.get("coordinates_path") is not None:
        if raw.get("coordinates") is not None:
            raise ValueError("Specify either coordinates or coordinates_path.")
        arrays = _arrays(Path(raw["coordinates_path"]), files)
    else:
        arrays = raw
    mask = raw.get("atom_mask")
    if mask is None:
        mask = arrays.get("atom_mask")
    coords = _numeric(arrays.get("coordinates"), f"{name}.coordinates", np.float32)
    mask = _numeric(mask, f"{name}.atom_mask", np.bool_, allow_bool=True)
    if coords.ndim < 2 or coords.shape[-1] != 3 or mask.shape != coords.shape[:-1]:
        raise ValueError(f"Expected {name}.coordinates of shape (..., 3) and a matching atom_mask.")
    indices = raw.get("token_indices")
    return ReferenceStructure(
        name=name,
        coordinates=coords,
        atom_mask=mask,
        token_indices=None if indices is None else tuple(indices),
        metadata=dict(raw.get("metadata", {})),
    )


def _state(raw, files):
    options = dict(raw)
    options.pop("user_ccd_path", None)
    options["user_ccd_mmcif"] = _text(raw, "user_ccd_mmcif", files, path_key="user_ccd_path")
    options["chains"] = tuple(_chain(ch, files) for ch in raw["chains"])
    options["design_bindings"] = tuple(DesignBinding(**b) for b in raw.get("design_bindings", ()))
    options["bonded_atom_pairs"] = tuple(
        (tuple(first), tuple(second)) for first, second in raw.get("bonded_atom_pairs", ())
    )
    if raw.get("token_buckets") is not None:
        options["token_buckets"] = tuple(raw["token_buckets"])
    options["reference_structures"] = {
        name: _reference(name, ref, files) for name, ref in raw.get("reference_structures", {}).items()
    }
    return StateInputSpec(**options)


def problem(
    config: Mapping, policy: PrecisionPolicy, files: list[Path], *, fixed=False
) -> ProblemInputSpec:
    """Read each external source once and keep its resolved path for run identity."""
    options = dict(config["problem"])
    path = options.pop("init_vars_path", None)
    initial = options.get("init_vars")
    if path is not None:
        if initial is not None:
            raise ValueError("Specify either init_vars or init_vars_path.")
        initial = _arrays(Path(path), files)
    if initial is not None:
        options["init_vars"] = {
            key: _numeric(values, f"init_vars.{key}", np.float64) for key, values in initial.items()
        }
    if options.get("init_sequences") is not None:
        sequences = options["init_sequences"]
        if not isinstance(sequences, Mapping) or not all(
            key in options.get("design_vars", {}) and isinstance(seq, str) for key, seq in sequences.items()
        ):
            raise ValueError("init_sequences must map declared variable IDs to sequences.")
    options["states"] = tuple(_state(state, files) for state in options["states"])
    options["aa_alphabet"] = tuple(options.get("aa_alphabet", AA_ALPHABET_AF3))
    model = config.get("model", {})
    return ProblemInputSpec(
        **options,
        root_seed=config.get("run", {}).get("root_seed", 0),
        precision_policy=policy,
        msa_sampling=model.get("msa_sampling", "af3"),
        msa_num_msa=model.get("num_msa", 1024),
        allow_zero_design_vars=fixed,
    )


def _constraints(raw, space, policy):
    options = dict(raw)
    bias = options.get("aa_bias")
    if bias is not None:
        dtype = np.float64 if policy.param_dtype == "float64" else np.float32
        if isinstance(bias, Mapping):
            bias = {k: _numeric(v, "aa_bias", dtype) for k, v in bias.items()}
        else:
            bias = _numeric(bias, "aa_bias", dtype)
        validate_aa_bias_shapes(bias, space)
        options["aa_bias"] = bias

    masks = options.get("allowed_aa_mask")
    if masks is not None:
        if not isinstance(masks, Mapping):
            raise ValueError("allowed_aa_mask requires a mapping of variable IDs to arrays.")
        masks = {k: np.asarray(v) for k, v in masks.items()}
        validate_allowed_aa_mask_shapes(masks, space)
        for key, arr in masks.items():
            if arr.dtype != np.bool_ or not arr.any(axis=-1).all():
                raise ValueError(f"allowed_aa_mask.{key} requires boolean rows with at least one True.")
        options["allowed_aa_mask"] = masks
    return options


def schedule(config: Mapping, policy: PrecisionPolicy) -> ScheduleProtocol:
    """Resolve phase curves and representation arrays before loading the model."""
    problem_config = config["problem"]
    alphabet = tuple(problem_config.get("aa_alphabet", AA_ALPHABET_AF3))
    space = DesignSpace(
        vars=problem_config.get("design_vars", {}),
        aa_alphabet=alphabet,
        alphabet_digest=compute_alphabet_digest(alphabet),
    )

    options = dict(config["schedule"])
    kind = options.pop("kind", "phased")
    adaptive = options.pop("adaptive_plateau", None)
    cuda = config.get("model", {}).get("implementation") in CUDA_IMPLEMENTATIONS
    # The configuration layer builds the same schedule without importing NumPy.
    # Replace only the user-supplied lists with shape-checked, typed arrays.
    if kind == "phased":
        options["phases"] = [_constraints(item, space, policy) for item in options.get("phases", ())]
        if options.get("terminal_spec") is not None:
            options["terminal_spec"] = _constraints(options["terminal_spec"], space, policy)
        _, base = _phased(options, cuda)
    elif kind in _PRESETS:
        _, base = _preset(_constraints(options, space, policy), kind, cuda)
    else:
        raise ValueError(f"Unsupported schedule.kind {kind!r}.")
    if adaptive is not None:
        params = dict(adaptive)
        if params.pop("enabled", True):
            return AdaptivePlateauSchedule(base, **params)
    return base


def protocol(config: Mapping, policy: PrecisionPolicy, loss) -> EvalProtocol:
    evaluation = config["eval"]
    meta = loss.metadata
    return EvalProtocol(
        atomic_feature_mode=evaluation["atomic_feature_mode"],
        recycle_count=evaluation["recycle_count"],
        eval_rng_policy=evaluation["rng_policy"],
        eval_direction=meta.direction,
        precision_policy=policy,
        loss_id=meta.loss_id,
        loss_version=meta.loss_version,
        loss_params=meta.params,
        comparability_scope=meta.comparability_scope,
    )
