"""General-purpose dual-state SBP Hallucination loss (apo opening + holo pocket contact + hinge prior).

Implements ``LossProtocol`` on top of public Hallucination Lab contracts without
hardcoding scaffold or ligand geometry. Built-in presets (``rbsb_cortisol``) are
optional parameter defaults only.

Heavy numerical packages (``numpy``, ``jax``) are imported lazily inside
computation paths to keep package import lightweight and lazy-boundary clean.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from hallucination_lab.applications.sbp.defaults import (
    AF3_CANONICAL_AA,
    AF3_DISTOGRAM_EDGES_A,
    AF3_DISTOGRAM_FIRST_EDGE_A,
    AF3_DISTOGRAM_LAST_EDGE_A,
    AF3_DISTOGRAM_NUM_BINS,
    AVAILABLE_PRESETS,
    SBP_LOSS_COMPARABILITY_SCOPE,
    SBP_LOSS_ID,
    SBP_LOSS_LOCATOR,
    SBP_LOSS_VERSION,
    load_preset_data,
)
from hallucination_lab.contracts import (
    ChainSpec,
    Diagnostic,
    DiffDeclaration,
    ErrorCode,
    HallucinationLabError,
    LossInput,
    LossMetadata,
    LossOutput,
    StateLossView,
)


_TERM_DESCRIPTIONS: dict[str, str] = {
    "apo_loss": "Multi-layer apo opening squared normalized excess loss.",
    "holo_loss": "Weighted holo pocket-window contact squared deficit loss.",
    "holo_unscaled": "Unweighted mean squared holo pocket-window contact deficit.",
    "hinge_prior": "Hinge wild-type retention prior (soft/STE in optimization, discrete in evaluation).",
    "apo_max_violation": "Maximum normalized apo layer excess violation across active layers.",
    "holo_max_violation": "Maximum normalized holo window deficit (max_deficit / holo_tau).",
    "maximum_violation": "Maximum of apo_max_violation and holo_max_violation.",
}


def _err(code: ErrorCode, field: str, message: str, phase: str) -> HallucinationLabError:
    return HallucinationLabError(
        Diagnostic(code=code, phase=phase, field=field, impact=message, message=message)
    )


def _pos_float(field: str, val: Any, *, max_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
        raise _err(ErrorCode.CONFIG, field, f"{field} must be a finite number > 0, got {val!r}.", "sbp.loss.config")
    fval = float(val)
    if max_val is not None and fval > max_val:
        raise _err(ErrorCode.CONFIG, field, f"{field} must be <= {max_val}, got {fval!r}.", "sbp.loss.config")
    return fval


def _nonneg_float(field: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
        raise _err(ErrorCode.CONFIG, field, f"{field} must be a finite number >= 0, got {val!r}.", "sbp.loss.config")
    return float(val)


def _pos_int(field: str, val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise _err(ErrorCode.CONFIG, field, f"{field} must be a 1-based positive integer, got {val!r}.", "sbp.loss.config")
    return int(val)


def _unique_pos_ints(field: str, seq: Any) -> list[int]:
    if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
        raise _err(ErrorCode.CONFIG, field, f"{field} must be a list of 1-based positive integers.", "sbp.loss.config")
    out: list[int] = []
    seen: set[int] = set()
    for i, x in enumerate(seq):
        v = _pos_int(f"{field}[{i}]", x)
        if v in seen:
            raise _err(ErrorCode.CONFIG, f"{field}[{i}]", f"Duplicate residue index {v} in {field}.", "sbp.loss.config")
        seen.add(v)
        out.append(v)
    return out


def _distance_cap_to_last_bin(cap_a: float, *, exclude_first_bin: bool, field: str) -> int:
    if cap_a < AF3_DISTOGRAM_FIRST_EDGE_A or cap_a > AF3_DISTOGRAM_LAST_EDGE_A:
        raise _err(
            ErrorCode.CONFIG,
            field,
            f"distance_cap_A={cap_a} must lie in [{AF3_DISTOGRAM_FIRST_EDGE_A}, {AF3_DISTOGRAM_LAST_EDGE_A}].",
            "sbp.loss.config",
        )
    last_bin = -1
    for idx, edge in enumerate(AF3_DISTOGRAM_EDGES_A):
        if edge <= cap_a + 1e-9:
            last_bin = idx
        else:
            break
    min_bin = 1 if exclude_first_bin else 0
    if last_bin < min_bin:
        raise _err(
            ErrorCode.CONFIG,
            field,
            f"distance_cap_A={cap_a} leaves no active distogram bins (min_bin={min_bin}).",
            "sbp.loss.config",
        )
    return last_bin


def _normalize_apo_layers(layers: Any) -> list[dict[str, Any]]:
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)) or not layers:
        raise _err(ErrorCode.CONFIG, "apo_layers", "apo_layers must be a non-empty list.", "sbp.loss.config")
    out: list[dict[str, Any]] = []
    for li, raw in enumerate(layers):
        f = f"apo_layers[{li}]"
        if not isinstance(raw, Mapping):
            raise _err(ErrorCode.CONFIG, f, f"{f} must be a mapping.", "sbp.loss.config")
        raw_pairs = raw.get("pairs_1based")
        if not isinstance(raw_pairs, Sequence) or isinstance(raw_pairs, (str, bytes)) or not raw_pairs:
            raise _err(ErrorCode.CONFIG, f"{f}.pairs_1based", f"{f}.pairs_1based must be a non-empty list.", "sbp.loss.config")
        pairs: list[list[int]] = []
        seen: set[tuple[int, int]] = set()
        for pi, p in enumerate(raw_pairs):
            if not isinstance(p, Sequence) or isinstance(p, (str, bytes)) or len(p) != 2:
                raise _err(ErrorCode.CONFIG, f"{f}.pairs_1based[{pi}]", "Each pair must be [r1, r2].", "sbp.loss.config")
            r1 = _pos_int(f"{f}.pairs_1based[{pi}][0]", p[0])
            r2 = _pos_int(f"{f}.pairs_1based[{pi}][1]", p[1])
            if (r1, r2) in seen:
                raise _err(ErrorCode.CONFIG, f"{f}.pairs_1based[{pi}]", f"Duplicate pair ({r1}, {r2}).", "sbp.loss.config")
            seen.add((r1, r2))
            pairs.append([r1, r2])
        width = _pos_float(f"{f}.width_A", raw.get("width_A"), max_val=AF3_DISTOGRAM_LAST_EDGE_A)
        ceiling = _nonneg_float(f"{f}.ceiling", raw.get("ceiling"))
        if ceiling > 1.0:
            raise _err(ErrorCode.CONFIG, f"{f}.ceiling", f"{f}.ceiling must be in [0, 1].", "sbp.loss.config")
        out.append({
            "name": str(raw.get("name") or f"layer_{li}"),
            "width_A": width,
            "ceiling": ceiling,
            "coverage_scale": _pos_float(f"{f}.coverage_scale", raw.get("coverage_scale")),
            "weight": _nonneg_float(f"{f}.weight", raw.get("weight")),
            "pairs_1based": pairs,
        })
    return out


def _normalize_holo_windows(windows: Any, *, exclude_first_bin: bool) -> list[dict[str, Any]]:
    if not isinstance(windows, Sequence) or isinstance(windows, (str, bytes)) or not windows:
        raise _err(ErrorCode.CONFIG, "holo_windows", "holo_windows must be a non-empty list.", "sbp.loss.config")
    out: list[dict[str, Any]] = []
    for wi, raw in enumerate(windows):
        f = f"holo_windows[{wi}]"
        if not isinstance(raw, Mapping):
            raise _err(ErrorCode.CONFIG, f, f"{f} must be a mapping.", "sbp.loss.config")
        raw_sites = raw.get("sites")
        if not isinstance(raw_sites, Sequence) or isinstance(raw_sites, (str, bytes)) or not raw_sites:
            raise _err(ErrorCode.CONFIG, f"{f}.sites", f"{f}.sites must be a non-empty list.", "sbp.loss.config")
        sites: list[dict[str, Any]] = []
        seen_r: set[int] = set()
        for si, s in enumerate(raw_sites):
            sf = f"{f}.sites[{si}]"
            if not isinstance(s, Mapping):
                raise _err(ErrorCode.CONFIG, sf, f"{sf} must be a mapping.", "sbp.loss.config")
            r = _pos_int(f"{sf}.residue_1based", s.get("residue_1based"))
            if r in seen_r:
                raise _err(ErrorCode.CONFIG, sf, f"Duplicate residue {r} in window {wi}.", "sbp.loss.config")
            seen_r.add(r)
            cap = _pos_float(f"{sf}.distance_cap_A", s.get("distance_cap_A"))
            _distance_cap_to_last_bin(cap, exclude_first_bin=exclude_first_bin, field=f"{sf}.distance_cap_A")
            sites.append({"residue_1based": r, "distance_cap_A": cap})
        entry: dict[str, Any] = {"name": str(raw.get("name") or f"win_{wi}"), "sites": sites}
        if raw.get("lobe") is not None:
            entry["lobe"] = str(raw["lobe"])
        out.append(entry)
    return out


def normalize_sbp_loss_params(
    *,
    preset: str | None = None,
    preset_digest: str | None = None,
    apo_state_id: str = "sbp_apo",
    holo_state_id: str = "sbp_holo",
    protein_chain_id: str = "A",
    ligand_chain_id: str | None = "C",
    var_id: str = "sbp_site",
    aa_alphabet: Sequence[str] | None = None,
    apo_enabled: bool = True,
    apo_tau: float = 0.02,
    apo_layers: Sequence[Mapping[str, Any]] | None = None,
    holo_enabled: bool = True,
    holo_tau: float = 0.5,
    holo_weight: float = 2.734626765322389,
    holo_exclude_first_bin: bool = True,
    holo_windows: Sequence[Mapping[str, Any]] | None = None,
    hinge_enabled: bool = True,
    hinge_coefficient: float = 0.0075,
    hinge_residues_1based: Sequence[int] | None = None,
    hinge_wt_aas: str | None = None,
    mutable_residues_1based: Sequence[int] | None = None,
    loss_dtype: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and canonicalize SBP loss parameters into ``(metadata_params, runtime_spec)``."""
    preset_data: dict[str, Any] | None = None
    resolved_digest: str | None = None
    if preset is not None:
        if preset not in AVAILABLE_PRESETS:
            raise _err(ErrorCode.CONFIG, "preset", f"Unknown SBP preset {preset!r}.", "sbp.loss.config")
        preset_data, resolved_digest = load_preset_data(preset)
        if preset_digest is not None and str(preset_digest) != resolved_digest:
            raise _err(
                ErrorCode.CONFIG,
                "preset_digest",
                f"preset_digest {preset_digest!r} disagrees with built-in {preset!r} ({resolved_digest!r}).",
                "sbp.loss.config",
            )
    elif preset_digest is not None:
        raise _err(ErrorCode.CONFIG, "preset_digest", "preset_digest requires preset.", "sbp.loss.config")

    alphabet = list(AF3_CANONICAL_AA) if aa_alphabet is None else [str(x) for x in aa_alphabet]
    if len(alphabet) != 20 or set(alphabet) != set(AF3_CANONICAL_AA):
        raise _err(ErrorCode.CONFIG, "aa_alphabet", "aa_alphabet must be a 20-AA bijection.", "sbp.loss.config")

    if not isinstance(apo_enabled, bool) or not isinstance(holo_enabled, bool) or not isinstance(hinge_enabled, bool):
        raise _err(ErrorCode.CONFIG, "loss", "apo_enabled, holo_enabled, and hinge_enabled must be booleans.", "sbp.loss.config")
    if not (apo_enabled or holo_enabled or hinge_enabled):
        raise _err(ErrorCode.CONFIG, "loss", "At least one SBP loss component must be enabled.", "sbp.loss.config")
    if not isinstance(holo_exclude_first_bin, bool):
        raise _err(ErrorCode.CONFIG, "holo_exclude_first_bin", "holo_exclude_first_bin must be a boolean.", "sbp.loss.config")
    if loss_dtype not in (None, "float32", "float64"):
        raise _err(ErrorCode.CONFIG, "loss_dtype", f"Unsupported loss_dtype {loss_dtype!r}.", "sbp.loss.config")

    apo_tau_f = _pos_float("apo_tau", apo_tau)
    holo_tau_f = _pos_float("holo_tau", holo_tau, max_val=1.0)
    holo_weight_f = _nonneg_float("holo_weight", holo_weight)
    hinge_coef_f = _nonneg_float("hinge_coefficient", hinge_coefficient)

    # Resolve apo layers
    meta_apo_layers = _normalize_apo_layers(apo_layers) if apo_layers is not None else None
    if apo_enabled:
        if meta_apo_layers is not None:
            eff_apo_layers = meta_apo_layers
        elif preset_data is not None:
            eff_apo_layers = _normalize_apo_layers(preset_data["loss"]["apo"]["layers"])
        else:
            raise _err(ErrorCode.CONFIG, "apo_layers", "apo_layers required when apo_enabled=true and preset is null.", "sbp.loss.config")
    else:
        eff_apo_layers = []

    # Resolve holo windows
    meta_holo_windows = (
        _normalize_holo_windows(holo_windows, exclude_first_bin=holo_exclude_first_bin)
        if holo_windows is not None
        else None
    )
    if holo_enabled:
        if meta_holo_windows is not None:
            eff_holo_windows = meta_holo_windows
        elif preset_data is not None:
            eff_holo_windows = _normalize_holo_windows(
                preset_data["loss"]["holo"]["windows"], exclude_first_bin=holo_exclude_first_bin
            )
        else:
            raise _err(ErrorCode.CONFIG, "holo_windows", "holo_windows required when holo_enabled=true and preset is null.", "sbp.loss.config")
    else:
        eff_holo_windows = []

    # Resolve hinge prior
    meta_hinge_res = _unique_pos_ints("hinge_residues_1based", hinge_residues_1based) if hinge_residues_1based is not None else None
    meta_mut_res = _unique_pos_ints("mutable_residues_1based", mutable_residues_1based) if mutable_residues_1based is not None else None
    meta_hinge_wt = str(hinge_wt_aas) if hinge_wt_aas is not None else None

    eff_hinge_res: list[int] = []
    eff_mut_res: list[int] = []
    eff_hinge_wt = ""
    if hinge_enabled:
        if meta_hinge_res is not None:
            eff_hinge_res = meta_hinge_res
        elif preset_data is not None:
            eff_hinge_res = _unique_pos_ints("hinge_residues_1based", preset_data["scaffold"]["hinge_residues_1based"])

        if eff_hinge_res:
            if meta_mut_res is not None:
                eff_mut_res = meta_mut_res
            elif preset_data is not None:
                eff_mut_res = _unique_pos_ints("mutable_residues_1based", preset_data["scaffold"]["mutable_residues_1based"])
            else:
                raise _err(ErrorCode.CONFIG, "mutable_residues_1based", "mutable_residues_1based required when hinge residues are active.", "sbp.loss.config")

            missing = sorted(set(eff_hinge_res) - set(eff_mut_res))
            if missing:
                raise _err(ErrorCode.CONFIG, "hinge_residues_1based", f"Hinge residues {missing} are not in mutable_residues_1based.", "sbp.loss.config")

            if meta_hinge_wt is not None:
                if len(meta_hinge_wt) != len(eff_hinge_res) or (set(meta_hinge_wt) - set(alphabet)):
                    raise _err(ErrorCode.CONFIG, "hinge_wt_aas", f"hinge_wt_aas must be {len(eff_hinge_res)} valid amino acids.", "sbp.loss.config")
                eff_hinge_wt = meta_hinge_wt
            elif preset_data is not None:
                pseq = str(preset_data["scaffold"]["sequence"])
                try:
                    eff_hinge_wt = "".join(pseq[r - 1] for r in eff_hinge_res)
                except IndexError as exc:
                    raise _err(ErrorCode.CONFIG, "hinge_residues_1based", "Hinge residue exceeds preset sequence length.", "sbp.loss.config") from exc
            else:
                raise _err(ErrorCode.CONFIG, "hinge_wt_aas", "hinge_wt_aas required when hinge is active and preset is null.", "sbp.loss.config")

    meta_params: dict[str, Any] = {
        "aa_alphabet": alphabet,
        "apo_enabled": apo_enabled,
        "apo_layers": meta_apo_layers,
        "apo_state_id": str(apo_state_id),
        "apo_tau": apo_tau_f,
        "hinge_coefficient": hinge_coef_f,
        "hinge_enabled": hinge_enabled,
        "hinge_residues_1based": meta_hinge_res,
        "hinge_wt_aas": meta_hinge_wt,
        "holo_enabled": holo_enabled,
        "holo_exclude_first_bin": holo_exclude_first_bin,
        "holo_state_id": str(holo_state_id),
        "holo_tau": holo_tau_f,
        "holo_weight": holo_weight_f,
        "holo_windows": meta_holo_windows,
        "ligand_chain_id": None if ligand_chain_id is None else str(ligand_chain_id),
        "loss_dtype": loss_dtype,
        "mutable_residues_1based": meta_mut_res,
        "preset": preset,
        "preset_digest": resolved_digest,
        "protein_chain_id": str(protein_chain_id),
        "var_id": str(var_id),
    }
    runtime_spec = dict(meta_params)
    runtime_spec.update({
        "apo_layers": eff_apo_layers,
        "holo_windows": eff_holo_windows,
        "hinge_enabled": hinge_enabled and bool(eff_hinge_res),
        "hinge_residues_1based": eff_hinge_res,
        "hinge_wt_aas": eff_hinge_wt,
        "mutable_residues_1based": eff_mut_res,
    })
    return meta_params, runtime_spec


def _build_distance_cdf(cutoff_a: float, edges: Any) -> Any:
    """Linear-interpolated cumulative probability weights over AF3's 64 distance bins."""
    import numpy as np  # noqa: PLC0415

    cdf = np.zeros(AF3_DISTOGRAM_NUM_BINS, dtype=np.float64)
    k = int(np.searchsorted(edges, cutoff_a, side="right")) - 1
    if k < 0:
        cdf[0] = cutoff_a / float(edges[0])
    else:
        cdf[: k + 1] = 1.0
        if k + 1 < len(edges):
            cdf[k + 1] = (cutoff_a - float(edges[k])) / float(edges[k + 1] - edges[k])
    return cdf


def _find_chain(view: StateLossView, *, kind: str, chain_id: str | None, field: str) -> ChainSpec:
    cands = [c for c in view.topology_map.chains if c.kind == kind]
    if chain_id is not None:
        matched = [c for c in cands if c.chain_id == chain_id]
        if len(matched) != 1:
            raise _err(ErrorCode.CONTRACT, field, f"State {view.state_id!r} missing {kind} chain {chain_id!r}.", "sbp.loss.compute")
        return matched[0]
    if len(cands) != 1:
        raise _err(ErrorCode.CONTRACT, field, f"State {view.state_id!r} requires exactly one {kind} chain when chain_id is omitted.", "sbp.loss.compute")
    return cands[0]


class SbpDesignLoss:
    """Dual-state SBP Hallucination loss implementing ``LossProtocol``."""

    def __init__(self, **kwargs: Any) -> None:
        _meta_params, runtime_spec = normalize_sbp_loss_params(**kwargs)
        self._spec = runtime_spec
        self._metadata = LossMetadata(
            loss_id=SBP_LOSS_ID,
            loss_version=SBP_LOSS_VERSION,
            params=dict(kwargs),
            term_descriptions=_TERM_DESCRIPTIONS,
            direction="minimize",
            comparability_scope=SBP_LOSS_COMPARABILITY_SCOPE,
            diff_declaration=DiffDeclaration(diff_kind="analytic"),
        )
        self._tables_ready = False
        self._opening: dict[str, Any] | None = None
        self._pocket: dict[str, Any] | None = None
        self._hinge: dict[str, Any] | None = None
        self._kernels: dict[tuple[Any, ...], Any] = {}

    @property
    def metadata(self) -> LossMetadata:
        return self._metadata

    def _ensure_tables(self) -> None:
        if self._tables_ready:
            return
        import numpy as np  # noqa: PLC0415

        edges = np.asarray(AF3_DISTOGRAM_EDGES_A, dtype=np.float64)
        spec = self._spec

        if spec["apo_enabled"]:
            layers_t: list[dict[str, Any]] = []
            max_res_0 = -1
            for layer in spec["apo_layers"]:
                pairs = np.asarray(layer["pairs_1based"], dtype=np.int32) - 1
                max_res_0 = max(max_res_0, int(pairs.max()))
                sides: list[tuple[Any, Any, int]] = []
                for col in (0, 1):
                    uniq, inv, cnts = np.unique(pairs[:, col], return_inverse=True, return_counts=True)
                    sides.append((inv.astype(np.int32), cnts.astype(np.float64), int(len(uniq))))
                layers_t.append({
                    "i_idx": pairs[:, 0].copy(),
                    "j_idx": pairs[:, 1].copy(),
                    "cdf": _build_distance_cdf(layer["width_A"], edges),
                    "sides": sides,
                    "ceiling": float(layer["ceiling"]),
                    "scale": float(layer["coverage_scale"]),
                    "weight": float(layer["weight"]),
                })
            self._opening = {"layers": layers_t, "tau": float(spec["apo_tau"]), "max_res_0": max_res_0}

        if spec["holo_enabled"]:
            excl = bool(spec["holo_exclude_first_bin"])
            first_bin = 1 if excl else 0
            res_list: list[int] = []
            masks: list[Any] = []
            win_slices: list[tuple[int, int]] = []
            cursor = 0
            for win in spec["holo_windows"]:
                start = cursor
                for site in win["sites"]:
                    res_list.append(int(site["residue_1based"]) - 1)
                    last_bin = _distance_cap_to_last_bin(
                        float(site["distance_cap_A"]), exclude_first_bin=excl, field="holo_windows"
                    )
                    m = np.zeros(AF3_DISTOGRAM_NUM_BINS, dtype=np.float64)
                    m[first_bin : last_bin + 1] = 1.0
                    masks.append(m)
                    cursor += 1
                win_slices.append((start, cursor))
            res_arr = np.asarray(res_list, dtype=np.int32)
            self._pocket = {
                "res_idx": res_arr,
                "bin_mask": np.stack(masks, axis=0),
                "win_slices": tuple(win_slices),
                "tau": float(spec["holo_tau"]),
                "weight": float(spec["holo_weight"]),
                "max_res_0": int(res_arr.max()),
            }

        if spec["hinge_enabled"]:
            aa_to_idx = {aa: idx for idx, aa in enumerate(spec["aa_alphabet"])}
            mut_map = {r: idx for idx, r in enumerate(spec["mutable_residues_1based"])}
            hinge_res_0 = np.asarray([r - 1 for r in spec["hinge_residues_1based"]], dtype=np.int32)
            hinge_var_idx = np.asarray([mut_map[r] for r in spec["hinge_residues_1based"]], dtype=np.int32)
            hinge_wt_idx = np.asarray([aa_to_idx[aa] for aa in spec["hinge_wt_aas"]], dtype=np.int32)
            self._hinge = {
                "res_0": hinge_res_0,
                "var_idx": hinge_var_idx,
                "wt_idx": hinge_wt_idx,
                "coeff": float(spec["hinge_coefficient"]),
                "max_res_0": int(hinge_res_0.max()),
                "max_mut_idx": int(hinge_var_idx.max()),
            }

        self._tables_ready = True

    def _get_kernel(
        self,
        *,
        eval_mode: bool,
        apo_p0: int,
        holo_p0: int,
        lig_0: int,
        lig_1: int,
        ref_r0: int,
        dtype_name: str,
    ) -> Any:
        key = (eval_mode, apo_p0, holo_p0, lig_0, lig_1, ref_r0, dtype_name)
        cached = self._kernels.get(key)
        if cached is not None:
            return cached

        import jax  # noqa: PLC0415
        import jax.numpy as jnp  # noqa: PLC0415

        dtype = jnp.float64 if dtype_name == "float64" else jnp.float32
        opening = self._opening
        pocket = self._pocket
        hinge = self._hinge

        # Pre-convert static geometry tables once per compiled signature.
        opening_layers_j = None
        if opening is not None:
            opening_layers_j = tuple(
                (
                    jnp.asarray(apo_p0 + lay["i_idx"], dtype=jnp.int32),
                    jnp.asarray(apo_p0 + lay["j_idx"], dtype=jnp.int32),
                    jnp.asarray(lay["cdf"], dtype=dtype),
                    tuple(
                        (
                            jnp.asarray(seg, dtype=jnp.int32),
                            jnp.asarray(cnt, dtype=dtype),
                            n_sites,
                        )
                        for seg, cnt, n_sites in lay["sides"]
                    ),
                    jnp.asarray(lay["ceiling"], dtype=dtype),
                    jnp.asarray(lay["scale"], dtype=dtype),
                    jnp.asarray(lay["weight"], dtype=dtype),
                )
                for lay in opening["layers"]
            )
            opening_tau = jnp.asarray(opening["tau"], dtype=dtype)
        else:
            opening_tau = jnp.asarray(1.0, dtype=dtype)

        if pocket is not None:
            pocket_res = jnp.asarray(holo_p0 + pocket["res_idx"], dtype=jnp.int32)
            pocket_mask = jnp.asarray(pocket["bin_mask"], dtype=dtype)[:, None, :]
            pocket_slices = pocket["win_slices"]
            pocket_tau = jnp.asarray(pocket["tau"], dtype=dtype)
            pocket_weight = jnp.asarray(pocket["weight"], dtype=dtype)
        else:
            pocket_res = pocket_mask = pocket_slices = pocket_tau = pocket_weight = None

        if hinge is not None:
            h_res = jnp.asarray(ref_r0 + hinge["res_0"], dtype=jnp.int32)
            h_var = jnp.asarray(hinge["var_idx"], dtype=jnp.int32)
            h_wt = jnp.asarray(hinge["wt_idx"], dtype=jnp.int32)
            h_coeff = jnp.asarray(hinge["coeff"], dtype=dtype)
        else:
            h_res = h_var = h_wt = h_coeff = None

        def _core_distogram(apo_logits: Any, holo_logits: Any) -> tuple[Any, Any, Any, Any, Any]:
            zero = jnp.asarray(0.0, dtype=dtype)
            apo_loss = zero
            apo_max_viol = zero
            if opening_layers_j is not None:
                for i_tok, j_tok, cdf, sides, ceiling, scale, weight in opening_layers_j:
                    z = apo_logits[i_tok, j_tok, :].astype(dtype)
                    q = jnp.sum(jax.nn.softmax(z, axis=-1) * cdf[None, :], axis=-1)
                    scaled = q / opening_tau
                    obs = zero
                    for seg, cnt, n_sites in sides:
                        peak = jax.lax.stop_gradient(jax.ops.segment_max(scaled, seg, num_segments=n_sites))
                        sum_exp = jax.ops.segment_sum(jnp.exp(scaled - peak[seg]), seg, num_segments=n_sites)
                        lme = opening_tau * (peak + jnp.log(sum_exp) - jnp.log(cnt))
                        obs = obs + jnp.asarray(0.5, dtype=dtype) * jnp.mean(lme)
                    gap = jnp.maximum(zero, (obs - ceiling) / scale)
                    apo_loss = apo_loss + weight * (gap * gap)
                    apo_max_viol = jnp.maximum(apo_max_viol, gap)

            holo_unscaled = zero
            holo_loss = zero
            holo_max_viol = zero
            if pocket_res is not None:
                z = holo_logits[pocket_res, lig_0:lig_1, :].astype(dtype)
                q_sa = jnp.sum(jax.nn.softmax(z, axis=-1) * pocket_mask, axis=-1)
                win_maxes = jnp.stack([jnp.max(q_sa[s:e, :]) for s, e in pocket_slices])
                deficits = jnp.maximum(zero, pocket_tau - win_maxes)
                holo_unscaled = jnp.mean(deficits * deficits)
                holo_loss = pocket_weight * holo_unscaled
                holo_max_viol = jnp.max(deficits) / pocket_tau

            return apo_loss, holo_loss, holo_unscaled, apo_max_viol, holo_max_viol

        if eval_mode:
            @jax.jit
            def _eval_fn(apo_logits: Any, holo_logits: Any, tok_seq: Any) -> tuple[Any, ...]:
                apo_loss, holo_loss, holo_unscaled, apo_mv, holo_mv = _core_distogram(apo_logits, holo_logits)
                if h_res is not None:
                    p_wt = tok_seq[h_res, h_wt].astype(dtype)
                    hinge_prior = h_coeff * jnp.mean(jnp.asarray(1.0, dtype=dtype) - p_wt)
                else:
                    hinge_prior = jnp.asarray(0.0, dtype=dtype)
                total = apo_loss + holo_loss + hinge_prior
                return total, apo_loss, holo_loss, holo_unscaled, hinge_prior, apo_mv, holo_mv, jnp.maximum(apo_mv, holo_mv)

            self._kernels[key] = _eval_fn
            return _eval_fn

        @jax.jit
        def _opt_fn(apo_logits: Any, holo_logits: Any, seq_probs: Any, seq_hard: Any, hard_mix: Any) -> tuple[Any, ...]:
            apo_loss, holo_loss, holo_unscaled, apo_mv, holo_mv = _core_distogram(apo_logits, holo_logits)
            if h_var is not None:
                one = jnp.asarray(1.0, dtype=dtype)
                soft_term = jnp.mean(one - seq_probs[h_var, h_wt].astype(dtype))
                hard_term = jnp.mean(one - seq_hard[h_var, h_wt].astype(dtype))
                hinge_prior = h_coeff * ((one - hard_mix) * soft_term + hard_mix * hard_term)
            else:
                hinge_prior = jnp.asarray(0.0, dtype=dtype)
            total = apo_loss + holo_loss + hinge_prior
            return total, apo_loss, holo_loss, holo_unscaled, hinge_prior, apo_mv, holo_mv, jnp.maximum(apo_mv, holo_mv)

        self._kernels[key] = _opt_fn
        return _opt_fn

    def compute(self, loss_input: LossInput) -> LossOutput:
        import jax.numpy as jnp  # noqa: PLC0415

        self._ensure_tables()
        spec = self._spec
        states = loss_input.states

        apo_view: StateLossView | None = None
        holo_view: StateLossView | None = None
        apo_p0 = holo_p0 = lig_0 = lig_1 = ref_r0 = 0

        if self._opening is not None:
            apo_id = spec["apo_state_id"]
            if apo_id not in states:
                raise _err(ErrorCode.CONTRACT, "states", f"Missing required apo state {apo_id!r}.", "sbp.loss.compute")
            apo_view = states[apo_id]
            p_chain = _find_chain(apo_view, kind="protein", chain_id=spec["protein_chain_id"], field="apo.protein_chain_id")
            p_len = p_chain.token_span[1] - p_chain.token_span[0]
            if self._opening["max_res_0"] >= p_len:
                raise _err(
                    ErrorCode.CONTRACT,
                    "apo_layers",
                    f"Apo pair residue index {self._opening['max_res_0'] + 1} exceeds protein chain length {p_len}.",
                    "sbp.loss.compute",
                )
            apo_p0 = p_chain.token_span[0]

        if self._pocket is not None:
            holo_id = spec["holo_state_id"]
            if holo_id not in states:
                raise _err(ErrorCode.CONTRACT, "states", f"Missing required holo state {holo_id!r}.", "sbp.loss.compute")
            holo_view = states[holo_id]
            p_chain = _find_chain(holo_view, kind="protein", chain_id=spec["protein_chain_id"], field="holo.protein_chain_id")
            l_chain = _find_chain(holo_view, kind="ligand", chain_id=spec["ligand_chain_id"], field="holo.ligand_chain_id")
            p_len = p_chain.token_span[1] - p_chain.token_span[0]
            if self._pocket["max_res_0"] >= p_len:
                raise _err(
                    ErrorCode.CONTRACT,
                    "holo_windows",
                    f"Holo window residue index {self._pocket['max_res_0'] + 1} exceeds protein chain length {p_len}.",
                    "sbp.loss.compute",
                )
            holo_p0 = p_chain.token_span[0]
            lig_0, lig_1 = l_chain.token_span

        # Determine working float dtype (float64 when requested or when inputs are float64; else float32).
        sample_logits = apo_view.distogram.logits if apo_view is not None else (
            holo_view.distogram.logits if holo_view is not None else next(iter(states.values())).distogram.logits
        )
        if spec["loss_dtype"] is not None:
            dtype_name = spec["loss_dtype"]
        else:
            dtype_name = "float64" if str(getattr(sample_logits, "dtype", "")) == "float64" else "float32"
        target_dtype = jnp.float64 if dtype_name == "float64" else jnp.float32

        dummy_logits = jnp.zeros((1, 1, AF3_DISTOGRAM_NUM_BINS), dtype=target_dtype)
        apo_in = apo_view.distogram.logits if apo_view is not None else dummy_logits
        holo_in = holo_view.distogram.logits if holo_view is not None else dummy_logits

        if loss_input.seq_rep is None:
            tok_seq_in = jnp.zeros((1, 20), dtype=target_dtype)
            if self._hinge is not None:
                ref_view = holo_view if holo_view is not None else (
                    apo_view if apo_view is not None else next(iter(states.values()))
                )
                ref_chain = _find_chain(ref_view, kind="protein", chain_id=spec["protein_chain_id"], field="hinge.protein_chain_id")
                assert ref_chain.residue_span is not None
                ref_r0, ref_r1 = ref_chain.residue_span
                if self._hinge["max_res_0"] >= (ref_r1 - ref_r0):
                    raise _err(
                        ErrorCode.CONTRACT,
                        "hinge_residues_1based",
                        f"Hinge residue index {self._hinge['max_res_0'] + 1} exceeds protein chain length {ref_r1 - ref_r0}.",
                        "sbp.loss.compute",
                    )
                tok_seq_in = ref_view.seq_binding.token_seq
            kernel = self._get_kernel(
                eval_mode=True, apo_p0=apo_p0, holo_p0=holo_p0, lig_0=lig_0, lig_1=lig_1, ref_r0=ref_r0, dtype_name=dtype_name
            )
            total, apo_l, holo_l, holo_u, hinge_p, apo_mv, holo_mv, max_v = kernel(apo_in, holo_in, tok_seq_in)
        else:
            seq_probs = seq_hard = jnp.zeros((1, 20), dtype=target_dtype)
            hard_mix = 0.0
            if self._hinge is not None:
                var_id = spec["var_id"]
                rep = loss_input.seq_rep
                if var_id not in rep.probs or var_id not in rep.hard_one_hot:
                    raise _err(ErrorCode.CONTRACT, "seq_rep", f"Missing design variable {var_id!r} for hinge prior.", "sbp.loss.compute")
                probs_v = rep.probs[var_id]
                hard_v = rep.hard_one_hot[var_id]
                if self._hinge["max_mut_idx"] >= probs_v.shape[0]:
                    raise _err(
                        ErrorCode.CONTRACT,
                        "mutable_residues_1based",
                        f"Hinge mutable index {self._hinge['max_mut_idx']} out of range for var {var_id!r} length {probs_v.shape[0]}.",
                        "sbp.loss.compute",
                    )
                seq_probs = probs_v
                seq_hard = hard_v
                hard_mix = float(loss_input.sched_params.get("hard", 0.0))
            kernel = self._get_kernel(
                eval_mode=False, apo_p0=apo_p0, holo_p0=holo_p0, lig_0=lig_0, lig_1=lig_1, ref_r0=ref_r0, dtype_name=dtype_name
            )
            total, apo_l, holo_l, holo_u, hinge_p, apo_mv, holo_mv, max_v = kernel(
                apo_in, holo_in, seq_probs, seq_hard, jnp.asarray(hard_mix, dtype=target_dtype)
            )

        return LossOutput(
            total_loss=total,
            terms={
                "apo_loss": apo_l,
                "holo_loss": holo_l,
                "holo_unscaled": holo_u,
                "hinge_prior": hinge_p,
                "apo_max_violation": apo_mv,
                "holo_max_violation": holo_mv,
                "maximum_violation": max_v,
            },
            metadata=self._metadata,
        )


def build_sbp_loss(**params: Any) -> SbpDesignLoss:
    """Factory entrypoint for CLI ``--loss-impl`` and Python ``ExtensionRef``."""
    return SbpDesignLoss(**params)
