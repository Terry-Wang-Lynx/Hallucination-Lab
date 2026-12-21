"""Check task-specific constraints after model and loss overrides have been merged."""

from collections import defaultdict
from collections.abc import Mapping
from inspect import signature

from hallucination_lab.contracts import HallucinationLabError

from ._chains import extract_protein_chain_length
from ._common import cfg_err


def loss_state(config, normalize, phase, loss):
    """Only static checks need to resolve the loss without an instance."""
    if loss is not None:
        spec = loss._spec
    else:
        params = config["loss"].get("params", {})
        try:
            _, spec = normalize(**params)
        except TypeError as exc:
            if isinstance(params, Mapping):
                for key in sorted(params.keys() - signature(normalize).parameters.keys(), key=str):
                    raise cfg_err(phase, f"loss.params.{key}", f"Unknown loss option {key!r}.") from exc
            raise cfg_err(phase, "loss.params", str(exc)) from exc
        except HallucinationLabError as exc:
            field = exc.diagnostic.field
            path = f"loss.params.{field}" if field and field != "loss" else "loss"
            raise cfg_err(phase, path, exc.diagnostic.message) from exc
    states = config["problem"]["states"]
    sid = spec["state_id"]
    if sid is None:
        if len(states) != 1:
            raise cfg_err(phase, "loss.params.state_id", "Multiple states present. Set loss.params.state_id.")
        return spec, states[0]
    for state in states:
        if state["state_id"] == sid:
            return spec, state
    raise cfg_err(phase, "loss.params.state_id", f"Unknown state_id {sid!r} in loss.params.state_id.")


def protein_lengths(state):
    return {
        c["chain_id"]: extract_protein_chain_length(c)
        for c in state["chains"] if c["kind"] == "protein"
    }


def check_ids(expected, actual, key, phase):
    missing = set(expected) - set(actual)
    unknown = set(actual) - set(expected)
    if missing or unknown:
        label = "physical" if key == "chain_ids" else key.split("_")[0]
        raise cfg_err(
            phase, f"loss.params.{key}",
            f"{key} must cover all {label} chains. Missing {sorted(missing)}, unknown {sorted(unknown)}.",
        )


def _check_group(group, bindings, label, path, phase):
    """Copies may differ at editable sites only when both point to the same variable."""
    reference = None
    for index, chain in group:
        cid = chain["chain_id"]
        length = extract_protein_chain_length(chain)
        sequence = chain.get("sequence")
        fixed = {int(k): v for k, v in (chain.get("fixed_residues") or {}).items()}
        field = f"{path}.chains[{index}]"
        if len(fixed) != len(chain.get("fixed_residues") or {}):
            raise cfg_err(phase, f"{field}.fixed_residues", "Duplicate residue index in fixed_residues.")
        editable = bindings[cid]
        if reference is None:
            reference = cid, length, sequence, fixed, editable
            continue

        ref_id, ref_length, ref_seq, ref_fixed, ref_editable = reference
        pair = f"Chains {ref_id!r} and {cid!r} in {label}"
        if length != ref_length:
            raise cfg_err(phase, field, f"{pair} have different lengths ({ref_length} and {length}).")
        for pos in range(length):
            left, right = ref_editable.get(pos), editable.get(pos)
            if left or right:
                if not left or not right or left[:2] != right[:2]:
                    binding = (right or left)[2]
                    raise cfg_err(
                        phase, f"{path}.design_bindings[{binding}]",
                        f"{pair} have conflicting editable binding at 0-based position {pos}.",
                    )
            elif fixed.get(pos, sequence[pos] if sequence else None) != ref_fixed.get(
                pos, ref_seq[pos] if ref_seq else None
            ):
                key = "fixed_residues" if pos in fixed or pos in ref_fixed else "sequence"
                raise cfg_err(
                    phase, f"{field}.{key}",
                    f"{pair} have conflicting effective fixed residue at 0-based position {pos}.",
                )


def check_copies(config, phase, selected=None, symmetry=None):
    """Check shared entities in all states and symmetry roles in the active state."""
    for index, state in enumerate(config["problem"]["states"]):
        path = f"problem.states[{index}]"
        proteins = {
            chain["chain_id"]: (i, chain)
            for i, chain in enumerate(state["chains"]) if chain["kind"] == "protein"
        }
        groups = defaultdict(list)
        for entry in proteins.values():
            entity_id = entry[1].get("business_entity_id")
            if entity_id:
                groups[f"business_entity_id={entity_id!r}"].append(entry)
        if state is selected and symmetry:
            for role, ids in enumerate(zip(*symmetry["units"])):
                label = f"{symmetry['type']} symmetry role {role} (loss.params.symmetry.units)"
                groups[label] = [proteins[cid] for cid in ids]

        bindings = defaultdict(dict)
        for i, binding in enumerate(state.get("design_bindings") or ()):
            by_pos = bindings[binding["chain_id"]]
            for pos, vi in zip(binding["residue_indices"], binding["var_indices"]):
                by_pos[pos] = binding["var_id"], vi, i
        for label, group in groups.items():
            if len(group) > 1:
                _check_group(group, bindings, label, path, phase)
