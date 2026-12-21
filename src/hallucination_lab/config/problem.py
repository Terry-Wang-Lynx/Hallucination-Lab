"""Resolve state, chain and external input declarations without reading files."""

from datetime import date

from ..engine.alphabet import AA_ALPHABET_AF3, validate_aa_alphabet
from .checks import cast, choice, integer, mapping, number, require, section, sequence, source, text


def _indices(items, field):
    for index in sequence(items, field):
        integer(index, field)


def _index_map(items, field):
    result = {}
    for key, value in mapping(items, field).items():
        if isinstance(key, str) and key.isascii() and key.isdigit():
            key = int(key)
        key = str(integer(key, field))
        require(key not in result, field, f"contains duplicate index {key}.")
        result[key] = value
    return result


def _template(raw, field, base):
    entry = section(raw, field, dict(mmcif=None, mmcif_path=None, query_indices=None,
                                     template_indices=None, query_to_template_map=None))
    source(entry, "mmcif", "mmcif_path", field, base, required=True)
    if entry["mmcif"] is not None:
        text(entry["mmcif"], f"{field}.mmcif")
    if entry["query_to_template_map"] is None:
        for name in ("query_indices", "template_indices"):
            _indices(entry[name], f"{field}.{name}")
    else:
        require(entry["query_indices"] is None and entry["template_indices"] is None,
                field, "cannot combine an index map and index lists.")
        entry["query_to_template_map"] = _index_map(entry["query_to_template_map"], field)
        for index in entry["query_to_template_map"].values():
            integer(index, field)
    return {k: v for k, v in entry.items() if v is not None}


def _chain(raw, field, base):
    kind = mapping(raw, field).get("kind")
    choice(kind, f"{field}.kind", ("protein", "ligand"))
    defaults = dict(business_entity_id=None, copy_index=1)
    if kind == "protein":
        defaults.update(sequence=None, length=None, fixed_residues=None, homolog_site_mask=None,
                        unpaired_msa="", paired_msa="", unpaired_msa_path=None, paired_msa_path=None,
                        ptms=[], templates=[])
    else:
        defaults.update(ligand_kind=None, ccd_ids=[], smiles=None, user_ccd_mmcif=None,
                        user_ccd_path=None, description=None)
    chain = section(raw, field, defaults, ("kind", "chain_id"))
    text(chain["chain_id"], f"{field}.chain_id")
    integer(chain["copy_index"], f"{field}.copy_index", 1)
    if chain["business_entity_id"] is not None:
        text(chain["business_entity_id"], f"{field}.business_entity_id")
    if kind == "ligand":
        code = chain["ligand_kind"]
        choice(code, f"{field}.ligand_kind", ("ccd", "smiles", "user_ccd"))
        source(chain, "user_ccd_mmcif", "user_ccd_path", field, base, required=code == "user_ccd")
        for key in ("description", "smiles", "user_ccd_mmcif"):
            if chain[key] is not None:
                text(chain[key], f"{field}.{key}")
        codes = sequence(chain["ccd_ids"], f"{field}.ccd_ids")
        for item in codes:
            text(item, f"{field}.ccd_ids")
        require(bool(codes) == (code != "smiles") and bool(chain["smiles"]) == (code == "smiles"),
                field, "requires CCD identifiers or a SMILES string matching ligand_kind.")
        return chain

    require(chain["ptms"] in (None, [], ()), f"{field}.ptms", "cannot contain PTMs or modifications.")
    chain["ptms"] = []
    seq = chain["sequence"]
    if seq is not None:
        text(seq, f"{field}.sequence")
        require(set(seq) <= set(AA_ALPHABET_AF3), f"{field}.sequence", "contains unknown letters.")
        if chain["length"] is None:
            chain["length"] = len(seq)
        require(chain["length"] == len(seq), f"{field}.length", "disagrees with the sequence length.")
    length = integer(chain["length"], f"{field}.length", 1)
    if chain["fixed_residues"] is not None:
        fixed = _index_map(chain["fixed_residues"], f"{field}.fixed_residues")
        for pos, letter in fixed.items():
            require(int(pos) < length and letter in AA_ALPHABET_AF3 and (not seq or seq[int(pos)] == letter),
                    f"{field}.fixed_residues", f"has an invalid entry at position {pos}.")
        chain["fixed_residues"] = fixed
    mask = chain["homolog_site_mask"]
    if mask is not None:
        sequence(mask, f"{field}.homolog_site_mask")
        require(len(mask) == length and all(type(x) is bool for x in mask),
                f"{field}.homolog_site_mask", f"needs {length} booleans.")
        chain["homolog_site_mask"] = tuple(mask)
    for key in ("unpaired_msa", "paired_msa"):
        if chain[key] is None:
            chain[key] = ""
        require(isinstance(chain[key], str), f"{field}.{key}", "must be text.")
        source(chain, key, f"{key}_path", field, base)
    templates = sequence(chain["templates"], f"{field}.templates")
    chain["templates"] = [_template(t, f"{field}.templates[{i}]", base) for i, t in enumerate(templates)]
    return chain


def _reference(raw, field, base):
    ref = section(raw, field, dict(coordinates=None, coordinates_path=None, atom_mask=None,
                                   token_indices=None, metadata={}))
    source(ref, "coordinates", "coordinates_path", field, base, required=True)
    if ref["coordinates"] is not None:
        require(ref["atom_mask"] is not None, field, "requires atom_mask for inline coordinates.")
    if ref["token_indices"] is not None:
        _indices(ref["token_indices"], f"{field}.token_indices")
    mapping(ref["metadata"], f"{field}.metadata")
    return ref


def _bindings(state, variables, covered, field):
    proteins = {c["chain_id"]: c["length"] for c in state["chains"] if c["kind"] == "protein"}
    assigned = {(c["chain_id"], int(i)) for c in state["chains"] for i in c.get("fixed_residues") or {}}
    for i, raw in enumerate(sequence(state["design_bindings"], f"{field}.design_bindings")):
        name = f"{field}.design_bindings[{i}]"
        b = section(raw, name, {}, ("chain_id", "var_id", "residue_indices", "var_indices"))
        cid = text(b["chain_id"], f"{name}.chain_id")
        vid = text(b["var_id"], f"{name}.var_id")
        require(vid in variables and cid in proteins, name, "references an unknown variable or protein.")
        v, r = b["var_indices"], b["residue_indices"]
        _indices(v, f"{name}.var_indices")
        _indices(r, f"{name}.residue_indices")
        require(v and len(v) == len(r), name, "requires non-empty index lists of equal length.")
        require(max(v) < variables[vid] and max(r) < proteins[cid], name, "contains an out-of-range index.")
        covered[vid].update(v)
        for index in r:
            require((cid, index) not in assigned, name, "assigns a fixed or already bound residue.")
            assigned.add((cid, index))


def _state(raw, field, base, variables, covered, model):
    state = section(raw, field, dict(
        design_bindings=[], bonded_atom_pairs=[], user_ccd_mmcif=None, user_ccd_path=None,
        reference_structures={}, need_msa_pairing=None, resolve_msa_overlaps=True,
        max_templates=4, msa_crop_size=16384, max_paired_sequence_per_species=600,
        token_buckets=None, feature_seed=None, conformer_max_iterations=None,
        ref_max_modified_date=None, drop_ligand_leaving_atoms=True, fix_standalone_glycans=False,
    ), ("state_id", "chains"))
    text(state["state_id"], f"{field}.state_id")
    chains = sequence(state["chains"], f"{field}.chains")
    state["chains"] = [_chain(c, f"{field}.chains[{i}]", base) for i, c in enumerate(chains)]
    require(chains and len({c["chain_id"] for c in chains}) == len(chains),
            f"{field}.chains", "requires non-empty chains with unique IDs.")
    _bindings(state, variables, covered, field)
    source(state, "user_ccd_mmcif", "user_ccd_path", field, base)
    if state["user_ccd_mmcif"] is not None:
        text(state["user_ccd_mmcif"], f"{field}.user_ccd_mmcif")
    for pair in sequence(state["bonded_atom_pairs"], f"{field}.bonded_atom_pairs"):
        require(len(sequence(pair, field)) == 2, field, "requires two endpoints per bond.")
        for endpoint in pair:
            require(len(sequence(endpoint, field)) == 3, field, "requires [chain, residue, atom] endpoints.")
            text(endpoint[0], field)
            integer(endpoint[1], field, 1)
            text(endpoint[2], field)
    if state["need_msa_pairing"] is not None:
        require(type(state["need_msa_pairing"]) is bool, f"{field}.need_msa_pairing", "must be boolean.")
    for name in ("max_templates", "msa_crop_size", "max_paired_sequence_per_species", "conformer_max_iterations"):
        if name != "conformer_max_iterations" or state[name] is not None:
            integer(state[name], f"{field}.{name}", 0 if name == "max_templates" else 1)
    if model["msa_sampling"] == "fixed":
        require(state["msa_crop_size"] >= model["num_msa"], f"{field}.msa_crop_size", "is below model.num_msa.")
    if state["feature_seed"] is not None:
        require(integer(state["feature_seed"], field) < 2**32, f"{field}.feature_seed", "exceeds 32 bits.")
    buckets = state["token_buckets"]
    if buckets is not None:
        _indices(buckets, f"{field}.token_buckets")
        require(buckets and buckets[0] > 0 and list(buckets) == sorted(set(buckets)),
                f"{field}.token_buckets", "must be positive and strictly increasing.")
    modified = state["ref_max_modified_date"]
    if modified is not None:
        state["ref_max_modified_date"] = date.fromisoformat(str(modified)).isoformat()
    refs = mapping(state["reference_structures"], f"{field}.reference_structures")
    state["reference_structures"] = {
        text(k, field): _reference(v, f"{field}.reference_structures.{k}", base) for k, v in refs.items()
    }
    return state


def problem(raw, base, model, dtype):
    spec = section(raw, "problem", dict(
        design_vars={}, aa_alphabet=list(AA_ALPHABET_AF3), init_mode="random", init_std=0.01,
        init_sequence_logit=5.0, init_sequences=None, init_vars=None, init_vars_path=None,
    ), ("states",))
    validate_aa_alphabet(sequence(spec["aa_alphabet"], "problem.aa_alphabet"))
    mode = spec["init_mode"]
    choice(mode, "problem.init_mode", ("random", "sequence", "explicit"))
    variables = mapping(spec["design_vars"], "problem.design_vars")
    for key, length in variables.items():
        text(key, "problem.design_vars")
        integer(length, f"problem.design_vars.{key}", 1)
    number(spec["init_std"], "problem.init_std")
    number(spec["init_sequence_logit"], "problem.init_sequence_logit", minimum=None)
    if mode != "explicit":
        key = "init_std" if mode == "random" else "init_sequence_logit"
        cast(spec[key], dtype, f"problem.{key}")
    source(spec, "init_vars", "init_vars_path", "problem", base, required=mode == "explicit")
    if spec["init_vars"] is not None or spec["init_vars_path"] is not None:
        require(mode == "explicit", "problem.init_mode", "must be explicit for supplied initial variables.")
    if spec["init_vars"] is not None:
        initial = mapping(spec["init_vars"], "problem.init_vars")
        require(initial.keys() == variables.keys(), "problem.init_vars", "must match problem.design_vars keys.")
    if spec["init_sequences"] is not None:
        require(mode == "sequence", "problem.init_mode", "must be sequence for supplied initial sequences.")
        sequences = mapping(spec["init_sequences"], "problem.init_sequences")
        for key, seq in sequences.items():
            text(seq, "problem.init_sequences")
            require(key in variables and len(seq) == variables[key] and set(seq) <= set(AA_ALPHABET_AF3),
                    "problem.init_sequences", "must match the declared variables.")
    states = sequence(spec["states"], "problem.states")
    covered = {key: set() for key in variables}
    spec["states"] = [
        _state(s, f"problem.states[{i}]", base, variables, covered, model) for i, s in enumerate(states)
    ]
    require(states and len({s["state_id"] for s in states}) == len(states),
            "problem.states", "requires one or more states with unique IDs.")
    if len(states) > 1:
        labels = [f"{s['state_id']}:{c['chain_id']}" for s in states for c in s["chains"]]
        require(len(labels) == len(set(labels)), "problem.states", "has ambiguous state:chain labels.")
    for key, length in variables.items():
        require(len(covered[key]) == length, f"problem.design_vars.{key}", "has unbound indices.")
    return spec
