#!/usr/bin/env python3
"""Recompute homology-grouped SBP structural-atlas summaries from raw per-complex observations.

Covers summary_by_site.tsv and summary_metrics.json (close/far structural-homology
cohorts); does not cover ligand_size_contacts.tsv.

Pure Python 3 standard library; no third-party packages required.

Usage:
    python3 examples/sbp/data/recompute.py           # print key tables and metrics
    python3 examples/sbp/data/recompute.py --write   # regenerate summary_by_site.tsv & summary_metrics.json
    python3 examples/sbp/data/recompute.py --check   # verify summary_by_site.tsv & summary_metrics.json match raw observations
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import io
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN_TOPS = [2.3125 + 0.3125 * i for i in range(63)]
QUANTILES = (
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(3, 4),
    Fraction(9, 10),
)
CUTOFFS = (4.0, 4.5, 5.0)
MIN_POSITIVE_CLUSTERS = 8


def load_tsv(path: Path) -> list[dict[str, str]]:
    if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            return list(csv.DictReader(f, delimiter='\t'))
    with path.open('r', encoding='utf-8') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def c70_quantiles(
    pairs: list[tuple[float, str]],
    qs: tuple[Fraction, ...] = QUANTILES,
) -> list[float] | None:
    """Exact 70%-cluster-equal empirical quantiles via rational arithmetic.

    Each observed cluster70 group receives total weight 1, split equally among
    its observations. For each target probability q, returns the smallest
    observed value whose cumulative cluster-equal weight reaches >= q.
    """
    if not pairs:
        return None
    obs = sorted(pairs, key=lambda x: x[0])
    counts = Counter(c for _, c in obs)
    n_clusters = len(counts)
    out: list[float] = []
    for q in qs:
        target = q * n_clusters
        acc = Fraction(0)
        chosen = obs[-1][0]
        for val, clu in obs:
            acc += Fraction(1, counts[clu])
            if acc >= target:
                chosen = val
                break
        out.append(round(chosen, 4))
    return out


def c70_contact_rate(
    pairs: list[tuple[float, str]],
    cutoff: float = 4.5,
) -> tuple[int, int, float | None]:
    if not pairs:
        return 0, 0, None
    groups: dict[str, list[int]] = defaultdict(list)
    hits = 0
    for d, clu in pairs:
        ok = int(d <= cutoff)
        hits += ok
        groups[clu].append(ok)
    rate_frac = sum(Fraction(sum(v), len(v)) for v in groups.values()) / len(groups)
    return hits, len(groups), round(float(rate_frac), 4)


def snap_af3_bin(value_A: float) -> tuple[float, int]:
    idx = bisect.bisect_left(BIN_TOPS, value_A)
    return BIN_TOPS[idx], idx


def chem_bucket(ligand_class: str) -> str:
    if ligand_class in ('monosaccharide', 'polyol', 'modified_sugar'):
        return 'sugar_polyol'
    return ligand_class


def recompute_all() -> tuple[dict, list[dict[str, object]]]:
    complexes = load_tsv(HERE / 'complexes.tsv')
    ref_sites = load_tsv(HERE / 'reference_sites.tsv')
    mappings = load_tsv(HERE / 'all_reference_mappings.tsv.gz')
    win_dists = load_tsv(HERE / 'window_site_distances.tsv.gz')
    oc_rows = load_tsv(HERE / 'open_closed_transfer.tsv')

    c_by_id = {int(r['complex_id']): r for r in complexes}
    assert len(c_by_id) == 124

    rbs_sites = [r for r in ref_sites if r['ref'] == 'RbsB']
    als_sites = [r for r in ref_sites if r['ref'] == 'EcAlsB']
    assert len(rbs_sites) == 271 and len(als_sites) == 288

    rbs_meta = {r['ref_pos']: r for r in rbs_sites}
    als_meta = {r['ref_pos']: r for r in als_sites}
    bridge = [(r['ref_pos'], r['reciprocal_partner_pos']) for r in rbs_sites if r['reciprocal_partner_pos']]
    assert len(bridge) == 259

    # Index raw full-reference mappings: map_by_ref[(ref_tag, ref_pos)][cid] = (source_res, source_aa, heavy_A)
    map_by_ref: dict[tuple[str, str], dict[int, tuple[str, str, float]]] = defaultdict(dict)
    for r in mappings:
        map_by_ref[(r['ref'], r['ref_pos'])][int(r['complex_id'])] = (
            r['source_res'], r['source_aa'], float(r['heavy_A'])
        )

    scopes = {
        'close': [cid for cid, r in c_by_id.items() if r['scope'] == 'close'],
        'far': [cid for cid, r in c_by_id.items() if r['scope'] == 'far'],
        'all': sorted(c_by_id),
    }
    cohort_summary = {}
    for sc, cids in scopes.items():
        cohort_summary[sc] = {
            'complexes': len(cids),
            'pdbs': len({c_by_id[i]['pdb'] for i in cids}),
            'sequences': len({c_by_id[i]['seq_id'] for i in cids}),
            'clusters70': len({c_by_id[i]['cluster70'] for i in cids}),
            'clusters45': len({c_by_id[i]['cluster45'] for i in cids}),
            'ligands': len({c_by_id[i]['ligand_name'] for i in cids}),
            'ligand_classes': dict(sorted(Counter(c_by_id[i]['ligand_class'] for i in cids).items())),
        }
    c70_close = {c_by_id[i]['cluster70'] for i in scopes['close']}
    c70_far = {c_by_id[i]['cluster70'] for i in scopes['far']}
    cohort_summary['straddling_clusters70_close_far'] = sorted(c70_close & c70_far)

    def eval_obs_threshold(
        obs: list[tuple[float, str]],
        total_complexes: int,
        total_clusters: int,
        cutoff: float,
        mode: str,
    ) -> bool:
        if not obs:
            return False
        if mode == 'unweighted':
            hits = sum(d <= cutoff for d, _ in obs)
            return 2 * len(obs) >= total_complexes and 2 * hits >= len(obs)
        groups: dict[str, list[int]] = defaultdict(list)
        for d, clu in obs:
            groups[clu].append(int(d <= cutoff))
        rate_sum = sum(Fraction(sum(v), len(v)) for v in groups.values())
        return 2 * len(groups) >= total_clusters and 2 * rate_sum >= len(groups)

    def eval_single_ref(cids: list[int], ref_tag: str, ref_pos: str, cutoff: float, mode: str) -> bool:
        mp = map_by_ref[(ref_tag, ref_pos)]
        obs = [(mp[i][2], c_by_id[i]['cluster70']) for i in cids if i in mp]
        n_c70_tot = len({c_by_id[i]['cluster70'] for i in cids})
        return eval_obs_threshold(obs, len(cids), n_c70_tot, cutoff, mode)

    def eval_two_ref_agree(cids: list[int], r_pos: str, a_pos: str, cutoff: float, mode: str) -> bool:
        mr = map_by_ref[('R', r_pos)]
        ma = map_by_ref[('A', a_pos)]
        obs = [
            (mr[i][2], c_by_id[i]['cluster70'])
            for i in cids
            if i in mr and i in ma and mr[i][0] == ma[i][0]
        ]
        n_c70_tot = len({c_by_id[i]['cluster70'] for i in cids})
        return eval_obs_threshold(obs, len(cids), n_c70_tot, cutoff, mode)

    consensus_matrix = {}
    for sc, cids in scopes.items():
        consensus_matrix[sc] = {}
        for cutoff in CUTOFFS:
            ckey = f'{cutoff:.1f}A'
            consensus_matrix[sc][ckey] = {}
            for mode in ('unweighted', 'cluster70_equal'):
                rbs_all = sorted(
                    int(r['ref_pos']) for r in rbs_sites
                    if eval_single_ref(cids, 'R', r['ref_pos'], cutoff, mode)
                )
                als_all = sorted(
                    int(r['ref_pos']) for r in als_sites
                    if eval_single_ref(cids, 'A', r['ref_pos'], cutoff, mode)
                )
                both_indep = sorted(
                    int(rp) for rp, ap in bridge
                    if eval_single_ref(cids, 'R', rp, cutoff, mode) and eval_single_ref(cids, 'A', ap, cutoff, mode)
                )
                two_agree = sorted(
                    int(rp) for rp, ap in bridge
                    if eval_two_ref_agree(cids, rp, ap, cutoff, mode)
                )
                consensus_matrix[sc][ckey][mode] = {
                    'rbsb_271_count': len(rbs_all),
                    'alsb_288_count': len(als_all),
                    'both_ref_independent_259_count': len(both_indep),
                    'two_ref_exact_agree_259_count': len(two_agree),
                    'rbsb_positions': rbs_all,
                    'both_ref_independent_rbsb_positions': both_indep,
                    'two_ref_exact_agree_rbsb_positions': two_agree,
                }

    # Index 33-window-site distance observations
    w_by_pos: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in win_dists:
        cid = int(r['complex_id'])
        meta = c_by_id[cid]
        pos = int(r['rbsb_pos'])
        w_by_pos[pos].append({
            'complex_id': cid,
            'pdb': meta['pdb'],
            'chain': meta['chain'],
            'ligand_ccd': meta['ligand_ccd'],
            'scope': meta['scope'],
            'cohort': meta['cohort'],
            'ligand_class': meta['ligand_class'],
            'ligand_size_bin': meta['ligand_size_bin'],
            'cluster70': meta['cluster70'],
            'rbsb_pos': pos,
            'window': r['window'],
            'status': r['mapping_status'],
            'source_aa': r['source_aa'],
            'heavy_A': float(r['heavy_A']) if r['heavy_A'] else None,
            'direct': int(r['direct_contact_4_5A']) if r['direct_contact_4_5A'] != '' else None,
            'rep_nearest_A': float(r['rep_nearest_A']) if r['rep_nearest_A'] else None,
            'rep_real_A': float(r['rep_real_A']) if r['rep_real_A'] else None,
        })

    window_positions = sorted(w_by_pos)
    win_members: dict[str, list[int]] = defaultdict(list)
    for pos in window_positions:
        win_members[str(w_by_pos[pos][0]['window'])].append(pos)

    def summarize_site_distances(pos: int, rs: list[dict[str, object]]) -> dict[str, object]:
        meta_r = rbs_meta[str(pos)]
        ap = meta_r['reciprocal_partner_pos']
        als_tag = f"{als_meta[ap]['ref_aa']}{ap}" if ap else ''
        mapped = [x for x in rs if x['status'] in ('two_references', 'rbsb_only')]

        def scope_stats(sub):
            hits = [x for x in sub if x['direct'] == 1]
            nohits = [x for x in sub if x['direct'] == 0]
            h_pairs = [(float(x['heavy_A']), str(x['cluster70'])) for x in sub if x['heavy_A'] is not None]
            r_pairs = [(float(x['rep_nearest_A']), str(x['cluster70'])) for x in sub if x['rep_nearest_A'] is not None]
            rr_pairs = [(float(x['rep_real_A']), str(x['cluster70'])) for x in hits if x['rep_real_A'] is not None]
            nh_pairs = [(float(x['rep_nearest_A']), str(x['cluster70'])) for x in nohits if x['rep_nearest_A'] is not None]
            n_hit, n_c70_m, c70_rt = c70_contact_rate(h_pairs, 4.5)
            n_c70_h = len({str(x['cluster70']) for x in hits})
            return {
                'n_map': len(sub), 'n_c70_m': n_c70_m, 'n_hit': n_hit, 'n_c70_h': n_c70_h,
                'c70_rate': c70_rt,
                'all_heavy_q': c70_quantiles(h_pairs),
                'all_rep_q': c70_quantiles(r_pairs),
                'hit_rep_real_q': c70_quantiles(rr_pairs),
                'nohit_rep_q': c70_quantiles(nh_pairs),
            }

        st_all = scope_stats(mapped)
        st_cl = scope_stats([x for x in mapped if x['scope'] == 'close'])
        st_fr = scope_stats([x for x in mapped if x['scope'] == 'far'])

        def qfmt(q, idx):
            return f'{q[idx]:.2f}' if q is not None else ''

        def qtriple(q):
            return '/'.join(qfmt(q, k) for k in (0, 2, 4)) if q is not None else ''

        def bucket_fmt(bname):
            sub = [x for x in mapped if chem_bucket(str(x['ligand_class'])) == bname]
            if not sub:
                return '0/0'
            return f"{sum(x['direct'] == 1 for x in sub)}/{len(sub)}"

        return {
            'rbsb_pos': pos,
            'rbsb_site': f"{meta_r['ref_aa']}{pos}",
            'alsb_site': als_tag,
            'lobe': meta_r['lobe'],
            'window': meta_r['holo_window'] or 'hinge_counterexample',
            'preset_cap_A': meta_r['preset_cap_A'],
            'close_mapped': st_cl['n_map'],
            'close_c70_mapped': st_cl['n_c70_m'],
            'close_hit_4_5A': st_cl['n_hit'],
            'close_c70_rate': st_cl['c70_rate'] if st_cl['c70_rate'] is not None else '',
            'far_mapped': st_fr['n_map'],
            'far_c70_mapped': st_fr['n_c70_m'],
            'far_hit_4_5A': st_fr['n_hit'],
            'far_c70_rate': st_fr['c70_rate'] if st_fr['c70_rate'] is not None else '',
            'all_mapped': st_all['n_map'],
            'all_c70_mapped': st_all['n_c70_m'],
            'all_hit_4_5A': st_all['n_hit'],
            'all_c70_hit': st_all['n_c70_h'],
            'all_c70_rate': st_all['c70_rate'] if st_all['c70_rate'] is not None else '',
            'uncond_close_heavy_p10_p50_p90': qtriple(st_cl['all_heavy_q']),
            'uncond_far_heavy_p10_p50_p90': qtriple(st_fr['all_heavy_q']),
            'uncond_close_rep_p10_p50_p90': qtriple(st_cl['all_rep_q']),
            'uncond_far_rep_p10_p50_p90': qtriple(st_fr['all_rep_q']),
            'uncond_all_heavy_p10_p50_p90': qtriple(st_all['all_heavy_q']),
            'uncond_all_rep_p10_p50_p90': qtriple(st_all['all_rep_q']),
            'cond_hit_rep_real_p10_p50_p90': qtriple(st_all['hit_rep_real_q']),
            'nohit_rep_p50': qfmt(st_all['nohit_rep_q'], 2),
            'sugar_polyol_hit_over_map': bucket_fmt('sugar_polyol'),
            'nucleoside_hit_over_map': bucket_fmt('nucleoside'),
            'amino_acid_hit_over_map': bucket_fmt('amino_acid'),
            'aromatic_acid_hit_over_map': bucket_fmt('aromatic_acid'),
        }

    summary_rows: list[dict[str, object]] = []
    for pos in window_positions:
        summary_rows.append(summarize_site_distances(pos, w_by_pos[pos]))

    # Add P237 distant counterexample directly from all_reference_mappings.tsv.gz (heavy_A only)
    p237_rows = []
    mr237 = map_by_ref[('R', '237')]
    ma272 = map_by_ref[('A', '272')]
    for cid in sorted(c_by_id):
        meta = c_by_id[cid]
        r_ent = mr237.get(cid)
        a_ent = ma272.get(cid)
        if r_ent is None:
            st, hA, dc = 'unmapped', None, None
        elif a_ent is not None and r_ent[0] != a_ent[0]:
            st, hA, dc = 'conflict', None, None
        else:
            st = 'two_references' if a_ent is not None else 'rbsb_only'
            hA = r_ent[2]
            dc = int(hA <= 4.5)
        p237_rows.append({
            'complex_id': cid, 'scope': meta['scope'], 'ligand_class': meta['ligand_class'],
            'cluster70': meta['cluster70'], 'status': st, 'heavy_A': hA, 'direct': dc,
            'rep_nearest_A': None, 'rep_real_A': None,
        })
    summary_rows.append(summarize_site_distances(237, p237_rows))

    # Explicit C70-equal P237 counterexample summary (for summary_metrics.json & docs verification)
    p237_cl_pairs = [(float(x['heavy_A']), str(x['cluster70'])) for x in p237_rows if x['scope'] == 'close' and x['heavy_A'] is not None]
    p237_fr_pairs = [(float(x['heavy_A']), str(x['cluster70'])) for x in p237_rows if x['scope'] == 'far' and x['heavy_A'] is not None]
    p237_cl_hit, p237_cl_c70, p237_cl_rt = c70_contact_rate(p237_cl_pairs, 4.5)
    p237_fr_hit, p237_fr_c70, p237_fr_rt = c70_contact_rate(p237_fr_pairs, 4.5)
    p237_cl_q = c70_quantiles(p237_cl_pairs)
    p237_fr_q = c70_quantiles(p237_fr_pairs)
    p237_summary = {
        'close_mapped': len(p237_cl_pairs),
        'close_clusters70': p237_cl_c70,
        'close_hit_4_5A': p237_cl_hit,
        'close_c70_rate': p237_cl_rt,
        'close_heavy_c70_p10_p50_p90_A': [p237_cl_q[0], p237_cl_q[2], p237_cl_q[4]],
        'far_mapped': len(p237_fr_pairs),
        'far_clusters70': p237_fr_c70,
        'far_hit_4_5A': p237_fr_hit,
        'far_c70_rate': p237_fr_rt,
        'far_heavy_c70_p10_p50_p90_A': [p237_fr_q[0], p237_fr_q[2], p237_fr_q[4]],
    }

    # Unified C70-equal R141 side-chain comparison (conditional on direct contact <= 4.5 A),
    # explicitly keeping rep_nearest_A and rep_real_A separate.
    r141_mapped = [x for x in w_by_pos[141] if x['status'] in ('two_references', 'rbsb_only') and x['direct'] == 1]
    r141_arg_near = [(float(x['rep_nearest_A']), str(x['cluster70'])) for x in r141_mapped if x['scope'] == 'close' and x['source_aa'] == 'R']
    r141_arg_real = [(float(x['rep_real_A']), str(x['cluster70'])) for x in r141_mapped if x['scope'] == 'close' and x['source_aa'] == 'R']
    r141_phe_near = [(float(x['rep_nearest_A']), str(x['cluster70'])) for x in r141_mapped if x['scope'] == 'far' and x['source_aa'] == 'F']
    r141_phe_real = [(float(x['rep_real_A']), str(x['cluster70'])) for x in r141_mapped if x['scope'] == 'far' and x['source_aa'] == 'F']
    r141_sidechain = {
        'weighting': 'cluster70_equal',
        'close_Arg_n': len(r141_arg_near),
        'close_Arg_clusters70': len({c for _, c in r141_arg_near}),
        'close_Arg_rep_nearest_c70_median_A': c70_quantiles(r141_arg_near, (Fraction(1, 2),))[0],
        'close_Arg_rep_real_c70_median_A': c70_quantiles(r141_arg_real, (Fraction(1, 2),))[0],
        'far_Phe_n': len(r141_phe_near),
        'far_Phe_clusters70': len({c for _, c in r141_phe_near}),
        'far_Phe_rep_nearest_c70_median_A': c70_quantiles(r141_phe_near, (Fraction(1, 2),))[0],
        'far_Phe_rep_real_c70_median_A': c70_quantiles(r141_phe_real, (Fraction(1, 2),))[0],
    }

    # Recompute Leave-One-Cluster-Out (LOCO) cap check across all 62 cluster70 groups
    all_clusters = sorted({r['cluster70'] for r in complexes})
    by_win_cid: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for pos in window_positions:
        for rec in w_by_pos[pos]:
            by_win_cid[(str(rec['window']), int(rec['complex_id']))].append(rec)

    q90 = (Fraction(9, 10),)

    def fit_caps(train_cids: set[int]) -> dict[int, float]:
        caps = {}
        for wname, positions in win_members.items():
            win_pos_pairs = [
                (float(x['rep_real_A']), str(x['cluster70']))
                for p in positions for x in w_by_pos[p]
                if int(x['complex_id']) in train_cids and x['rep_real_A'] is not None
            ]
            fallback = c70_quantiles(win_pos_pairs, q90)[0]
            for p in positions:
                rs_tr = [x for x in w_by_pos[p] if int(x['complex_id']) in train_cids]
                pos_pairs = [(float(x['rep_real_A']), str(x['cluster70'])) for x in rs_tr if x['rep_real_A'] is not None]
                n_c70_pos = len({c for _, c in pos_pairs})
                p90 = c70_quantiles(pos_pairs, q90)[0] if pos_pairs else None
                floor_2dri = next(
                    (float(x['rep_real_A']) for x in rs_tr if x['pdb'] == '2DRI' and x['rep_real_A'] is not None),
                    0.0,
                )
                start = p90 if (n_c70_pos >= MIN_POSITIVE_CLUSTERS and p90 is not None) else max(p90 or 0.0, fallback)
                cap_val, _ = snap_af3_bin(max(start, floor_2dri))
                caps[p] = cap_val
        return caps

    # Verify full-dataset caps match preset rbsb_cortisol.json caps 33/33
    full_caps = fit_caps(set(c_by_id))
    for p in window_positions:
        expected_cap = float(rbs_meta[str(p)]['preset_cap_A'])
        assert abs(full_caps[p] - expected_cap) < 1e-6, (p, full_caps[p], expected_cap)

    loco_true_win = 0
    loco_true_pass = 0
    loco_neg_win = 0
    loco_neg_false_pass = 0
    loco_by_win = {w: {'true_win': 0, 'true_pass': 0, 'neg_win': 0, 'neg_false_pass': 0} for w in win_members}

    for held_cluster in all_clusters:
        train_cids = {cid for cid, r in c_by_id.items() if r['cluster70'] != held_cluster}
        test_cids = [cid for cid, r in c_by_id.items() if r['cluster70'] == held_cluster]
        caps = fit_caps(train_cids)
        for cid in test_cids:
            for wname, positions in win_members.items():
                rs = by_win_cid[(wname, cid)]
                measured = [x for x in rs if x['rep_nearest_A'] is not None]
                if not measured:
                    continue
                any_real = any(x['rep_real_A'] is not None for x in measured)
                if any_real:
                    loco_true_win += 1
                    loco_by_win[wname]['true_win'] += 1
                    if any(x['rep_real_A'] is not None and float(x['rep_real_A']) <= caps[int(x['rbsb_pos'])] for x in measured):
                        loco_true_pass += 1
                        loco_by_win[wname]['true_pass'] += 1
                elif len(measured) == len(positions):
                    loco_neg_win += 1
                    loco_by_win[wname]['neg_win'] += 1
                    if any(float(x['rep_nearest_A']) <= caps[int(x['rbsb_pos'])] for x in measured):
                        loco_neg_false_pass += 1
                        loco_by_win[wname]['neg_false_pass'] += 1

    metrics = {
        'quantile_definition': 'exact rational cluster70-equal empirical quantile (first ordered value with cumulative weight >= q)',
        'cohorts': cohort_summary,
        'consensus_4_5A_summary': {
            sc: consensus_matrix[sc]['4.5A'] for sc in ('close', 'all', 'far')
        },
        'consensus_all_cutoffs': consensus_matrix,
        'open_closed_transfer': {
            'additional_open_reference_pdbs': ['1URP', '8WL5'],
            'combinations': len(oc_rows),
            'lobe_aligned_13_all_recovered': all(int(r['lobe_aligned_13_matched']) == 13 for r in oc_rows),
            'lobe_aligned_259_range': [
                min(int(r['lobe_aligned_259_matched']) for r in oc_rows),
                max(int(r['lobe_aligned_259_matched']) for r in oc_rows),
            ],
            'cross_state_whole_and_lobe_13': [
                {
                    'rbsb': r['rbsb_state'], 'alsb': r['alsb_state'],
                    'matched': int(r['whole_and_lobe_13_matched']),
                    'missing': r['whole_and_lobe_13_missing'].split(',') if r['whole_and_lobe_13_missing'] else [],
                }
                for r in oc_rows if r['rbsb_state'] != r['alsb_state']
            ],
        },
        'p237_counterexample_c70': p237_summary,
        'r141_sidechain_conditional': r141_sidechain,
        'preset_caps_reproduced_33_of_33': True,
        'leave_one_cluster_out_caps': {
            'clusters_held_out': len(all_clusters),
            'true_contact_windows': loco_true_win,
            'true_contact_retained': loco_true_pass,
            'true_contact_recall': round(loco_true_pass / loco_true_win, 4),
            'fully_mapped_noncontact_windows': loco_neg_win,
            'noncontact_geometric_false_pass': loco_neg_false_pass,
            'noncontact_false_pass_rate': round(loco_neg_false_pass / loco_neg_win, 4),
            'by_window': loco_by_win,
        },
    }
    return metrics, summary_rows


def format_tsv(rows: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), delimiter='\t', lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Write summary_by_site.tsv and summary_metrics.json')
    parser.add_argument('--check', action='store_true', help='Verify committed summaries match recomputed values')
    args = parser.parse_args()

    metrics, rows = recompute_all()
    metrics_text = json.dumps(metrics, indent=2, ensure_ascii=False) + '\n'
    tsv_text = format_tsv(rows)

    m_path = HERE / 'summary_metrics.json'
    t_path = HERE / 'summary_by_site.tsv'

    if args.write:
        m_path.write_text(metrics_text, encoding='utf-8')
        t_path.write_text(tsv_text, encoding='utf-8')
        print(f'Wrote {m_path.name} and {t_path.name}')
    elif args.check:
        ok = True
        for p, expected in ((m_path, metrics_text), (t_path, tsv_text)):
            if not p.is_file() or p.read_text(encoding='utf-8') != expected:
                print(f'MISMATCH: {p}', file=sys.stderr)
                ok = False
        if not ok:
            return 1
        print('PASS: homology-grouped SBP atlas summaries (summary_by_site.tsv, summary_metrics.json) match raw observations exactly.')
    else:
        print(json.dumps({
            'cohorts': metrics['cohorts'],
            'p237_counterexample_c70': metrics['p237_counterexample_c70'],
            'r141_sidechain_conditional': metrics['r141_sidechain_conditional'],
            'leave_one_cluster_out_caps': {
                k: v for k, v in metrics['leave_one_cluster_out_caps'].items() if k != 'by_window'
            },
        }, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
