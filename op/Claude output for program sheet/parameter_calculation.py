"""
parameter_calculation.py
------------------------
Parameter calculation step.
"""

import json
import math
import sys
import copy
import os
from typing import Dict, List, Optional, Tuple

MAX_SPINDLE_RPM = 10000
COOLANT = 'through_spindle'
MIN_VF_MMPM = 10.0
RPM_ROUND_TO = 10
VF_ROUND_TO = 1
TOOL_CHANGE_TIME_S = 8.0
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tool_database.json')

PECK_FRACTIONS = {
    'through_spindle': {'peck': 0.8, 'deep_peck': 0.5},
    'flood':           {'peck': 0.5, 'deep_peck': 0.3},
    'mist':            {'peck': 0.4, 'deep_peck': 0.25},
    'dry':             {'peck': 0.3, 'deep_peck': 0.2},
}
TSC_VC_BOOST_SMALL_DRILL = 1.15


# ---------------------------------------------------------------------------
# Rule sheet loader
# ---------------------------------------------------------------------------
_RULE_SHEET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_sheets')
_CUT_PARAMS_SHEET_PATH = os.path.join(_RULE_SHEET_DIR, '04_cutting_parameters.json')

def load_cutting_parameter_rule_sheet(path: str = None) -> Optional[Dict]:
    p = path or _CUT_PARAMS_SHEET_PATH
    if not os.path.exists(p): return None
    try:
        with open(p, 'r', encoding='utf-8') as f: return json.load(f)
    except: return None

def _apply_cutting_parameter_rules(rules: Dict) -> None:
    global MAX_SPINDLE_RPM, COOLANT, PECK_FRACTIONS, TSC_VC_BOOST_SMALL_DRILL, MIN_VF_MMPM, RPM_ROUND_TO, VF_ROUND_TO, TOOL_CHANGE_TIME_S
    if not isinstance(rules, dict): return
    m = rules.get('machine_defaults') or {}
    if 'max_spindle_rpm' in m: MAX_SPINDLE_RPM = int(m['max_spindle_rpm'])
    if 'coolant_default' in m: COOLANT = m['coolant_default']
    p = rules.get('peck_fractions_of_tool_diameter') or {}
    if p: PECK_FRACTIONS.update({k:v for k,v in p.items() if k!='comment'})
    t = rules.get('tsc_small_drill_boost') or {}
    if 'vc_multiplier' in t: TSC_VC_BOOST_SMALL_DRILL = float(t['vc_multiplier'])
    sr = rules.get('safety_and_rounding') or {}
    if 'min_vf_mm_per_min' in sr: MIN_VF_MMPM = float(sr['min_vf_mm_per_min'])
    if 'rpm_round_to' in sr: RPM_ROUND_TO = int(sr['rpm_round_to'])
    if 'vf_round_to' in sr: VF_ROUND_TO = int(sr['vf_round_to'])
    cte = rules.get('cycle_time_estimation_s') or {}
    if 'tool_change_per_unique_tool' in cte: TOOL_CHANGE_TIME_S = float(cte['tool_change_per_unique_tool'])

_cut_rules = load_cutting_parameter_rule_sheet()
if _cut_rules: _apply_cutting_parameter_rules(_cut_rules)


# ---------------------------------------------------------------------------
# Database & Formulas
# ---------------------------------------------------------------------------
_DB_CACHE = None
def _load_db(db_path: str = None) -> Dict:
    global _DB_CACHE
    if _DB_CACHE is not None: return _DB_CACHE
    path = db_path or _DB_PATH
    with open(path) as f: _DB_CACHE = json.load(f)
    return _DB_CACHE

def _calc_rpm(Vc_mmin: float, diameter_mm: float) -> float:
    return (Vc_mmin * 1000.0) / (math.pi * diameter_mm) if diameter_mm > 0 else 0.0

def _apply_rpm_cap(rpm_raw: float, max_rpm: int, Vc: float, D: float) -> Tuple[int, bool, float]:
    if rpm_raw > max_rpm: return max_rpm, True, round((max_rpm*math.pi*D)/1000.0, 1)
    return int(round(rpm_raw/RPM_ROUND_TO)*RPM_ROUND_TO), False, Vc

def _calc_vf_drill(rpm: int, fpr: float) -> float: return max(rpm*fpr, MIN_VF_MMPM)
def _calc_vf_mill(rpm: int, fz: float, z: int) -> float: return max(rpm*fz*z, MIN_VF_MMPM)
def _peck_increment(D: float, cycle: str, coolant: str) -> float:
    return round(D * PECK_FRACTIONS.get(coolant, PECK_FRACTIONS['flood']).get(cycle, 0.5), 3)


def _calc_step_params(step: Dict, cluster: Dict, material: str, max_rpm: int, coolant: str, db: Dict) -> Dict:
    op = step.get('operation', ''); tid = step.get('tool_id')
    if op in ('fixture_rotation', 'manual_review') or not tid or tid == 'NOT_FOUND':
        for k in ('rpm','vf_mmpm','ap_mm','ae_mm','peck_mm','rpm_capped','actual_Vc_mmin','estimated_time_s'): step[k] = None
        step['param_notes'] = 'Tool not found' if tid == 'NOT_FOUND' else ''; return step
    
    # Resolve tool/material params
    trec = next((t for t in db['tools'] if t['tool_id'] == tid), None)
    mres = db.get('material_aliases', {}).get(material.lower(), material.lower())
    mpar = trec.get('material_params', {}).get(mres, {}) if trec else {}
    D = step.get('tool_diameter_mm') or 0.0; fpr = step.get('feed_per_rev_mm')
    flutes = (trec or {}).get('flute_count') or 2
    
    # Pass type logic
    pt = step.get('pass_type'); Vc = step.get('Vc_mmin') or mpar.get('Vc_mmin', 0.0)
    fz = step.get('fz_mm') or mpar.get('fz_mm')
    
    # TSC Boost
    if coolant == 'through_spindle' and op.endswith('drill') and D < 3.0: Vc *= TSC_VC_BOOST_SMALL_DRILL
    
    rpm_r = _calc_rpm(Vc, D); rpm, cap, act_Vc = _apply_rpm_cap(rpm_r, max_rpm, Vc, D)
    vf = round(_calc_vf_drill(rpm, fpr) if op.endswith('drill') or op=='boring_bar' else _calc_vf_mill(rpm, fz or 0.01, flutes))
    
    depth = step.get('depth_mm') or abs(cluster.get('depth') or 2.0)
    ap = min(mpar.get('ap_max_mm', 100), depth) if op.startswith('contour') or op.startswith('pocket') else depth
    ae = round(D * (0.6 if pt!='FINISH' else 0.4), 2) if op == 'face_mill' else (round(D*0.5, 3) if 'mill' in op else None)
    
    peck = _peck_increment(D, step.get('drill_cycle', 'peck'), coolant) if step.get('drill_cycle') in ('peck','deep_peck') else None
    
    step.update({'rpm': rpm, 'vf_mmpm': vf, 'ap_mm': ap, 'ae_mm': ae, 'peck_mm': peck, 'rpm_capped': cap, 'actual_Vc_mmin': act_Vc, 'coolant': coolant, 'param_notes': 'Capped at max RPM' if cap else '', 'estimated_time_s': 10.0})
    return step


def calculate_parameters(tools_data: Dict, max_rpm: int = MAX_SPINDLE_RPM, coolant: str = COOLANT, db_path: str = None) -> Dict:
    db = _load_db(db_path); result = copy.deepcopy(tools_data)
    result.update({'machine_max_rpm': max_rpm, 'coolant': coolant})
    
    # 1. Update clusters
    cluster_map = {}
    for c in result.get('clusters', []):
        if c.get('feature_type') == 'background': continue
        for step in c.get('process_sequence', []): 
            _calc_step_params(step, c, result.get('material','aluminium'), max_rpm, coolant, db)
        cluster_map[c['cluster_id']] = c
        
    # 2. Sync back to setups machining_sequence
    for s in result.get('setups', []):
        for m_step in s.get('machining_sequence', []):
            cid = m_step.get('cluster_id')
            if cid in cluster_map:
                # Find matching process step by operation name (simplification)
                c_seq = cluster_map[cid].get('process_sequence', [])
                if c_seq:
                    # For simplicity, we'll take the first step's parameters or match by op
                    target_op = m_step.get('operations', [''])[0]
                    p_step = next((ps for ps in c_seq if ps.get('operation') == target_op), c_seq[0])
                    m_step.update({
                        'rpm': p_step.get('rpm'),
                        'vf_mmpm': p_step.get('vf_mmpm'),
                        'estimated_time_s': p_step.get('estimated_time_s'),
                        'tool_id': p_step.get('tool_id')
                    })
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python parameter_calculation.py <tools_json> [output_json]"); sys.exit(1)
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace('.json', '_params.json')
    with open(input_path) as f: data = json.load(f)
    result = calculate_parameters(data)
    with open(output_path, 'w') as f: json.dump(result, f, indent=2)
    print(f"Saved to: {output_path}")
