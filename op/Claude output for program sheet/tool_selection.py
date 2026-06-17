"""
tool_selection.py
-----------------
Tool selection step.
"""

import json
import sys
import copy
import math
import os
from typing import Dict, List, Optional, Tuple

DEFAULT_MATERIAL = 'aluminium'
_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tool_database.json')

CIRC_INTERP_TOOL_FRACTION = 0.45
CONTOUR_MILL_TOOL_FRACTION = 0.80
DRILL_EXACT_TOL = 0.01
COUNTERBORE_ENDMILL_EXACT_TOL = 0.05


# ---------------------------------------------------------------------------
# Rule sheet loader
# ---------------------------------------------------------------------------
_RULE_SHEET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_sheets')
_TOOL_POLICY_SHEET_PATH = os.path.join(_RULE_SHEET_DIR, '03_tool_matching_policy.json')

def load_tool_matching_policy_sheet(path: str = None) -> Optional[Dict]:
    p = path or _TOOL_POLICY_SHEET_PATH
    if not os.path.exists(p): return None
    try:
        with open(p, 'r', encoding='utf-8') as f: return json.load(f)
    except: return None

def _apply_tool_matching_policy(policy: Dict) -> None:
    global CIRC_INTERP_TOOL_FRACTION, CONTOUR_MILL_TOOL_FRACTION, DRILL_EXACT_TOL, COUNTERBORE_ENDMILL_EXACT_TOL
    if not isinstance(policy, dict): return
    tol = policy.get('tolerances_mm') or {}
    if 'drill_exact_match' in tol: DRILL_EXACT_TOL = float(tol['drill_exact_match'])
    if 'counterbore_endmill_exact' in tol: COUNTERBORE_ENDMILL_EXACT_TOL = float(tol['counterbore_endmill_exact'])
    dia = policy.get('diameter_resolution') or {}
    circ = dia.get('circular_interp') or {}
    if 'target_fraction_of_bore_diameter' in circ: CIRC_INTERP_TOOL_FRACTION = float(circ['target_fraction_of_bore_diameter'])
    contour = dia.get('contour_mill_boss') or {}
    if 'target_fraction_of_boss_diameter' in contour: CONTOUR_MILL_TOOL_FRACTION = float(contour['target_fraction_of_boss_diameter'])

_tool_policy = load_tool_matching_policy_sheet()
if _tool_policy is not None: _apply_tool_matching_policy(_tool_policy)


# ---------------------------------------------------------------------------
# Database loader
# ---------------------------------------------------------------------------
_DB_CACHE = None
def load_database(db_path: str = None) -> Dict:
    global _DB_CACHE
    if _DB_CACHE is not None: return _DB_CACHE
    path = db_path or _DB_PATH
    with open(path) as f: _DB_CACHE = json.load(f)
    return _DB_CACHE

def _resolve_material(material: str, db: Dict) -> str:
    aliases = db.get('material_aliases', {})
    return aliases.get(material.lower(), material.lower())


# ---------------------------------------------------------------------------
# Tool diameter resolution logic
# ---------------------------------------------------------------------------

def _resolve_spot_drill_diameter(required_dia: float, db: Dict) -> Tuple[float, str]:
    candidates = [t for t in db['tools'] if t.get('operation') in ('spot_drill', 'center_drill') and t.get('locates_holes_up_to_mm', 0) >= required_dia]
    if not candidates:
        all_spots = [t for t in db['tools'] if t.get('operation') in ('spot_drill', 'center_drill')]
        if all_spots:
            best = max(all_spots, key=lambda t: t['diameter_mm'])
            return best['diameter_mm'], f'WARNING: no spot drill covers dia={required_dia}mm'
        return required_dia, f'WARNING: no spot drill found'
    best = min(candidates, key=lambda t: t['diameter_mm'])
    return best['diameter_mm'], ''

def _resolve_twist_drill_diameter(required_dia: float, db: Dict) -> Tuple[float, str]:
    standard_sizes = db.get('standard_drill_sizes_mm', [])
    exact = [t for t in db['tools'] if t.get('operation') == 'twist_drill' and abs(t['diameter_mm'] - required_dia) <= DRILL_EXACT_TOL]
    if exact: return exact[0]['diameter_mm'], ''
    if standard_sizes:
        nearest = min(standard_sizes, key=lambda s: abs(s - required_dia))
        return nearest, f'SUBSTITUTION: {required_dia}mm non-standard, using {nearest}mm' if abs(nearest-required_dia)>DRILL_EXACT_TOL else ''
    return required_dia, f'WARNING: could not resolve drill size {required_dia}mm'

def _resolve_endmill_for_bore(bore_dia: float, db: Dict) -> Tuple[float, str]:
    target = bore_dia * CIRC_INTERP_TOOL_FRACTION
    standard_sizes = db.get('standard_endmill_sizes_mm', [])
    candidates = [s for s in standard_sizes if s < bore_dia]
    if not candidates: return 1.0, f'WARNING: no end mill found smaller than bore {bore_dia}mm'
    best = min(candidates, key=lambda s: abs(s - target))
    return best, f'Bore {bore_dia}mm — using {best}mm end mill'

def _resolve_endmill_for_contour(feature_dia: float, db: Dict) -> Tuple[float, str]:
    target = feature_dia * CONTOUR_MILL_TOOL_FRACTION
    standard_sizes = db.get('standard_endmill_sizes_mm', [])
    candidates = [s for s in standard_sizes if s < feature_dia]
    if not candidates: return 1.0, f'WARNING: no end mill found for boss {feature_dia}mm'
    best = min(candidates, key=lambda s: abs(s - target))
    return best, f'Boss {feature_dia}mm — using {best}mm end mill'

def _resolve_endmill_for_counterbore(cb_dia: float, db: Dict) -> Tuple[float, str]:
    standard_sizes = db.get('standard_endmill_sizes_mm', [])
    exact = [s for s in standard_sizes if abs(s - cb_dia) <= COUNTERBORE_ENDMILL_EXACT_TOL]
    if exact: return exact[0], ''
    candidates = [s for s in standard_sizes if s <= cb_dia]
    if candidates:
        best = max(candidates)
        return best, f'Counterbore {cb_dia}mm — using {best}mm end mill'
    return 1.0, f'WARNING: no end mill found'

def _resolve_facemill_diameter(feature_dia: Optional[float], db: Dict) -> Tuple[float, str]:
    face_mills = [t for t in db['tools'] if t.get('operation') == 'face_mill']
    if not face_mills: return 50.0, 'WARNING: no face mill'
    if feature_dia is None: return min(face_mills, key=lambda t: t['diameter_mm'])['diameter_mm'], 'Unknown area — using smallest face mill'
    candidates = [t for t in face_mills if t['diameter_mm'] >= feature_dia]
    if candidates: return min(candidates, key=lambda t: t['diameter_mm'])['diameter_mm'], ''
    return max(face_mills, key=lambda t: t['diameter_mm'])['diameter_mm'], 'Feature larger than largest face mill'


def _query_tool(operation: str, tool_diameter_mm: float, material: str, db: Dict) -> Optional[Dict]:
    material = _resolve_material(material, db)
    accepted_ops = ('spot_drill', 'center_drill') if operation == 'spot_drill' else (operation,)
    candidates = [t for t in db['tools'] if (t.get('operation') in accepted_ops or (isinstance(t.get('operation'), list) and any(a in t['operation'] for a in accepted_ops))) and material in t.get('material_params', {})]
    if not candidates: return None
    if operation in ('twist_drill', 'micro_drill', 'pilot_drill', 'core_drill', 'spot_drill', 'center_drill', 'boring_bar', 'chamfer_mill', 'tap_rh'):
        exact = [t for t in candidates if abs(t['diameter_mm'] - tool_diameter_mm) <= DRILL_EXACT_TOL]
        return exact[0] if exact else min(candidates, key=lambda t: abs(t['diameter_mm'] - tool_diameter_mm))
    fitting = [t for t in candidates if t['diameter_mm'] >= tool_diameter_mm - DRILL_EXACT_TOL]
    return min(fitting, key=lambda t: t['diameter_mm']) if fitting else min(candidates, key=lambda t: abs(t['diameter_mm'] - tool_diameter_mm))


def _assign_tool_to_step(step: Dict, cluster: Dict, material: str, db: Dict) -> Dict:
    op = step.get('operation', ''); req_dia = step.get('diameter_mm')
    if op in ('fixture_rotation', 'manual_review'):
        for k in ('tool_id','tool_description','tool_diameter_mm','manufacturer','product_line','grade','Vc_mmin','feed_per_rev_mm','fz_mm'): step[k] = None
        step['tool_notes'] = ''; return step
    
    tool_notes = ''; tool_dia = req_dia or 0
    if op == 'spot_drill': tool_dia, note = _resolve_spot_drill_diameter(req_dia or 0, db); tool_notes += note
    elif op in ('twist_drill', 'micro_drill', 'pilot_drill', 'core_drill'): tool_dia, note = _resolve_twist_drill_diameter(req_dia or 0, db); tool_notes += note
    elif op == 'circular_interp': tool_dia, note = _resolve_endmill_for_bore(req_dia or 10, db); tool_notes += note
    elif op == 'contour_mill': tool_dia, note = _resolve_endmill_for_contour(req_dia or 1, db); tool_notes += note
    elif op == 'counterbore_mill': tool_dia, note = _resolve_endmill_for_counterbore(req_dia or 1, db); tool_notes += note
    elif op == 'face_mill': tool_dia, note = _resolve_facemill_diameter(req_dia, db); tool_notes += note
    
    db_tool = _query_tool(op, tool_dia, material, db)
    if db_tool is None:
        step['tool_id'] = 'NOT_FOUND'; step['tool_diameter_mm'] = tool_dia
        step['tool_notes'] = f'ADD TO DB: {op} d={tool_dia}mm {material}. ' + tool_notes; return step
    
    mat_params = db_tool['material_params'][_resolve_material(material, db)]
    step.update({'tool_id': db_tool['tool_id'], 'tool_description': db_tool['description'], 'tool_diameter_mm': db_tool['diameter_mm'],
                 'manufacturer': db_tool.get('manufacturer'), 'product_line': db_tool.get('product_line'), 'grade': db_tool.get('grade'),
                 'Vc_mmin': mat_params.get('Vc_mmin'), 'feed_per_rev_mm': mat_params.get('feed_per_rev_mm'), 'fz_mm': mat_params.get('fz_mm'),
                 'tool_notes': (tool_notes + ' ' + mat_params.get('notes', '')).strip()})
    return step


def select_tools(setups_data: Dict, material: str = DEFAULT_MATERIAL, db_path: str = None) -> Dict:
    db = load_database(db_path); result = copy.deepcopy(setups_data)
    result['material'] = material; result['tool_database_version'] = db.get('version', 'unknown')
    for cluster in result.get('clusters', []):
        if cluster.get('feature_type') == 'background': continue
        for step in cluster.get('process_sequence', []): _assign_tool_to_step(step, cluster, material, db)
        for sk in ('process_sequence_turning', 'process_sequence_milling'):
            for step in cluster.get(sk, []): _assign_tool_to_step(step, cluster, material, db)
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python tool_selection.py <setups_json> [output_json]"); sys.exit(1)
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace('.json', '_tools.json')
    with open(input_path) as f: data = json.load(f)
    result = select_tools(data)
    with open(output_path, 'w') as f: json.dump(result, f, indent=2)
    print(f"Saved to: {output_path}")
