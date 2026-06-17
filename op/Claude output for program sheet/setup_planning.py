"""
setup_planning.py
-----------------
Setup planning step.
"""

import json
import sys
import copy
import math
import os
import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    from coord_system import CoordSystem, apply_coord_system
    _COORD_SYSTEM_AVAILABLE = True
except ImportError:
    _COORD_SYSTEM_AVAILABLE = False


# ---------------------------------------------------------------------------
# VMC convention
# ---------------------------------------------------------------------------

VMC_DEFAULT_SPINDLE = np.array([0.0, -1.0, 0.0])
AXIS_PARALLEL_TOL = 1e-3
WCS_CORNER_ORIGIN_FRAC = 0.02
WCS_SEQUENCE = ["G54", "G55", "G56", "G57", "G58", "G59"]


# ---------------------------------------------------------------------------
# Rule sheet loaders
# ---------------------------------------------------------------------------
_RULE_SHEET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_sheets')
_SETUP_RULE_SHEET_PATH = os.path.join(_RULE_SHEET_DIR, '05_setup_planning.json')
_WORKHOLD_RULE_SHEET_PATH = os.path.join(_RULE_SHEET_DIR, '06_workholding.json')


def _load_json_if_exists(path: str) -> Optional[Dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def load_setup_planning_rule_sheet(path: str = None) -> Optional[Dict]:
    return _load_json_if_exists(path or _SETUP_RULE_SHEET_PATH)


def load_workholding_rule_sheet(path: str = None) -> Optional[Dict]:
    return _load_json_if_exists(path or _WORKHOLD_RULE_SHEET_PATH)


def _apply_setup_planning_rules(rules: Dict) -> None:
    global VMC_DEFAULT_SPINDLE, AXIS_PARALLEL_TOL
    global WCS_CORNER_ORIGIN_FRAC, WCS_SEQUENCE
    if not isinstance(rules, dict): return
    vmc = rules.get('vmc_convention') or {}
    if 'default_spindle_direction_cad' in vmc:
        try: VMC_DEFAULT_SPINDLE = np.array(vmc['default_spindle_direction_cad'], dtype=float)
        except: pass
    if 'axis_parallel_tolerance' in rules:
        try: AXIS_PARALLEL_TOL = float(rules['axis_parallel_tolerance'])
        except: pass
    wcs = rules.get('wcs') or {}
    seq = wcs.get('sequence')
    if isinstance(seq, list) and seq: WCS_SEQUENCE = [str(x) for x in seq]
    corner = rules.get('wcs_origin_corner_heuristic') or {}
    if 'fraction_of_dimension' in corner:
        try: WCS_CORNER_ORIGIN_FRAC = float(corner['fraction_of_dimension'])
        except: pass


_SETUP_RULES = load_setup_planning_rule_sheet()
_WORKHOLD_RULES = load_workholding_rule_sheet()
if _SETUP_RULES is not None:
    _apply_setup_planning_rules(_SETUP_RULES)


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-10 else v


def _are_same_direction(v1: np.ndarray, v2: np.ndarray, tol: float = AXIS_PARALLEL_TOL) -> bool:
    u1 = _unit(v1); u2 = _unit(v2)
    return (np.dot(u1, u2) > 1.0 - tol and np.linalg.norm(np.cross(u1, u2)) < tol)


def _is_principal(v: np.ndarray, tol: float = AXIS_PARALLEL_TOL) -> bool:
    u = _unit(v)
    for ax in [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]:
        if np.linalg.norm(u - np.array(ax, dtype=float)) < tol: return True
    return False


def _axis_label(spindle_dir: np.ndarray) -> str:
    u = _unit(spindle_dir)
    labels = {
        ( 0,  1,  0): '+Y approach (top — default VMC position)',
        ( 0, -1,  0): '-Y approach (bottom — part flipped upside down)',
        ( 1,  0,  0): '+X approach (right side face)',
        (-1,  0,  0): '-X approach (left side face)',
        ( 0,  0,  1): '+Z approach (front face)',
        ( 0,  0, -1): '-Z approach (rear face)',
    }
    for vec, label in labels.items():
        if np.linalg.norm(u - np.array(vec, dtype=float)) < AXIS_PARALLEL_TOL: return label
    return f'angled approach {[round(float(x),3) for x in u]}'


def _rotation_from_default(feature_axis: np.ndarray) -> Dict:
    fa = _unit(feature_axis)
    target = np.array([0.0, -1.0, 0.0])
    dot   = float(np.clip(np.dot(fa, target), -1.0, 1.0))
    angle = math.degrees(math.acos(dot))
    cross = np.cross(fa, target)
    cross_norm = np.linalg.norm(cross)
    if cross_norm < 1e-6:
        rot_axis = np.array([1.0, 0.0, 0.0])
        rot_axis_label = 'no rotation needed' if angle < 1 else '180° flip'
    else:
        rot_axis = cross / cross_norm
        if   abs(rot_axis[0]) > 0.9: rot_axis_label = '+X axis (A-axis tilt)' if rot_axis[0] > 0 else '-X axis (A-axis tilt)'
        elif abs(rot_axis[1]) > 0.9: rot_axis_label = '+Y axis (C-axis rotation)' if rot_axis[1] > 0 else '-Y axis (C-axis rotation)'
        elif abs(rot_axis[2]) > 0.9: rot_axis_label = '+Z axis (B-axis tilt)' if rot_axis[2] > 0 else '-Z axis (B-axis tilt)'
        else: rot_axis_label = f'compound axis [{round(float(rot_axis[0]),3)}, {round(float(rot_axis[1]),3)}, {round(float(rot_axis[2]),3)}]'
    return {'angle_deg': round(angle, 2), 'rotation_axis': [round(float(x), 4) for x in rot_axis], 'rotation_axis_label': rot_axis_label}


def _build_description(setup_type: str, axis_label: str, rotation: Optional[Dict]) -> Tuple[str, str]:
    if setup_type == 'principal':
        if 'top' in axis_label or '+Y' in axis_label:
            desc = 'Standard top-face setup. Clamp part with top face accessible.'
            fixture = 'Standard vise or fixture plate.'
        elif 'bottom' in axis_label or '-Y' in axis_label:
            desc = 'Flipped setup — part inverted. Clamp on previously machined top features.'
            fixture = 'Step-jaw vise or fixture plate.'
        else:
            desc = f'Setup for {axis_label}.'; fixture = 'Standard vise or angle plate.'
    else:
        angle = rotation['angle_deg'] if rotation else '?'
        ax    = rotation['rotation_axis_label'] if rotation else '?'
        desc  = f'Angled setup. Tilt part {angle}° around {ax}.'
        fixture = f'Sine plate or angled fixture set to {angle}°.'
    return desc, fixture


def _build_workholding(spindle_dir: np.ndarray, setup_type: str, rotation: Optional[Dict], bbox: Dict, setup_index: int) -> Dict:
    sd = _unit(spindle_dir)
    x_dim = y_dim = z_dim = None
    if bbox:
        xmin, xmax = bbox.get('xmin'), bbox.get('xmax')
        ymin, ymax = bbox.get('ymin'), bbox.get('ymax')
        zmin, zmax = bbox.get('zmin'), bbox.get('zmax')
        if xmin is not None and xmax is not None: x_dim = round(float(xmax - xmin), 2)
        if ymin is not None and ymax is not None: y_dim = round(float(ymax - ymin), 2)
        if zmin is not None and zmax is not None: z_dim = round(float(zmax - zmin), 2)
    
    datum_from_setup = setup_index - 1 if setup_index > 1 else None
    
    if setup_type == 'angled' and rotation is not None:
        return {
            'type': 'sine_plate', 'clamp_faces': ['+X', '-X'], 'rest_face': '-Y',
            'clearance_faces': ['+Y'], 'jaw_opening_mm': x_dim, 'datum_from_setup': datum_from_setup,
            'notes': f"Sine plate set to {rotation['angle_deg']}° around {rotation['rotation_axis_label']}."
        }

    if abs(sd[1]) > 0.9:
        if sd[1] > 0: # +Y
            return {
                'type': 'vise' if setup_index == 1 else 'fixture_plate',
                'clamp_faces': ['+X', '-X'], 'rest_face': '-Y', 'clearance_faces': ['+Y'],
                'jaw_opening_mm': x_dim, 'datum_from_setup': datum_from_setup,
                'notes': 'Standard vise, jaws on ±X faces.'
            }
        else: # -Y
            return {
                'type': 'step_jaw_vise', 'clamp_faces': ['+X', '-X'], 'rest_face': '+Y',
                'clearance_faces': ['-Y'], 'jaw_opening_mm': x_dim, 'datum_from_setup': datum_from_setup,
                'notes': 'Part flipped — use step jaws to clear top features.'
            }
    
    return {'type': 'custom_fixture', 'clamp_faces': [], 'rest_face': None, 'clearance_faces': [], 'jaw_opening_mm': None, 'datum_from_setup': datum_from_setup, 'notes': 'Custom fixture required.'}


def _compute_wcs_origin(spindle_dir: np.ndarray, bbox: Dict) -> Dict:
    if not bbox: return {'x_mm': None, 'y_mm': None, 'z_mm': None, 'origin_x': 'CENTER', 'origin_y': 'CENTER', 'origin_z': 'TOP', 'note': 'No bbox.'}
    xmin = float(bbox.get('xmin', 0)); xmax = float(bbox.get('xmax', 0))
    ymin = float(bbox.get('ymin', 0)); ymax = float(bbox.get('ymax', 0))
    zmin = float(bbox.get('zmin', 0)); zmax = float(bbox.get('zmax', 0))
    sd = _unit(spindle_dir)
    if abs(sd[1]) > 0.9:
        z_coord = ymax if sd[1] > 0 else ymin
        x_coord = (xmin + xmax) / 2; y_coord = (zmin + zmax) / 2
        return {'x_mm': round(x_coord, 4), 'y_mm': round(y_coord, 4), 'z_mm': round(z_coord, 4), 'origin_x': 'CENTER', 'origin_y': 'CENTER', 'origin_z': 'TOP', 'note': f"Probe {'top' if sd[1]>0 else 'bottom'} face for Z0."}
    return {'x_mm': None, 'y_mm': None, 'z_mm': None, 'origin_x': 'CENTER', 'origin_y': 'CENTER', 'origin_z': 'TOP', 'note': 'Set zero at part centre.'}


def _compute_stock(setups: List[Dict], setup_index: int) -> Dict:
    if setup_index == 0: return {'type': 'raw_billet', 'source_setup_id': None, 'remaining_faces': ['+X','-X','+Y','-Y','+Z','-Z'], 'machined_faces': []}
    machined = []
    for s in setups[:setup_index]:
        for face in s.get('workholding', {}).get('clearance_faces', []):
            if face not in machined: machined.append(face)
    remaining = [f for f in ['+X','-X','+Y','-Y','+Z','-Z'] if f not in machined]
    return {'type': 'previous_setup', 'source_setup_id': setups[setup_index - 1]['setup_id'], 'remaining_faces': remaining, 'machined_faces': machined}


def plan_setups(processes_data: Dict, coord_sys: 'CoordSystem' = None) -> Dict:
    result = copy.deepcopy(processes_data)
    clusters = result['clusters']
    machinable = [c for c in clusters if c.get('feature_type') not in ('background',) and c.get('machine_type') not in ('none',) and c.get('feature_axis') is not None]
    no_axis = [c for c in clusters if c.get('feature_type') not in ('background',) and c.get('machine_type') not in ('none',) and c.get('feature_axis') is None]

    axis_groups = []
    for c in machinable:
        ax = np.array(c['feature_axis'], dtype=float); ax_unit = _unit(ax)
        placed = False
        for group in axis_groups:
            if _are_same_direction(ax_unit, group['rep_axis']):
                group['clusters'].append(c); placed = True; break
        if not placed: axis_groups.append({'rep_axis': ax_unit, 'clusters': [c]})

    axis_groups.sort(key=lambda g: (0 if _is_principal(g['rep_axis']) else 1, -len(g['clusters'])))
    setups = []; setup_id = 1
    for group in axis_groups:
        rep_ax = group['rep_axis']; group_clust = group['clusters']
        is_p = _is_principal(rep_ax); spindle_dir = _unit(-rep_ax)
        rotation = _rotation_from_default(rep_ax) if not is_p else None
        setup_type = 'principal' if is_p else 'angled'
        ax_label = _axis_label(spindle_dir)
        description, fixture = _build_description(setup_type, ax_label, rotation)
        
        machining_sequence = [{'cluster_id': c['cluster_id'], 'feature_type': c['feature_type'], 'operations': [s['operation'] for s in c.get('process_sequence', [])]} for c in sorted(group_clust, key=lambda c: len(c.get('process_sequence', [])))]
        
        wcs_origin = _compute_wcs_origin(spindle_dir, result.get('bounding_box', {}))
        
        setup = {
            'setup_id': setup_id, 'setup_type': setup_type, 'spindle_direction': [round(float(x), 4) for x in spindle_dir],
            'feature_axis': [round(float(x), 4) for x in rep_ax], 'axis_label': ax_label, 'description': description, 'fixture_note': fixture,
            'rotation_from_default': rotation, 'wcs': WCS_SEQUENCE[min(setup_id-1, 5)], 'wcs_origin_mm': wcs_origin,
            'cluster_ids': sorted(c['cluster_id'] for c in group_clust), 'operation_count': sum(len(c.get('process_sequence', [])) for c in group_clust),
            'machining_sequence': machining_sequence, 'workholding': _build_workholding(spindle_dir, setup_type, rotation, result.get('bounding_box', {}), setup_id)
        }
        setups.append(setup); setup_id += 1

    if no_axis and setups:
        primary = max(setups, key=lambda s: s['operation_count'])
        for c in no_axis:
            primary['cluster_ids'].append(c['cluster_id'])
            primary['machining_sequence'].append({'cluster_id': c['cluster_id'], 'feature_type': c['feature_type'], 'operations': [s['operation'] for s in c.get('process_sequence', [])]})

    for i, s in enumerate(setups): s['stock'] = _compute_stock(setups, i)
    result['setups'] = setups; result['setup_count'] = len(setups)
    if coord_sys is not None and _COORD_SYSTEM_AVAILABLE: result = apply_coord_system(result, coord_sys)
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python setup_planning.py <processes_json> [output_json]"); sys.exit(1)
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace('.json', '_setups.json')
    with open(input_path) as f: data = json.load(f)
    result = plan_setups(data)
    with open(output_path, 'w') as f: json.dump(result, f, indent=2)
    print(f"Saved to: {output_path}")
