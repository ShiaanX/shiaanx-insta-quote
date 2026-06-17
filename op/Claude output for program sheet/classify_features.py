"""
classify_features.py
--------------------
Feature classification step.
"""

import copy
import json
import sys
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import numpy as np
    from scipy.sparse import csr_matrix
    _ML_DEPS_AVAILABLE = True
except ImportError:
    _ML_DEPS_AVAILABLE = False


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

LARGE_BORE_RADIUS_MM = 10.0
SINGLE_FACE_THROUGH_HOLE_DDR_MAX = 0.5
POCKET_MAX_AREA_MM2 = 500.0
POCKET_MAX_PERP_WALLS = 8
DRILL_MAX_RADIUS_MM = 8.0


# ---------------------------------------------------------------------------
# Rule sheet loader
# ---------------------------------------------------------------------------
_RULE_SHEET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rule_sheets')
_CLASSIFY_RULE_SHEET_PATH = os.path.join(_RULE_SHEET_DIR, '01_feature_classification.json')


def load_feature_classification_rule_sheet(path: str = None) -> Dict:
    p = path or _CLASSIFY_RULE_SHEET_PATH
    if not os.path.exists(p):
        return {}
    try:
        with open(p, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _apply_feature_classification_rules(rules: Dict) -> None:
    global LARGE_BORE_RADIUS_MM
    global SINGLE_FACE_THROUGH_HOLE_DDR_MAX
    global POCKET_MAX_AREA_MM2
    global DRILL_MAX_RADIUS_MM
    global POCKET_MAX_PERP_WALLS

    thresholds = (rules.get('thresholds_mm') or {}) if isinstance(rules, dict) else {}

    def _get_value(key: str):
        v = thresholds.get(key)
        if isinstance(v, dict) and 'value' in v:
            return v['value']
        return None

    v = _get_value('large_bore_radius_mm')
    if v is not None: LARGE_BORE_RADIUS_MM = float(v)

    v = _get_value('single_face_through_hole_ddr_max')
    if v is not None: SINGLE_FACE_THROUGH_HOLE_DDR_MAX = float(v)

    v = _get_value('pocket_max_area_mm2')
    if v is not None: POCKET_MAX_AREA_MM2 = float(v)

    v = _get_value('drill_max_radius_mm')
    if v is not None: DRILL_MAX_RADIUS_MM = float(v)

    v = _get_value('pocket_max_perp_walls')
    if v is not None: POCKET_MAX_PERP_WALLS = int(v)


_classify_rules = load_feature_classification_rule_sheet()
if _classify_rules:
    _apply_feature_classification_rules(_classify_rules)


# ---------------------------------------------------------------------------
# Core classification function
# ---------------------------------------------------------------------------

def classify_cluster(cluster: Dict) -> Tuple[str, str]:
    seed_type       = cluster.get('seed_type', 'unknown')
    radii           = cluster.get('radii', [])
    depth           = cluster.get('depth')
    face_count      = cluster.get('face_count', 0)
    is_principal    = cluster.get('is_principal_axis')

    if seed_type == 'background':
        return 'background', 'high'

    if seed_type in ('plane', 'plane_feature'):
        has_perp   = cluster.get('has_perpendicular_walls', False)
        perp_count = cluster.get('perp_wall_count', 0)
        face_area  = cluster.get('face_area')

        if (has_perp
                and perp_count >= 2
                and perp_count <= POCKET_MAX_PERP_WALLS
                and face_area is not None
                and face_area < POCKET_MAX_AREA_MM2):
            if is_principal is False:
                return 'pocket_angled', 'medium'
            confidence = 'high' if perp_count >= 3 else 'medium'
            return 'pocket', confidence

        return 'planar_face', 'high'

    if seed_type == 'slot':
        feature_type = 'slot_angled' if is_principal is False else 'slot'
        return feature_type, 'high'

    if seed_type == 'boss':
        feature_type = 'boss'
        if is_principal is False:
            feature_type = 'boss_angled'
        return feature_type, 'high'

    if seed_type == 'bore':
        if cluster.get('is_tapped'):
            feature_type = 'tapped_hole_angled' if is_principal is False else 'tapped_hole'
            return feature_type, 'high'

        feature_type = None
        confidence   = 'high'

        if len(radii) >= 2:
            max_radius = max(radii)
            min_radius = min(radii)
            if max_radius >= LARGE_BORE_RADIUS_MM:
                feature_type = 'large_bore'
            elif min_radius >= DRILL_MAX_RADIUS_MM:
                feature_type = 'large_bore'
            else:
                feature_type = 'counterbore'
            confidence = 'high'

        elif len(radii) == 1:
            radius = radii[0]
            if radius >= LARGE_BORE_RADIUS_MM:
                feature_type = 'large_bore'
                confidence   = 'high'
            elif face_count >= 2:
                feature_type = 'through_hole'
                confidence   = 'high'
            else:
                if depth is not None and radius > 0:
                    ddr = depth / (2.0 * radius)
                else:
                    ddr = None

                if ddr is not None and ddr <= SINGLE_FACE_THROUGH_HOLE_DDR_MAX:
                    feature_type = 'through_hole'
                    confidence   = 'medium'
                else:
                    feature_type = 'blind_hole'
                    confidence   = 'low'

        else:
            feature_type = 'unknown_bore'
            confidence   = 'low'

        if is_principal is False and feature_type != 'unknown_bore':
            feature_type = feature_type + '_angled'

        return feature_type, confidence

    return 'unknown', 'low'


def classify_clusters(clustered_data: Dict, mode: str = 'rule', features_data: Optional[Dict] = None) -> Dict:
    result = copy.deepcopy(clustered_data)
    for cluster in result['clusters']:
        feature_type, confidence = classify_cluster(cluster)
        cluster['feature_type'] = feature_type
        cluster['confidence']   = confidence
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Classify clustered features.')
    parser.add_argument('input',  help='*_clustered.json')
    parser.add_argument('output', nargs='?', help='Output JSON path')
    args = parser.parse_args()

    input_path  = args.input
    output_path = args.output or (str(Path(input_path).with_suffix('')) + '_classified.json')

    with open(input_path) as f:
        data = json.load(f)

    classified = classify_clusters(data)
    with open(output_path, 'w') as f:
        json.dump(classified, f, indent=2)
    print(f"Saved to: {output_path}")
