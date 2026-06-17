"""
coord_system.py
---------------
Coordinate system definition and transformation.
"""

import json
import sys
import copy
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Rotation matrices for each supported CAD up-axis
# ---------------------------------------------------------------------------
#
# Machine convention used throughout this pipeline:
#   +Y = up (spindle axis, tool approaches from +Y, cuts in -Y direction)
#   +X = right
#   +Z = toward operator (front)
#
# Each matrix R satisfies: machine_vector = R @ cad_vector

_ROTATION_MATRICES = {
    '+Y': np.eye(3),           # No rotation — CAD Y is already machine Y
    '-Y': np.array([           # Flip Y (upside-down CAD)
        [ 1,  0,  0],
        [ 0, -1,  0],
        [ 0,  0, -1],
    ], dtype=float),
    '+Z': np.array([           # CAD Z → Machine Y (rotate -90° around X)
        [ 1,  0,  0],
        [ 0,  0,  1],
        [ 0, -1,  0],
    ], dtype=float),
    '-Z': np.array([           # CAD -Z → Machine Y (rotate +90° around X)
        [ 1,  0,  0],
        [ 0,  0, -1],
        [ 0,  1,  0],
    ], dtype=float),
    '+X': np.array([           # CAD X → Machine Y (rotate +90° around Z)
        [ 0, -1,  0],
        [ 1,  0,  0],
        [ 0,  0,  1],
    ], dtype=float),
    '-X': np.array([           # CAD -X → Machine Y
        [ 0,  1,  0],
        [-1,  0,  0],
        [ 0,  0,  1],
    ], dtype=float),
}


class CoordSystem:
    """
    Encapsulates the coordinate transformation between CAD space and
    machine (G54) space for a single part setup session.
    """

    def __init__(self,
                 rotation: np.ndarray,
                 work_zero_cad: np.ndarray,
                 cad_up_axis: str,
                 work_zero_convention: str,
                 bounding_box: Dict):
        self.R                    = rotation
        self.work_zero_cad        = work_zero_cad
        self.cad_up_axis          = cad_up_axis
        self.work_zero_convention = work_zero_convention
        self.bounding_box         = bounding_box

    @classmethod
    def from_features(cls,
                      features_data: Dict,
                      cad_up_axis: str = '+Y',
                      work_zero: str = 'top_face_centre',
                      work_zero_manual: Optional[List[float]] = None
                      ) -> 'CoordSystem':
        if cad_up_axis not in _ROTATION_MATRICES:
            raise ValueError(f"cad_up_axis must be one of {list(_ROTATION_MATRICES)}")

        R  = _ROTATION_MATRICES[cad_up_axis]
        bb = features_data.get('bounding_box', {})

        xmin = bb.get('xmin', 0.0)
        xmax = bb.get('xmax', 0.0)
        ymin = bb.get('ymin', 0.0)
        ymax = bb.get('ymax', 0.0)
        zmin = bb.get('zmin', 0.0)
        zmax = bb.get('zmax', 0.0)

        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        cz = (zmin + zmax) / 2.0

        if work_zero == 'top_face_centre':
            up = cad_up_axis
            if   up in ('+Y',):  wz = np.array([cx, ymax, cz])
            elif up in ('-Y',):  wz = np.array([cx, ymin, cz])
            elif up in ('+Z',):  wz = np.array([cx, cy,   zmax])
            elif up in ('-Z',):  wz = np.array([cx, cy,   zmin])
            elif up in ('+X',):  wz = np.array([xmax, cy, cz])
            elif up in ('-X',):  wz = np.array([xmin, cy, cz])
            else:                wz = np.array([cx, ymax, cz])

        elif work_zero == 'bottom_face_centre':
            up = cad_up_axis
            if   up in ('+Y',):  wz = np.array([cx, ymin, cz])
            elif up in ('-Y',):  wz = np.array([cx, ymax, cz])
            elif up in ('+Z',):  wz = np.array([cx, cy,   zmin])
            elif up in ('-Z',):  wz = np.array([cx, cy,   zmax])
            elif up in ('+X',):  wz = np.array([xmin, cy, cz])
            elif up in ('-X',):  wz = np.array([xmax, cy, cz])
            else:                wz = np.array([cx, ymin, cz])

        elif work_zero == 'origin':
            wz = np.zeros(3)

        elif work_zero == 'manual':
            if work_zero_manual is None:
                raise ValueError("work_zero='manual' requires work_zero_manual=[x,y,z]")
            wz = np.array(work_zero_manual, dtype=float)

        else:
            wz = np.array([cx, ymax, cz]) # default

        return cls(R, wz, cad_up_axis, work_zero, bb)

    def to_machine(self, cad_point: Union[List, np.ndarray]) -> np.ndarray:
        p = np.array(cad_point, dtype=float)
        return self.R @ (p - self.work_zero_cad)

    def axis_to_machine(self, cad_axis: Union[List, np.ndarray]) -> np.ndarray:
        v = np.array(cad_axis, dtype=float)
        result = self.R @ v
        norm = np.linalg.norm(result)
        return result / norm if norm > 1e-10 else result

    def to_dict(self) -> Dict:
        wz = self.work_zero_cad
        return {
            'cad_up_axis'          : self.cad_up_axis,
            'work_zero_convention' : self.work_zero_convention,
            'work_zero_cad'        : [round(float(x), 6) for x in wz],
            'rotation_matrix'      : [[round(float(v), 6) for v in row]
                                       for row in self.R],
            'is_identity_rotation' : bool(np.allclose(self.R, np.eye(3))),
        }

def apply_coord_system(data: Dict, cs: CoordSystem) -> Dict:
    result = copy.deepcopy(data)
    result['coord_system'] = cs.to_dict()

    for c in result.get('clusters', []):
        cad_ax = c.get('feature_axis')
        if cad_ax is not None:
            machine_ax = cs.axis_to_machine(cad_ax)
            c['feature_axis_machine'] = [round(float(x), 6) for x in machine_ax]

    for s in result.get('setups', []):
        sd = s.get('spindle_direction')
        if sd is not None:
            machine_sd = cs.axis_to_machine(sd)
            s['spindle_direction_machine'] = [round(float(x), 6) for x in machine_sd]

    return result

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python coord_system.py <features_json> [output_json]")
        sys.exit(1)

    input_path  = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else input_path.replace('.json', '_coordsys.json')

    with open(input_path) as f:
        data = json.load(f)

    cs = CoordSystem.from_features(data)
    result = apply_coord_system(data, cs)
    
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Saved to: {output_path}")
