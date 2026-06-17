"""
cluster_features.py
-------------------
Feature clustering pipeline.
"""

import json
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import networkx as nx

from feature_graph import build_face_graph, graph_summary
from geometry_utils import (
    axes_are_collinear,
    cone_axis_collinear_with_cylinder,
    torus_is_bridge,
    plane_closes_cylinder,
    planes_are_parallel,
    get_feature_axis,
    get_feature_depth,
    get_radii_sorted,
    is_principal_axis,
    to_vec,
)

# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def _dot(a, b): return sum(x * y for x, y in zip(a, b))
def _norm(v): return _dot(v, v) ** 0.5
def _vec(v):
    if isinstance(v, dict): return [float(v.get('x', 0)), float(v.get('y', 0)), float(v.get('z', 0))]
    return [float(x) for x in v]

def _axes_parallel(axis1, axis2, tol=1e-4):
    a = _vec(axis1); b = _vec(axis2)
    na = _norm(a); nb = _norm(b)
    if na < 1e-10 or nb < 1e-10: return False
    cos_a = abs(_dot(a, b)) / (na * nb)
    return abs(cos_a - 1.0) < tol

@dataclass
class ClusteringConfig:
    axis_collinear_distance_tol: float = 0.01
    axis_direction_tol: float = 1e-4
    plane_axis_direction_tol: float = 1e-3
    plane_position_tol: float = 1.0
    plane_parallel_tol: float = 1e-4
    large_face_area_threshold: float = 1000.0
    min_plane_seed_area: float = 5.0


# ---------------------------------------------------------------------------
# Core Logic
# ---------------------------------------------------------------------------

def find_seeds(G: nx.Graph, config: ClusteringConfig) -> List[Dict]:
    seeds = []
    for node, data in G.nodes(data=True):
        if data['surface_type'] != 'Cylinder': continue
        if data['orientation'] != 'Reversed': continue
        already = False
        for ex in seeds:
            if ex['seed_type'] == 'bore' and axes_are_collinear(ex['geometry']['cylinder'], data['cylinder'], config.axis_direction_tol, config.axis_collinear_distance_tol):
                already = True; break
        if not already: seeds.append({'seed_face_index': node, 'seed_type': 'bore', 'geometry': data})

    for node, data in G.nodes(data=True):
        if data['surface_type'] != 'Cylinder' or data['orientation'] != 'Forward': continue
        already = False
        for ex in seeds:
            if ex['seed_type'] in ('bore', 'boss') and axes_are_collinear(ex['geometry']['cylinder'], data['cylinder'], config.axis_direction_tol, config.axis_collinear_distance_tol):
                already = True; break
        if not already: seeds.append({'seed_face_index': node, 'seed_type': 'boss', 'geometry': data})

    for node, data in G.nodes(data=True):
        if data['surface_type'] != 'Plane' or data['area'] < config.min_plane_seed_area: continue
        if any(nb in {s['seed_face_index'] for s in seeds} for nb in G.neighbors(node)): continue
        already = False
        for ex in seeds:
            if ex['seed_type'] == 'plane' and planes_are_parallel(ex['geometry'], data, config.plane_parallel_tol):
                already = True; break
        if not already: seeds.append({'seed_face_index': node, 'seed_type': 'plane', 'geometry': data})
    return seeds


def grow_cluster(G: nx.Graph, seed: Dict, config: ClusteringConfig) -> List[int]:
    s_idx = seed['seed_face_index']; s_data = seed['geometry']
    cluster = {s_idx}; q = [s_idx]
    while q:
        curr = q.pop(0)
        for nb in G.neighbors(curr):
            if nb in cluster: continue
            nb_data = G.nodes[nb]; added = False
            if s_data['surface_type'] == 'Cylinder':
                if nb_data['surface_type'] == 'Cylinder' and axes_are_collinear(s_data['cylinder'], nb_data['cylinder'], config.axis_direction_tol, config.axis_collinear_distance_tol):
                    cluster.add(nb); q.append(nb); added = True
                if not added and nb_data['surface_type'] == 'Plane' and plane_closes_cylinder(nb_data, s_data, config.plane_axis_direction_tol, config.plane_position_tol):
                    cluster.add(nb); q.append(nb); added = True
                if not added and nb_data['surface_type'] == 'Cone' and cone_axis_collinear_with_cylinder(nb_data, s_data, config.axis_direction_tol, config.axis_collinear_distance_tol):
                    cluster.add(nb); q.append(nb); added = True
            elif s_data['surface_type'] == 'Plane' and nb_data['surface_type'] == 'Plane' and planes_are_parallel(s_data, nb_data, config.plane_parallel_tol):
                cluster.add(nb); q.append(nb); added = True
            if not added and nb_data['surface_type'] == 'Torus' and torus_is_bridge(nb, cluster, G):
                cluster.add(nb); q.append(nb)
    return sorted(cluster)


def resolve_overlaps(seed_clusters: List[Dict], all_face_indices: List[int], G: nx.Graph) -> List[Dict]:
    claim_map = {idx: [] for idx in all_face_indices}
    for cid, c in enumerate(seed_clusters):
        for fidx in c['face_indices']: claim_map[fidx].append(cid)
    for fidx, claimants in claim_map.items():
        if len(claimants) <= 1: continue
        best_cid = None; best_dist = float('inf')
        for cid in claimants:
            s_idx = seed_clusters[cid]['seed_face_index']
            try: d = nx.shortest_path_length(G, source=fidx, target=s_idx)
            except: d = float('inf')
            if d < best_dist: best_dist = d; best_cid = cid
        for cid in claimants:
            if cid != best_cid and fidx in seed_clusters[cid]['face_indices']: seed_clusters[cid]['face_indices'].remove(fidx)
    claimed = set(); [claimed.update(c['face_indices']) for c in seed_clusters]
    unclaimed = [i for i in all_face_indices if i not in claimed]
    if unclaimed: seed_clusters.append({'cluster_id': len(seed_clusters), 'seed_face_index': None, 'seed_type': 'background', 'face_indices': sorted(unclaimed), 'feature_axis': None, 'depth': None, 'radii': [], 'is_principal_axis': None, 'face_count': len(unclaimed)})
    return seed_clusters

def cluster_features(json_data: Dict, config: Optional[ClusteringConfig] = None, verbose: bool = False) -> List[Dict]:
    if config is None: config = ClusteringConfig()
    faces = json_data['faces']['faces']; all_idx = list(range(len(faces)))
    G = build_face_graph(json_data); seeds = find_seeds(G, config)
    raw = []
    for cid, s in enumerate(seeds):
        f_idx = grow_cluster(G, s, config); c_faces = [faces[i] for i in f_idx]; ax = get_feature_axis(c_faces)
        raw.append({'cluster_id': cid, 'seed_face_index': s['seed_face_index'], 'seed_type': s['seed_type'], 'face_indices': f_idx, 'face_count': len(f_idx), 'feature_axis': ax, 'depth': get_feature_depth(c_faces), 'radii': get_radii_sorted(c_faces), 'is_principal_axis': is_principal_axis(ax) if ax else None})
    clusters = resolve_overlaps(raw, all_idx, G)
    for i, c in enumerate(clusters): c['cluster_id'] = i
    return clusters

def save_clusters(clusters: List[Dict], output_path: str, source_data: Dict = None):
    out = {'clusters': clusters}
    if source_data:
        for k in ['file', 'bounding_box', 'mass_properties', 'surface_area', 'topology_counts']:
            if k in source_data: out[k] = source_data[k]
    with open(output_path, 'w') as f: json.dump(out, f, indent=2)
    print(f"Clusters saved to: {output_path}")

if __name__ == '__main__':
    if len(sys.argv) < 2: print("Usage: python cluster_features.py <features_json>"); sys.exit(1)
    input_path = sys.argv[1]; out_path = sys.argv[2] if len(sys.argv)>2 else input_path.replace('.json', '_clustered.json')
    with open(input_path) as f: data = json.load(f)
    clusters = cluster_features(data, verbose=True)
    save_clusters(clusters, out_path, source_data=data)
