"""
feature_graph.py
----------------
Builds a NetworkX graph of faces from the PythonOCC JSON output.
"""

import networkx as nx

def build_face_graph(json_data):
    """
    Build and return a NetworkX Graph from the PythonOCC feature JSON.
    """
    faces      = json_data['faces']['faces']
    adjacency  = json_data['face_adjacency']

    G = nx.Graph()

    for i, face in enumerate(faces):
        G.add_node(i, **face)

    for face_idx_str, neighbours in adjacency.items():
        face_idx = int(face_idx_str)
        for neighbour_idx in neighbours:
            G.add_edge(face_idx, neighbour_idx)

    return G

def graph_summary(G):
    """
    Print a readable summary of the face graph.
    """
    cylinders = [n for n, d in G.nodes(data=True) if d['surface_type'] == 'Cylinder']
    planes    = [n for n, d in G.nodes(data=True) if d['surface_type'] == 'Plane']

    print(f"Face graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"  Cylinder faces : {len(cylinders)}  {cylinders}")
    print(f"  Plane faces    : {len(planes)}  {planes}")
    print()

    print("Adjacency list:")
    for node in sorted(G.nodes()):
        neighbours = sorted(G.neighbors(node))
        stype = G.nodes[node]['surface_type']
        orient = G.nodes[node]['orientation']
        print(f"  Face {node:3d} [{stype:8s} / {orient:8s}] -> {neighbours}")
