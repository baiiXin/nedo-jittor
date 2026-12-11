from collections import defaultdict
from itertools import chain

import jittor as jt
import numpy as np
from scipy import sparse
from trimesh.graph import connected_component_labels

from ..cuda_ops import from_numpy_gpu, to_numpy_gpu


def _pair_tensor(items) -> jt.Var:
    arr = np.asarray(items, dtype=np.int64).reshape(-1, 2)
    return from_numpy_gpu(arr, jt.int64)


def mesh_topology(faces: jt.Var):
    adjacent = defaultdict(list)
    for face_id, (a, b, c) in enumerate(to_numpy_gpu(faces).tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            adjacent[tuple(sorted((first, second)))].append(face_id)
    if any(len(pair) > 2 for pair in adjacent.values()):
        raise ValueError("cloth edges must belong to at most two triangles")
    hinges = [(edge, pair) for edge, pair in adjacent.items() if len(pair) == 2]
    edges = _pair_tensor(sorted(adjacent))
    face_pairs = _pair_tensor([pair for _, pair in hinges])
    shared_edges = _pair_tensor([edge for edge, _ in hinges])
    return edges, face_pairs, shared_edges


def vertex_incidence(elements, vertices):
    if isinstance(elements, np.ndarray):
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), elements.shape[1])
        cols = elements.ravel()
    else:
        counts = np.fromiter(map(len, elements), dtype=np.int64)
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), counts)
        cols = np.fromiter(chain.from_iterable(elements), dtype=np.int64)
    return sparse.csr_matrix(
        (np.ones(len(cols), dtype=bool), (rows, cols)),
        shape=(len(elements), vertices),
    )


def sparse_pair_keys(matrix) -> jt.Var:
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    keys = entries.row.astype(np.int64) * matrix.shape[1] + entries.col.astype(np.int64)
    return from_numpy_gpu(keys, jt.int64)


def contact_filter_keys(faces, edges, vertex_count, rings):
    face_vertices = vertex_incidence(to_numpy_gpu(faces), vertex_count)
    edge_vertices = vertex_incidence(to_numpy_gpu(edges), vertex_count)
    adjacent = edge_vertices.T @ edge_vertices
    near = sparse.eye(vertex_count, dtype=bool, format="csr")
    for _ in range(rings - 1):
        near = near @ adjacent
    vt = near @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    return tuple(sparse_pair_keys(matrix.tocsr()) for matrix in (vt, ee))


def stitch_contact_filter_keys(faces, edges, vertex_count, rings, indices, ratios):
    f = to_numpy_gpu(faces)
    e = to_numpy_gpu(edges)
    s = to_numpy_gpu(indices)
    r = to_numpy_gpu(ratios)
    nv = int(vertex_count)

    endpoint_mask = (r == 0) | (r == 1)
    endpoints = s[endpoint_mask]
    partners = np.where(r[endpoint_mask] == 0, endpoints[:, 1], endpoints[:, 2])
    groups = connected_component_labels(np.column_stack((endpoints[:, 0], partners)), node_count=nv)
    inserted = {}
    for (i, j, k), ratio in zip(s, r):
        if 0 < ratio < 1:
            inserted.setdefault(tuple(sorted((groups[j], groups[k]))), set()).add(groups[i])

    edge_vertices = []
    neighbors = [set() for _ in range(nv)]
    for j, k in e:
        gj, gk = groups[j], groups[k]
        verts = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(verts)
        for v in verts:
            neighbors[v].update(verts - {v})
    face_vertices = []
    for a, b, c in f:
        ga, gb, gc = groups[a], groups[b], groups[c]
        verts = {ga, gb, gc}
        for pair in ((ga, gb), (gb, gc), (gc, ga)):
            verts.update(inserted.get(tuple(sorted(pair)), set()))
        face_vertices.append(verts)
    adjacent = vertex_incidence(neighbors, nv)
    near = sparse.eye(nv, dtype=bool, format="csr")
    for _ in range(int(rings) - 1):
        near = near + near @ adjacent
    fv = vertex_incidence(face_vertices, nv)
    ev = vertex_incidence(edge_vertices, nv)
    vt = near[groups] @ fv.T
    ee = ev @ near @ ev.T
    ee.setdiag(False)
    return sparse_pair_keys(vt), sparse_pair_keys(ee)


def _spread_bits_10(n: np.ndarray) -> np.ndarray:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton_mesh_permutation(rest: jt.Var, faces: jt.Var):
    rest_np = to_numpy_gpu(rest).astype(np.float32)
    faces_np = to_numpy_gpu(faces).astype(np.int64)
    lo = rest_np.min(axis=0)
    span = np.maximum(rest_np.max(axis=0) - lo, 1e-6)
    q = np.clip((rest_np - lo) / span * 1023.0, 0.0, 1023.0).astype(np.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm_np = np.argsort(code, kind="stable").astype(np.int64)
    inv_perm_np = np.empty_like(perm_np)
    inv_perm_np[perm_np] = np.arange(len(perm_np), dtype=np.int64)
    face_order_np = np.argsort(inv_perm_np[faces_np].min(axis=1), kind="stable").astype(np.int64)
    return (
        from_numpy_gpu(perm_np, jt.int64),
        from_numpy_gpu(inv_perm_np, jt.int64),
        from_numpy_gpu(face_order_np, jt.int64),
    )
