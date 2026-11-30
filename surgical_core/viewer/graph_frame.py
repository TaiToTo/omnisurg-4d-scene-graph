"""Build one frame's scene graph from its label map, its depth and its camera.

Each label but the background is a node. The node is placed at its pixels' centroid in camera space,
moved into the frame's point cloud in glTF's frame. It carries the region's size, spread and axes, and
a shape class: tube, sheet or blob. Each ordered pair of nodes gets one spatial edge: the camera axis,
right, left, above, below, front or behind, closest to the direction from the second node to the first.
The pixels on a seam between two labels are left out of every node (`surgical_core.pointcloud`). The
`LabelTable` names and colours the nodes. numpy only.
"""

import numpy as np

from surgical_core.geometry.camera import cam_to_world, world_to_gltf
from surgical_core.geometry.valid import valid_depth_mask
from surgical_core.pointcloud import class_boundary_mask
from surgical_core.viewer.labels import LabelTable
from surgical_core.viewer.provenance import Provenance

# The spatial relations, each a unit axis of the camera with x right, y up in the image and z towards the
# camera. An edge takes the relation whose axis is closest to the direction between its nodes.
RELATIONS: list[tuple[str, np.ndarray]] = [
    ("right", np.array([1, 0, 0])),
    ("left", np.array([-1, 0, 0])),
    ("above", np.array([0, 1, 0])),
    ("below", np.array([0, -1, 0])),
    ("front", np.array([0, 0, 1])),
    ("behind", np.array([0, 0, -1])),
]

# How far the linear share of a region's half-axes must lead the others for a tube, and the solid share for
# a blob; anything else is a sheet. A surface seen from one side has its linear and planar shares close, so a
# tube needs a clear lead.
SHAPE_TUBE_MARGIN = 0.15
SHAPE_BLOB_MARGIN = 0.10

# The percentiles that bound a region's extent and half-axes, so that a few stray depths do not stretch it.
_BBOX_PCTL = (2.0, 98.0)
# The thinnest a side may be, as a share of the longest, so that a flat region keeps a volume.
_THIN_FLOOR = 0.05
# The smallest radius, in the depth's unit.
_RADIUS_MIN = 1e-4
# The largest elongation, which a flat or degenerate region would otherwise exceed without bound.
_ELONGATION_CAP = 50.0
# How many pixels the seam between two labels is grown by before it is left out of the nodes.
_SEAM_DILATE = 1


def _classify_shape(axes_radius: list[float]) -> tuple[str, list[float]]:
    """Return the shape class of a region and its linear, planar and solid shares, from its three half-axes."""
    # The half-axes are percentile widths along axes ordered by variance, so they need not fall in order.
    r0, r1, r2 = sorted((float(v) for v in axes_radius), reverse=True)
    if r0 <= 0:
        return "blob", [0.0, 0.0, 1.0]
    a1d, a2d, a3d = (r0 - r1) / r0, (r1 - r2) / r0, r2 / r0
    if a1d >= a2d and a1d >= a3d and a1d - max(a2d, a3d) >= SHAPE_TUBE_MARGIN:
        cls = "tube"
    elif a3d >= a1d and a3d >= a2d and a3d - max(a1d, a2d) >= SHAPE_BLOB_MARGIN:
        cls = "blob"
    else:
        cls = "sheet"
    return cls, [round(a1d, 3), round(a2d, 3), round(a3d, 3)]


def _class_geometry(depth: np.ndarray, K: np.ndarray, id_map: np.ndarray,
                    table: LabelTable) -> tuple[dict[int, dict], int]:
    """Return each foreground label's geometry in camera space, and the number of pixels it was taken from.

    The pixels are those with valid depth, less the seam between two labels. Each label's entry holds its
    centroid (`pos_cam_raw`, and `pos_cam_flip` with y and z turned to the relations' axes), its pixel
    `count`, its percentile extent `extent_cam`, the radius of a sphere of its volume `radius_m`, its
    `elongation`, its principal axes `axes_cam` (one per row, the largest variance first) and the half
    length along each, `axes_radius`.
    """
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    base = valid_depth_mask(depth)
    valid = base & ~class_boundary_mask(id_map, valid=base, dilate=_SEAM_DILATE)
    valid_count = int(valid.sum())
    z = depth[valid]
    x = (u[valid] - K[0, 2]) * z / K[0, 0]
    y = (v[valid] - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=-1)
    cids = id_map[valid]
    out = {}
    for cid in np.unique(cids):
        if table.is_background(int(cid)):
            continue
        m = cids == cid
        p = pts[m]
        mean = p.mean(axis=0)
        cx, cy, cz = (float(c) for c in mean)
        # Extent: the percentile box's sides.
        lo = np.percentile(p, _BBOX_PCTL[0], axis=0)
        hi = np.percentile(p, _BBOX_PCTL[1], axis=0)
        extent = np.maximum(hi - lo, 0.0)
        # Radius: the sphere of the box's volume, its thin sides raised to a share of the longest.
        emax = float(extent.max())
        eff = np.maximum(extent, _THIN_FLOOR * emax) if emax > 0 else extent
        radius_m = max((3.0 * float(eff.prod()) / (4.0 * np.pi)) ** (1.0 / 3.0), _RADIUS_MIN)
        # Axes: the covariance's eigenvectors, the largest eigenvalue first, with the percentile half length
        # of the points along each.
        if p.shape[0] >= 3:
            w, V = np.linalg.eigh(np.cov(p.T))
            order = np.argsort(w)[::-1]
            axes_cam = V[:, order].T
            proj = (p - mean) @ axes_cam.T
            half = (np.percentile(proj, _BBOX_PCTL[1], axis=0)
                    - np.percentile(proj, _BBOX_PCTL[0], axis=0)) / 2.0
            half = np.maximum(half, _THIN_FLOOR * float(half.max()) if half.max() > 0 else 0.0)
            # The ratio of the two longest half-axes, at least 1: the half-axes need not fall in order.
            elong = (min(max(float(half[0] / half[1]), 1.0), _ELONGATION_CAP)
                     if half[1] > 1e-9 else _ELONGATION_CAP)
        else:
            axes_cam = np.eye(3)
            half = np.full(3, radius_m)
            elong = 1.0
        out[int(cid)] = {
            "pos_cam_raw": [cx, cy, cz],
            "pos_cam_flip": [cx, -cy, -cz],
            "count": int(m.sum()),
            "extent_cam": extent.tolist(),
            "radius_m": radius_m,
            "elongation": elong,
            "axes_cam": axes_cam,
            "axes_radius": half.tolist(),
        }
    return out, valid_count


def depth_rel_by_node(id_map: np.ndarray, depth: np.ndarray) -> dict[int, float]:
    """Return each label's median depth over the median depth of every valid pixel of the frame.

    The ratio cancels the camera moving towards or away from the scene, and the depth's unknown scale, so
    a change in it is the region moving against the rest of the scene. A label with no valid pixel is left
    out, and every label when the frame has no positive median.
    """
    valid = valid_depth_mask(depth)
    scene = float(np.median(depth[valid])) if valid.any() else 0.0
    out: dict[int, float] = {}
    if scene <= 0.0:
        return out
    for cid in np.unique(id_map[id_map > 0]):
        m = (id_map == cid) & valid
        if m.any():
            out[int(cid)] = round(float(np.median(depth[m])) / scene, 6)
    return out


def _camera_to_gltf_pos(pos_cam_raw: list[float], R: np.ndarray, t: np.ndarray,
                        glb_centroid: np.ndarray) -> list[float]:
    """Return a camera-space point in the frame's cloud: in glTF's frame, less the cloud's centroid."""
    gltf = world_to_gltf(cam_to_world(np.asarray(pos_cam_raw, np.float64), R, t))
    return (gltf - np.asarray(glb_centroid, np.float64)).tolist()


def _axes_camera_to_gltf(axes_cam: np.ndarray, R: np.ndarray) -> list[list[float]]:
    """Return camera-space axes, one per row, in glTF's frame, turned right-handed."""
    g = world_to_gltf(np.asarray(axes_cam, np.float64) @ R)
    # The viewer draws an ellipsoid from these axes as a rotation, which a left-handed basis is not.
    if np.linalg.det(g.T) < 0:
        g[2] = -g[2]
    return [[round(c, 6) for c in row] for row in g]


def _dominant_relation(src_pos: list[float], dst_pos: list[float]) -> str | None:
    """Return the relation whose axis is closest to the direction from `dst_pos` to `src_pos`; None at one point."""
    diff = np.asarray(src_pos) - np.asarray(dst_pos)
    n = np.linalg.norm(diff)
    if n < 1e-8:
        return None
    direction = diff / n
    best, best_dot = None, -1.0
    for name, vec in RELATIONS:
        dot = float(np.dot(direction, vec))
        if dot > best_dot:
            best_dot, best = dot, name
    return best


def build_graph_frame(id_map: np.ndarray, depth: np.ndarray, K: np.ndarray, ext: np.ndarray,
                      glb_centroid: np.ndarray, table: LabelTable, provenance: Provenance, track: str) -> dict:
    """Return one frame's scene graph: a node per foreground label, and a spatial edge per ordered pair.

    Args:
        id_map: (H, W) integer labels, 0 for background, on the depth's grid.
        depth: (H, W) depth.
        K: (3, 3) intrinsics.
        ext: (3, 4) world-to-camera extrinsics.
        glb_centroid: (3,) the centroid the frame's cloud was centred on.
        table: names, colours and the background of the labels.
        provenance: where the labels came from.
        track: the track's name.

    Returns:
        `nodes`, `edges`, `track` and `provenance`. A node holds `id`, `label`, `pos`, `color`,
        `vertex_count`, `area_frac`, `depth_rel`, `extent_3d`, `radius_m`, `elongation`, `axes`,
        `axes_radius`, `shape_class` and `shape_dims`. An edge holds `src`, `dst`, `relation` and
        `edge_type` `spatial`, and reads "src is `relation` of dst".

    Raises:
        ValueError: the labels are of another size than the depth, or `K`, `ext` or `glb_centroid` is of
            another shape.
    """
    H, W = depth.shape
    if id_map.shape != (H, W):
        raise ValueError(f"id_map {id_map.shape} must match depth {(H, W)}")
    if K.shape != (3, 3):
        raise ValueError(f"K must be (3,3), got {K.shape}")
    if ext.shape != (3, 4):
        raise ValueError(f"ext must be (3,4), got {ext.shape}")
    if np.asarray(glb_centroid).shape != (3,):
        raise ValueError(f"glb_centroid must be (3,), got {np.asarray(glb_centroid).shape}")

    # The geometry of each label in camera space, and its depth against the scene's.
    R, t = ext[:3, :3], ext[:3, 3]
    geom, valid_count = _class_geometry(depth, K, id_map, table)
    depth_rel = depth_rel_by_node(id_map, depth)

    # One node per label, in rising id, placed in the frame's cloud.
    nodes = []
    rel_pos: dict[int, list[float]] = {}
    for cid, info in sorted(geom.items()):
        shape_class, shape_dims = _classify_shape(info["axes_radius"])
        nodes.append({
            "id": cid,
            "label": table.name(cid),
            "pos": [round(v, 6) for v in _camera_to_gltf_pos(info["pos_cam_raw"], R, t, glb_centroid)],
            "color": table.color(cid),
            "vertex_count": info["count"],
            "area_frac": round(info["count"] / valid_count if valid_count else 0.0, 6),
            "depth_rel": depth_rel.get(cid, 0.0),
            "extent_3d": [round(v, 6) for v in info["extent_cam"]],
            "radius_m": round(info["radius_m"], 6),
            "elongation": round(info["elongation"], 4),
            "axes": _axes_camera_to_gltf(info["axes_cam"], R),
            "axes_radius": [round(v, 6) for v in info["axes_radius"]],
            "shape_class": shape_class,
            "shape_dims": shape_dims,
        })
        rel_pos[cid] = info["pos_cam_flip"]

    # One spatial edge per ordered pair of nodes, unless the two sit at one point.
    ids = [n["id"] for n in nodes]
    edges = []
    for i, s in enumerate(ids):
        for j, d in enumerate(ids):
            if i == j:
                continue
            rel = _dominant_relation(rel_pos[s], rel_pos[d])
            if rel:
                edges.append({"src": s, "dst": d, "relation": rel, "edge_type": "spatial"})
    return {"nodes": nodes, "edges": edges, "track": track, "provenance": provenance.to_dict()}
