"""Fold one track's per-frame scene graphs into its graph through time.

A node keeps its id across the frames of a track, so each id becomes one node of the graph through
time. The node holds the frames it is present on, its series of area, shape, position, axis angle and
relative depth, each as `[frame, value]` pairs, and a summary of them. Each relation, an edge's ends,
type and word, holds the frames it holds on and the runs of consecutive frames among them. The
timeline of phases, actions and tools stays empty: no track the export stage writes has one. The graph
is checked against itself before it is returned.
"""

import math
from collections import Counter
from dataclasses import dataclass, field

# The node positions' frame: glTF's, less each frame's cloud centroid, so positions of two frames are in
# two frames of reference.
COORDS = "recentered_gltf"

# A node's axis turns only when its first axis is defined and steady: the median ratio of its two longest
# half-axes reaches ROT_MIN_ELONGATION, and the axis moves at most ROT_MAX_STEP_DEG per frame on average.
ROT_MIN_ELONGATION = 2.0
ROT_MAX_STEP_DEG = 12.0

# A node's relative depth moves only over at least MOTION_MIN_FRAMES frames, with a rank correlation with
# time of at least MOTION_MONOTONE_RHO in size and a net change of at least MOTION_MIN_NET.
MOTION_MIN_FRAMES = 5
MOTION_MONOTONE_RHO = 0.7
MOTION_MIN_NET = 0.05


def _runs(frames: list[int], frame_pos: dict[int, int]) -> list[tuple[int, int]]:
    """Return the runs of frames consecutive in the track's frames, as `(first, last)`."""
    runs, current = [], []
    for frame in frames:
        if current and frame_pos[frame] == frame_pos[current[-1]] + 1:
            current.append(frame)
        else:
            if current:
                runs.append((current[0], current[-1]))
            current = [frame]
    if current:
        runs.append((current[0], current[-1]))
    return runs


def _series_stats(values: list[float]) -> dict:
    """Return the `min`, `max` and `mean` of a series, zeros when it is empty."""
    if not values:
        return {"min": 0.0, "max": 0.0, "mean": 0.0}
    return {"min": round(min(values), 6), "max": round(max(values), 6),
            "mean": round(sum(values) / len(values), 6)}


def _axis_rotation(axes: list[list[list[float]]], elongation: list[float]) -> tuple[list[float], dict]:
    """Return the angle of a node's first axis from its first frame's on each frame, in degrees, and a summary.

    An axis has no sign, so each frame's is flipped to agree with the frame before. The summary's
    `reliable` says whether the angle can be read as a turn (`ROT_MIN_ELONGATION`, `ROT_MAX_STEP_DEG`).
    """
    zero = {"net_deg": 0.0, "max_deg": 0.0, "mean_step_deg": 0.0, "path_deg": 0.0, "coherence": 0.0,
            "elongation_med": 0.0, "reliable": False}
    if not axes:
        return [], zero

    def unit(vector):
        norm = math.sqrt(sum(component * component for component in vector)) or 1.0
        return [component / norm for component in vector]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def angle_deg(a, b):
        return math.degrees(math.acos(max(-1.0, min(1.0, dot(a, b)))))

    aligned = [unit(axes[0][0])]
    for frame_axes in axes[1:]:
        major = unit(frame_axes[0])
        if dot(major, aligned[-1]) < 0.0:
            major = [-component for component in major]
        aligned.append(major)

    angles = [angle_deg(major, aligned[0]) for major in aligned]
    steps = [angle_deg(a, b) for a, b in zip(aligned, aligned[1:])]
    mean_step = sum(steps) / len(steps) if steps else 0.0
    elongation_med = sorted(elongation)[len(elongation) // 2] if elongation else 0.0
    path = sum(steps)
    summary = {
        "net_deg": round(angles[-1], 2),
        "max_deg": round(max(angles), 2),
        "mean_step_deg": round(mean_step, 2),
        "path_deg": round(path, 2),
        # Near 1 the axis turned one way; near 0 it went back and forth, as a mask's jitter does.
        "coherence": round(angles[-1] / path, 3) if path > 1e-6 else 0.0,
        "elongation_med": round(float(elongation_med), 3),
        "reliable": bool(elongation_med >= ROT_MIN_ELONGATION and mean_step <= ROT_MAX_STEP_DEG),
    }
    return [round(angle, 2) for angle in angles], summary


def _ranks(values: list[float]) -> list[float]:
    """Return each value's rank from 1, tied values sharing the mean of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def _depth_motion(frames: list[int], depth_rel: list[float]) -> dict:
    """Summarise a node's relative depth over its frames: its ends, net change, slope and rank correlation.

    `monotone` says whether the change can be read as the region moving towards or away from the
    camera against the scene (`MOTION_MIN_FRAMES`, `MOTION_MONOTONE_RHO`, `MOTION_MIN_NET`).
    """
    zero = {"start": 0.0, "end": 0.0, "net_frac": 0.0, "slope_per_frame": 0.0, "rho": 0.0, "monotone": False}
    if len(depth_rel) < MOTION_MIN_FRAMES or depth_rel[0] <= 0.0:
        return zero
    n = len(depth_rel)
    xs = [float(f) for f in frames]
    mean_x, mean_y = sum(xs) / n, sum(depth_rel) / n
    var_x = sum((x - mean_x) ** 2 for x in xs)
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, depth_rel)) / var_x
             if var_x > 0 else 0.0)
    rank_x, rank_y = _ranks(xs), _ranks(depth_rel)
    mrx, mry = sum(rank_x) / n, sum(rank_y) / n
    num = sum((a - mrx) * (b - mry) for a, b in zip(rank_x, rank_y))
    den = math.sqrt(sum((a - mrx) ** 2 for a in rank_x) * sum((b - mry) ** 2 for b in rank_y))
    rho = num / den if den > 0 else 0.0
    return {
        "start": round(depth_rel[0], 4),
        "end": round(depth_rel[-1], 4),
        "net_frac": round(depth_rel[-1] / depth_rel[0] - 1.0, 4),
        "slope_per_frame": round(slope, 6),
        "rho": round(rho, 3),
        "monotone": bool(abs(rho) >= MOTION_MONOTONE_RHO
                         and abs(depth_rel[-1] / depth_rel[0] - 1.0) >= MOTION_MIN_NET),
    }


def _most_common(values: list[str]) -> str | None:
    """Return the most frequent value, the first in sorted order among ties; None for no value."""
    if not values:
        return None
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], value))


@dataclass
class _NodeSeries:
    """One node's values on each frame it is present on, appended together so the lists stay in step."""
    label: str = ""
    frames: list[int] = field(default_factory=list)
    area_frac: list[float] = field(default_factory=list)
    shape: list[str] = field(default_factory=list)
    pos: list[list[float]] = field(default_factory=list)
    depth_rel: list[float] = field(default_factory=list)
    axes: list[list[list[float]]] = field(default_factory=list)
    elongation: list[float] = field(default_factory=list)


def _build_node(node_id: int, acc: _NodeSeries, n_frames: int) -> dict:
    """Return one node of the graph through time from its values, `n_frames` being the track's frames."""
    present = acc.frames
    axis_angle, rotation = _axis_rotation(acc.axes, acc.elongation)
    return {
        "id": node_id,
        "label": acc.label,
        "present_frames": present,
        "presence": round(len(present) / n_frames, 4),
        "series": {
            "area_frac": [[f, v] for f, v in zip(present, acc.area_frac)],
            "shape": [[f, v] for f, v in zip(present, acc.shape)],
            "pos_recentered": [[f, v] for f, v in zip(present, acc.pos)],
            "axis_angle": [[f, v] for f, v in zip(present, axis_angle)],
            "depth_rel": [[f, v] for f, v in zip(present, acc.depth_rel)],
        },
        "summary": {
            "area_frac": _series_stats(acc.area_frac),
            "shape": {"dominant": _most_common(acc.shape), "changes": len(set(acc.shape)) > 1},
            "rotation": rotation,
            "depth_motion": _depth_motion(present, acc.depth_rel),
        },
    }


def _nodes(graphs: dict[int, dict], frames: list[int]) -> list[dict]:
    """Return a node through time for each node id of the frames' graphs, in rising id."""
    by_id: dict[int, _NodeSeries] = {}
    for frame in frames:
        for node in graphs[frame]["nodes"]:
            acc = by_id.setdefault(node["id"], _NodeSeries())
            acc.frames.append(frame)
            acc.area_frac.append(node["area_frac"])
            acc.shape.append(node["shape_class"])
            acc.pos.append(node["pos"])
            acc.axes.append(node["axes"])
            acc.elongation.append(node["elongation"])
            acc.depth_rel.append(node["depth_rel"])
            # A track keeps an id's label on every frame, so the last frame's stands for all.
            acc.label = node["label"]
    n_frames = len(frames) or 1
    return [_build_node(node_id, by_id[node_id], n_frames) for node_id in sorted(by_id)]


def _relations(graphs: dict[int, dict], frames: list[int], frame_pos: dict[int, int],
               present: dict[int, set[int]]) -> list[dict]:
    """Return each relation with the frames it holds on, the most frequent first, ties in key order.

    `frac` divides the frames by those on which both ends are present.
    """
    frames_by_edge: dict[tuple, list[int]] = {}
    for frame in frames:
        # One frame counts once for a relation, however many of its edges repeat it.
        seen: set[tuple] = set()
        for edge in graphs[frame]["edges"]:
            key = (edge["src"], edge["dst"], edge["edge_type"], edge["relation"])
            if key in seen:
                continue
            seen.add(key)
            frames_by_edge.setdefault(key, []).append(frame)
    relations = []
    for (src, dst, edge_type, relation), edge_frames in sorted(
            frames_by_edge.items(), key=lambda item: (-len(item[1]), item[0])):
        both = present.get(src, set()) & present.get(dst, set())
        relations.append({
            "src": src, "dst": dst, "edge_type": edge_type, "relation": relation,
            "frames": edge_frames,
            "derived": {
                "runs": [list(r) for r in _runs(edge_frames, frame_pos)],
                "count": len(edge_frames),
                "frac": round(len(edge_frames) / len(both), 4) if both else None,
            },
        })
    return relations


def build_temporal_graph(graphs: dict[int, dict], track: str) -> dict:
    """Return a track's graph through time from its scene graphs, by frame.

    Args:
        graphs: each frame's scene graph, as `graph_frame.build_graph_frame` returns it.
        track: the track's name.

    Returns:
        `track`, `coords`, `frames`, `frame_count`, `nodes`, `relations` and `timeline`.

    Raises:
        ValueError: the graph fails one of the checks of `check_temporal_graph`.
    """
    frames = sorted(graphs)
    frame_pos = {frame: pos for pos, frame in enumerate(frames)}
    nodes = _nodes(graphs, frames)
    present = {node["id"]: set(node["present_frames"]) for node in nodes}
    tg = {
        "track": track,
        "coords": COORDS,
        "frames": frames,
        "frame_count": len(frames),
        "nodes": nodes,
        "relations": _relations(graphs, frames, frame_pos, present),
        "timeline": {"phase": [], "action": [], "tools": []},
    }
    check_temporal_graph(tg)
    return tg


def check_temporal_graph(tg: dict) -> None:
    """Check that what a graph through time derives agrees with the frames it derives it from.

    Raises:
        ValueError: one of these:
            - `frames` do not rise, or `frame_count` is not their number
            - a node's frames do not rise or are not among `frames`, its `presence` is not their share of
              `frames`, or a series lists other frames than the node's
            - a relation's frames do not rise, its type is empty, an end is no node, two relations share
              one key, or its `count`, `runs` or `frac` do not follow from its frames
            - the timeline holds an entry
    """
    frames = tg["frames"]
    _rising(frames, "frames")
    if tg["frame_count"] != len(frames):
        raise ValueError(f"frame_count {tg['frame_count']} is not the {len(frames)} frames")
    frame_set, frame_pos = set(frames), {f: i for i, f in enumerate(frames)}

    # The nodes: their frames, their presence, and the frames of each series.
    present: dict[int, set[int]] = {}
    for node in tg["nodes"]:
        where = f"node {node['id']}"
        _rising(node["present_frames"], f"{where}'s frames")
        if not set(node["present_frames"]) <= frame_set:
            raise ValueError(f"{where} lists frames outside the graph's")
        if node["presence"] != round(len(node["present_frames"]) / (len(frames) or 1), 4):
            raise ValueError(f"{where}'s presence is not its share of the frames")
        for key, series in node["series"].items():
            if [pair[0] for pair in series] != node["present_frames"]:
                raise ValueError(f"{where}'s {key} series lists other frames than the node")
        present[node["id"]] = set(node["present_frames"])

    # The relations: their frames, their ends, and what follows from their frames.
    keys = set()
    for rel in tg["relations"]:
        key = (rel["src"], rel["dst"], rel["edge_type"], rel["relation"])
        _rising(rel["frames"], f"relation {key}'s frames")
        if not rel["edge_type"]:
            raise ValueError(f"relation {key} has no edge type")
        if rel["src"] not in present or rel["dst"] not in present:
            raise ValueError(f"relation {key} has an end that is no node")
        if key in keys:
            raise ValueError(f"relation {key} is listed twice")
        keys.add(key)
        derived = rel["derived"]
        if derived["count"] != len(rel["frames"]):
            raise ValueError(f"relation {key}'s count is not its number of frames")
        expanded = [frames[pos] for first, last in derived["runs"]
                    for pos in range(frame_pos[first], frame_pos[last] + 1)]
        if sorted(expanded) != rel["frames"]:
            raise ValueError(f"relation {key}'s runs do not cover its frames")
        both = present[rel["src"]] & present[rel["dst"]]
        if derived["frac"] != (round(len(rel["frames"]) / len(both), 4) if both else None):
            raise ValueError(f"relation {key}'s frac is not its share of the frames both ends are on")

    if any(tg["timeline"][kind] for kind in ("phase", "action", "tools")):
        raise ValueError("the timeline holds an entry, which no track the export stage writes has")


def _rising(frames: list[int], what: str) -> None:
    if frames != sorted(set(frames)):
        raise ValueError(f"{what} do not rise, each once")
