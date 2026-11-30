"""A track's graph through time, folded from hand-made scene graphs, and every disagreement its check refuses."""

import copy
import math

import pytest

from surgical_core.viewer.temporal_graph import build_temporal_graph, check_temporal_graph


def node(i, area=0.1, shape="sheet", angle_deg=0.0, elongation=3.0, depth_rel=1.0, label=None):
    a = math.radians(angle_deg)
    return {"id": i, "label": label or f"obj {i}", "pos": [float(i), 0.0, 0.0], "area_frac": area,
            "shape_class": shape, "axes": [[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0],
                                           [0.0, 0.0, 1.0]],
            "elongation": elongation, "depth_rel": depth_rel}


def edge(src, dst, relation):
    return {"src": src, "dst": dst, "relation": relation, "edge_type": "spatial"}


def graphs():
    """Frames 0, 1 and 3 of a track: node 1 on all three, node 2 on 0 and 3; frame 2 has no scene graph."""
    return {0: {"nodes": [node(1, 0.1), node(2)], "edges": [edge(1, 2, "left"), edge(2, 1, "right")]},
            1: {"nodes": [node(1, 0.3)], "edges": []},
            3: {"nodes": [node(1, 0.2), node(2)], "edges": [edge(1, 2, "left"), edge(1, 2, "left")]}}


def test_each_node_holds_its_frames_and_series_and_each_relation_its_frames():
    tg = build_temporal_graph(graphs(), "sam3d")
    assert list(tg) == ["track", "coords", "frames", "frame_count", "nodes", "relations", "timeline"]
    assert (tg["track"], tg["coords"], tg["frames"], tg["frame_count"]) == ("sam3d", "recentered_gltf", [0, 1, 3], 3)
    n1, n2 = tg["nodes"]
    assert n1["present_frames"] == [0, 1, 3] and n1["presence"] == 1.0
    assert n2["present_frames"] == [0, 3] and n2["presence"] == 0.6667
    assert n1["series"]["area_frac"] == [[0, 0.1], [1, 0.3], [3, 0.2]]
    assert n1["summary"]["area_frac"] == {"min": 0.1, "max": 0.3, "mean": 0.2}
    # An edge repeated on one frame counts once; the most frequent relation comes first.
    left, right = tg["relations"]
    assert (left["relation"], left["frames"], left["derived"]["count"]) == ("left", [0, 3], 2)
    assert left["derived"]["frac"] == 1.0 and right["derived"]["frac"] == 0.5
    assert tg["timeline"] == {"phase": [], "action": [], "tools": []}


def test_a_run_spans_frames_consecutive_in_the_track_not_in_the_clip():
    g = graphs()
    g[1] = {"nodes": [node(1), node(2)], "edges": [edge(1, 2, "left")]}
    left = build_temporal_graph(g, "sam3d")["relations"][0]
    # Frame 2 has no scene graph, so frames 0, 1 and 3 are one run.
    assert left["frames"] == [0, 1, 3] and left["derived"]["runs"] == [[0, 3]]


def test_a_steady_turn_reads_as_one_and_a_flipped_axis_is_no_turn():
    g = {k: {"nodes": [node(1, angle_deg=5.0 * k)], "edges": []} for k in range(5)}
    # An axis has no sign: the negated axis on frame 2 is the same axis.
    g[2]["nodes"][0]["axes"][0] = [-v for v in g[2]["nodes"][0]["axes"][0]]
    n = build_temporal_graph(g, "sam3d")["nodes"][0]
    assert [a for _, a in n["series"]["axis_angle"]] == pytest.approx([0, 5, 10, 15, 20])
    rot = n["summary"]["rotation"]
    assert rot["net_deg"] == 20.0 and rot["coherence"] == 1.0 and rot["reliable"]
    # A round region has no first axis to turn.
    for k in g:
        g[k]["nodes"][0]["elongation"] = 1.2
    assert not build_temporal_graph(g, "sam3d")["nodes"][0]["summary"]["rotation"]["reliable"]


def test_a_region_coming_steadily_closer_reads_as_monotone_and_five_frames_are_needed():
    g = {k: {"nodes": [node(1, depth_rel=1.0 - 0.04 * k)], "edges": []} for k in range(6)}
    motion = build_temporal_graph(g, "sam3d")["nodes"][0]["summary"]["depth_motion"]
    assert motion["rho"] == -1.0 and motion["net_frac"] == -0.2 and motion["monotone"]
    del g[5], g[4]
    assert not build_temporal_graph(g, "sam3d")["nodes"][0]["summary"]["depth_motion"]["monotone"]


def test_the_dominant_shape_breaks_a_tie_by_name():
    g = {0: {"nodes": [node(1, shape="tube")], "edges": []}, 1: {"nodes": [node(1, shape="sheet")], "edges": []}}
    assert build_temporal_graph(g, "sam3d")["nodes"][0]["summary"]["shape"] == {"dominant": "sheet", "changes": True}


def _set(path, value):
    def plant(tg):
        target = tg
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return plant


@pytest.mark.parametrize("plant, refusal", [
    (_set(["frames"], [3, 0, 1]), "frames do not rise"),
    (_set(["frame_count"], 4), "frame_count"),
    (_set(["nodes", 1, "present_frames"], [0, 2]), "outside the graph's"),
    (_set(["nodes", 1, "presence"], 0.5), "presence"),
    (_set(["nodes", 0, "series", "shape"], [[0, "sheet"], [3, "sheet"]]), "shape series"),
    (_set(["relations", 0, "frames"], [3, 0]), "frames do not rise"),
    (_set(["relations", 0, "edge_type"], ""), "no edge type"),
    (_set(["relations", 0, "src"], 9), "no node"),
    (lambda tg: tg["relations"].append(copy.deepcopy(tg["relations"][0])), "listed twice"),
    (_set(["relations", 0, "derived", "count"], 3), "count"),
    (_set(["relations", 0, "derived", "runs"], [[0, 1]]), "runs"),
    (_set(["relations", 1, "derived", "frac"], 1.0), "frac"),
    (_set(["timeline", "phase"], [{"label": "dissection", "frames": [0], "runs": [[0, 0]]}]), "timeline"),
])
def test_a_graph_that_disagrees_with_its_frames_is_refused(plant, refusal):
    tg = build_temporal_graph(graphs(), "sam3d")
    check_temporal_graph(copy.deepcopy(tg))
    plant(tg)
    with pytest.raises(ValueError, match=refusal):
        check_temporal_graph(tg)
