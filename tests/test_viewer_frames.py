"""One frame's provenance, regions and scene graph, built from labels and depth whose geometry is known.

The scene is two flat regions side by side, each its own label, at a depth
where the camera sees them. The expected values come from the pinhole
formulas, not from the builders' helpers.
"""

import numpy as np
import pytest

from surgical_core.viewer.graph_frame import _classify_shape, build_graph_frame, depth_rel_by_node
from surgical_core.viewer.labels import instance_table, label_table
from surgical_core.viewer.palette import BACKGROUND_COLOR
from surgical_core.viewer.provenance import ANCHOR, PROPAGATED, Provenance, seeded
from surgical_core.viewer.seg_frame import build_seg_frame

H, W = 6, 8
K = np.array([[10.0, 0, 4], [0, 10.0, 3], [0, 0, 1]], np.float32)
EXT = np.eye(4, dtype=np.float32)[:3]
TABLE = label_table([(1, "Liver", (255, 0, 0)), (2, "Stomach", (0, 0, 255))], background_ids=[0])
PROV = Provenance("atlas_gt", ANCHOR)


def two_regions(depth_left=1.0, depth_right=1.0):
    """Label 1 on the left half, 2 on the right half, at the given depths."""
    ids = np.full((H, W), 2, np.int32)
    ids[:, : W // 2] = 1
    depth = np.where(ids == 1, depth_left, depth_right).astype(np.float32)
    return ids, depth


# Provenance.

def test_a_seed_frame_is_an_anchor_and_every_other_frame_is_carried_from_it():
    assert seeded("sam3d", 4, 4).to_dict() == {"track": "sam3d", "stage": ANCHOR, "source": "normal_map+sam",
                                               "anchor_frame": None}
    assert seeded("sam3d_edge", 2, 4).to_dict() == {"track": "sam3d_edge", "stage": PROPAGATED, "source": "sam3",
                                                    "anchor_frame": 4}
    assert PROV.to_dict()["source"] == "atlas120k_annotation"


@pytest.mark.parametrize("args, refusal", [
    (("cholect50", ANCHOR), "unknown track"),
    (("sam3d", "seed"), "neither anchor nor propagated"),
    (("sam3d", ANCHOR, 3), "carried from no frame"),
    (("sam3d", PROPAGATED), "needs a tracker and the seed frame"),
    (("atlas_gt", PROPAGATED, 0), "needs a tracker and the seed frame"),
])
def test_a_provenance_that_cannot_hold_is_refused(args, refusal):
    with pytest.raises(ValueError, match=refusal):
        Provenance(*args)


# The regions.

def test_the_regions_hold_one_label_per_valid_pixel_in_raster_order():
    ids, _ = two_regions()
    valid = np.ones(H * W, bool)
    valid[[0, 5, 47]] = False
    rgb = np.arange(H * W * 3, dtype=np.uint8).reshape(H, W, 3)
    seg = build_seg_frame(ids, rgb, valid, TABLE, PROV, "atlas_gt")
    assert list(seg) == ["width", "height", "src_colors", "seg_colors", "classes", "vertex_seg", "track",
                         "provenance"]
    assert seg["vertex_seg"] == ids.reshape(-1)[valid].tolist()
    assert seg["src_colors"][1] == [3, 4, 5]
    assert seg["seg_colors"][0] == [1.0, 0.0, 0.0] and seg["seg_colors"][-1] == [0.0, 0.0, 1.0]
    assert seg["classes"] == [
        {"id": 1, "name": "Liver", "color": [1.0, 0.0, 0.0], "centroid": [1.5, 2.5]},
        {"id": 2, "name": "Stomach", "color": [0.0, 0.0, 1.0], "centroid": [5.5, 2.5]}]
    assert seg["provenance"] == PROV.to_dict()


def test_a_background_label_is_coloured_as_background_and_not_listed():
    ids, _ = two_regions()
    ids[0, 0] = 0
    seg = build_seg_frame(ids, np.zeros((H, W, 3), np.uint8), np.ones(H * W, bool), TABLE, PROV, "atlas_gt")
    assert seg["seg_colors"][0] == BACKGROUND_COLOR
    assert [c["id"] for c in seg["classes"]] == [1, 2]


def test_regions_of_another_size_or_a_label_past_int16_are_refused():
    ids, _ = two_regions()
    rgb, valid = np.zeros((H, W, 3), np.uint8), np.ones(H * W, bool)
    with pytest.raises(ValueError, match="rgb resolution"):
        build_seg_frame(ids, rgb[:-1], valid, TABLE, PROV, "atlas_gt")
    with pytest.raises(ValueError, match="valid_flat"):
        build_seg_frame(ids, rgb, valid[:-1], TABLE, PROV, "atlas_gt")
    # Stored as int16, 40000 would wrap onto -25536, another label.
    ids[0, 0] = 40000
    with pytest.raises(ValueError, match="int16"):
        build_seg_frame(ids, rgb, valid, instance_table([1, 2, 40000]), PROV, "sam3d")


# The scene graph.

def test_each_label_is_a_node_at_its_centroid_less_its_seam():
    ids, depth = two_regions()
    g = build_graph_frame(ids, depth, K, EXT, np.zeros(3), TABLE, PROV, "atlas_gt")
    assert [n["id"] for n in g["nodes"]] == [1, 2] and [n["label"] for n in g["nodes"]] == ["Liver", "Stomach"]
    left = g["nodes"][0]
    # The seam is columns 2 to 5 once grown by a pixel, so the left node keeps columns 0 and 1.
    assert left["vertex_count"] == 2 * H and left["area_frac"] == 0.5
    # Camera x of columns 0 and 1 at depth 1 is (u - 4) / 10; glTF flips y and z.
    assert left["pos"] == pytest.approx([-0.35, 0.05, -1.0])
    assert left["depth_rel"] == 1.0 and left["color"] == [1.0, 0.0, 0.0]
    assert np.linalg.det(np.array(left["axes"])) == pytest.approx(1.0)
    assert g["edges"] == [{"src": 1, "dst": 2, "relation": "left", "edge_type": "spatial"},
                          {"src": 2, "dst": 1, "relation": "right", "edge_type": "spatial"}]
    assert g["track"] == "atlas_gt" and g["provenance"] == PROV.to_dict()


def test_a_node_is_placed_in_its_frames_cloud_and_an_edge_reads_depth():
    ids, depth = two_regions(depth_left=1.0, depth_right=2.0)
    ext = EXT.copy()
    ext[:, 3] = [0.5, 0.0, 0.0]
    g = build_graph_frame(ids, depth, K, ext, np.array([1.0, 2.0, 3.0]), TABLE, PROV, "atlas_gt")
    left = g["nodes"][0]
    # World = camera - t; glTF flips y and z; the cloud's centroid is taken off.
    cam = np.array([(0.5 - 4) / 10, (2.5 - 3) / 10, 1.0])
    assert left["pos"] == pytest.approx(((cam - [0.5, 0, 0]) * [1, -1, -1] - [1, 2, 3]).tolist())
    assert g["nodes"][1]["depth_rel"] == pytest.approx(2.0 / 1.5)
    assert {(e["src"], e["relation"]) for e in g["edges"]} == {(1, "front"), (2, "behind")}


def test_the_background_and_a_label_on_the_seam_alone_get_no_node():
    ids, depth = two_regions()
    ids[0, :] = 0
    ids[5, 3] = 3
    g = build_graph_frame(ids, depth, K, EXT, np.zeros(3), label_table(
        [(1, "a", (1, 1, 1)), (2, "b", (2, 2, 2)), (3, "c", (3, 3, 3))], background_ids=[0]), PROV, "atlas_gt")
    assert [n["id"] for n in g["nodes"]] == [1, 2]


def test_a_graph_of_labels_off_the_depth_or_cameras_of_another_shape_is_refused():
    ids, depth = two_regions()
    args = dict(id_map=ids, depth=depth, K=K, ext=EXT, glb_centroid=np.zeros(3), table=TABLE, provenance=PROV,
                track="atlas_gt")
    for key, value, refusal in [("id_map", ids[:-1], "must match depth"), ("K", np.eye(4), "K must be"),
                                ("ext", np.eye(4), "ext must be"), ("glb_centroid", np.zeros(2), "glb_centroid")]:
        with pytest.raises(ValueError, match=refusal):
            build_graph_frame(**{**args, key: value})


def test_the_shape_class_follows_the_half_axes():
    assert _classify_shape([1.0, 0.1, 0.1])[0] == "tube"
    assert _classify_shape([1.0, 0.9, 0.05])[0] == "sheet"
    assert _classify_shape([1.0, 0.98, 0.97])[0] == "blob"
    # Out of order, as percentile half-axes can be: the same class.
    assert _classify_shape([0.1, 1.0, 0.1]) == _classify_shape([1.0, 0.1, 0.1])
    assert _classify_shape([0.0, 0.0, 0.0]) == ("blob", [0.0, 0.0, 1.0])


def test_relative_depth_is_a_ratio_to_the_scenes_median():
    ids, depth = two_regions(depth_left=1.0, depth_right=3.0)
    depth[0, 0] = depth[5, 7] = 0.0
    assert depth_rel_by_node(ids, depth) == {1: pytest.approx(0.5), 2: pytest.approx(1.5)}
    assert depth_rel_by_node(ids, np.zeros_like(depth)) == {}
