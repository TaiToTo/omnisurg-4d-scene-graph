"""Run `pipeline.export` on a synthetic ATLAS-120k clip, check what it writes and refuses, and bundle what it wrote.

The clip's masks are twice the depth's size, so the resize is exercised;
its clouds are written by `test_viewer_bundle.glb_bytes`, so no test needs
trimesh. A tracked condition is written as the tracking stage writes one.
"""

import json
import sys

import numpy as np
import pytest
from PIL import Image

from pipeline import export, viewer_bundle
from pipeline.export import export_clip
from pipeline.export_labels import ANNOTATION_SEEDED_TRACK, ANNOTATION_TRACKS, SEED_INPUTS, annotation_labels
from surgical_core.viewer.provenance import PIPELINES
from test_viewer_bundle import glb_bytes

H, W, N = 6, 8, 3
CLIP = "adrenalectomy__vid__gt_0001"
LIVER, STOMACH, TOOL = 12, 18, 1
TAG = "track_rgb_t"


def class_ids(i: int) -> np.ndarray:
    """Liver on the left, stomach on the right, and on frame 1 a tool in the top left corner."""
    ids = np.full((H, W), STOMACH, np.uint8)
    ids[:, : W // 2] = LIVER
    if i == 1:
        ids[:2, :2] = TOOL
    return ids


def make_clip(root, n=N, points=H * W, **frame_extra):
    """An ATLAS-120k clip of `n` frames: images, masks, a depth bundle, clouds and their placements."""
    c = root / CLIP
    for d in ("input_images", "seg_masks", "pc_vis", "exports/mini_npz"):
        (c / d).mkdir(parents=True)
    frames = []
    for i in range(n):
        Image.fromarray(np.full((2 * H, 2 * W, 3), (10 * i, 100, 200), np.uint8)).save(
            c / "input_images" / f"{i:06d}.png")
        Image.fromarray(np.kron(class_ids(i), np.ones((2, 2), np.uint8))).save(c / "seg_masks" / f"{i:06d}_class.png")
        (c / "pc_vis" / f"frame_{i:04d}.glb").write_bytes(glb_bytes(np.zeros((points, 3))))
        frames.append({"seq_idx": i, "native_frame": 30 * i, "has_gt": True, "is_anchor": True,
                       "glb_centroid": [0.0, 0.0, -1.0], "camera_pos_glb": [0, 0, 0],
                       "camera_forward_glb": [0, 0, -1], "camera_up_glb": [0, 1, 0], **frame_extra})
    depth = np.ones((n, H, W), np.float32)
    depth[:, :, W // 2:] = 1.5
    K = np.tile(np.array([[10.0, 0, 4], [0, 10.0, 3], [0, 0, 1]], np.float32), (n, 1, 1))
    E = np.tile(np.eye(4, dtype=np.float32)[:3], (n, 1, 1))
    np.savez(c / "exports" / "mini_npz" / "results.npz", depth=depth, conf=np.ones_like(depth), extrinsics=E,
             intrinsics=K)
    manifest = {"dataset": "atlas120k", "procedure": "adrenalectomy", "youtube_id": "vid", "fps_native": 30.0,
                "frame_ratio": 1, "n_frames": n, "depth_info": {"depth_shape": [n, H, W]}, "frames": frames}
    (c / "frame_manifest.json").write_text(json.dumps(manifest))
    return c


def write_condition(tracks_root, frames=range(N), seed=1, shape=(H, W), **info_extra):
    """A condition as the tracking stage writes it: regions 3 and 7 split down the middle, -1 in a corner."""
    d = tracks_root / CLIP / TAG
    d.mkdir(parents=True)
    for i in frames:
        lab = np.full(shape, 7, np.int16)
        lab[:, : shape[1] // 2] = 3
        lab[0, 0] = -1
        np.save(d / f"label_{i:04d}.npy", lab)
    info = {"clip": CLIP, "seed_frame": seed, "seed_source": "sam", "seed_labels": "", "sam_input": "normal",
            "track_base": "rgb", "bidir": True, "frames": list(frames), **info_extra}
    (d / "seed_info.json").write_text(json.dumps(info))
    return d


def read(path):
    return json.loads(path.read_text())


def edit_manifest(clip, change):
    m = read(clip / "frame_manifest.json")
    change(m)
    (clip / "frame_manifest.json").write_text(json.dumps(m))


# What the stage writes.

def test_the_annotation_track_writes_each_frames_regions_and_graph_and_the_bundle_stage_reads_them(tmp_path):
    clip = make_clip(tmp_path)
    assert export_clip(clip, "atlas_gt") == N
    names = sorted(p.name for p in (clip / "pc_vis").glob("*.json"))
    assert names == ([f"graph_frame_{i:04d}__atlas_gt.json" for i in range(N)]
                     + [f"seg_frame_{i:04d}__atlas_gt.json" for i in range(N)] + ["temporal_graph__atlas_gt.json"])
    seg = read(clip / "pc_vis" / "seg_frame_0001__atlas_gt.json")
    assert seg["vertex_seg"] == class_ids(1).reshape(-1).tolist()
    assert [(c["id"], c["name"]) for c in seg["classes"]] == [(TOOL, "Tools/camera"), (LIVER, "Liver"),
                                                              (STOMACH, "Stomach")]
    assert seg["provenance"] == {"track": "atlas_gt", "stage": "anchor", "source": "atlas120k_annotation",
                                 "anchor_frame": None}
    graph = read(clip / "pc_vis" / "graph_frame_0000__atlas_gt.json")
    assert [n["label"] for n in graph["nodes"]] == ["Liver", "Stomach"]
    assert {(e["src"], e["relation"]) for e in graph["edges"]} == {(LIVER, "left"), (STOMACH, "right")}
    assert read(clip / "pc_vis" / "temporal_graph__atlas_gt.json")["frames"] == [0, 1, 2]
    assert not list((clip / "pc_vis").glob(".*"))

    rec = viewer_bundle.bundle_clip(clip, tmp_path / "site", ["atlas_gt"])
    track = rec["tracks"][0]
    assert (track["region_frames"], track["graph_frames"], track["temporal"]) == ([0, 1, 2], [0, 1, 2], True)


def test_a_tracked_track_renumbers_its_regions_marks_its_seed_and_records_its_condition(tmp_path):
    clip = make_clip(tmp_path)
    label_dir = write_condition(tmp_path / "tracks")
    assert export_clip(clip, "sam3d", tmp_path / "tracks", TAG) == N
    seg0, seg1 = (read(clip / "pc_vis" / f"seg_frame_{i:04d}__sam3d.json") for i in (0, 1))
    # Raw regions 3 and 7 become 1 and 2; the unassigned corner is background.
    assert sorted(set(seg0["vertex_seg"])) == [0, 1, 2] and [c["name"] for c in seg0["classes"]] == ["obj 1", "obj 2"]
    assert seg0["provenance"] == {"track": "sam3d", "stage": "propagated", "source": "sam3", "anchor_frame": 1}
    assert seg1["provenance"]["stage"] == "anchor"
    source = read(clip / "pc_vis" / "track_source__sam3d.json")
    assert source == {"track": "sam3d", "label_dir": str(label_dir), "variant": TAG, "n_labels": N,
                      "seed_info": read(label_dir / "seed_info.json")}
    export_clip(clip, "atlas_gt")
    rec = viewer_bundle.bundle_clip(clip, tmp_path / "site", ["atlas_gt", "sam3d"])
    assert [t["id"] for t in rec["tracks"]] == ["atlas_gt", "sam3d"]


def test_a_frame_with_no_foreground_label_gets_regions_and_no_graph(tmp_path):
    clip = make_clip(tmp_path)
    Image.fromarray(np.zeros((2 * H, 2 * W), np.uint8)).save(clip / "seg_masks" / "000002_class.png")
    export_clip(clip, "atlas_gt")
    assert (clip / "pc_vis" / "seg_frame_0002__atlas_gt.json").is_file()
    assert not (clip / "pc_vis" / "graph_frame_0002__atlas_gt.json").exists()
    assert read(clip / "pc_vis" / "temporal_graph__atlas_gt.json")["frames"] == [0, 1]
    viewer_bundle.bundle_clip(clip, tmp_path / "site", ["atlas_gt"])


def test_every_track_is_a_viewer_track_of_its_dataset_with_a_provenance():
    for track in export.TRACKS:
        assert track in PIPELINES
        assert viewer_bundle.TRACKS[track].dataset == ANNOTATION_TRACKS.get(track)
    assert set(export.TRACKS) == set(ANNOTATION_TRACKS) | set(SEED_INPUTS) | {ANNOTATION_SEEDED_TRACK}


# An earlier run's overlays.

def test_an_earlier_runs_overlays_are_refused_and_replaced_whole_with_overwrite(tmp_path):
    clip = make_clip(tmp_path)
    export_clip(clip, "atlas_gt")
    other = clip / "pc_vis" / "seg_frame_0000__atlas_gt_other.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="pass --overwrite"):
        export_clip(clip, "atlas_gt")
    # A frame that has no graph now loses the one an earlier run wrote; another track's file stays.
    Image.fromarray(np.zeros((2 * H, 2 * W), np.uint8)).save(clip / "seg_masks" / "000002_class.png")
    export_clip(clip, "atlas_gt", overwrite=True)
    assert not (clip / "pc_vis" / "graph_frame_0002__atlas_gt.json").exists()
    assert other.read_text() == "{}"


def test_a_run_that_fails_keeps_the_earlier_overlays(tmp_path):
    clip = make_clip(tmp_path)
    export_clip(clip, "atlas_gt")
    before = {p.name: p.read_bytes() for p in (clip / "pc_vis").glob("*.json")}
    (clip / "pc_vis" / "frame_0002.glb").unlink()
    with pytest.raises(FileNotFoundError, match="frame_0002.glb"):
        export_clip(clip, "atlas_gt", overwrite=True)
    assert {p.name: p.read_bytes() for p in (clip / "pc_vis").glob("*.json")} == before
    assert not list((clip / "pc_vis").glob(".*"))


# What the stage refuses in a clip.

def _drop_bundle(clip):
    (clip / "exports" / "mini_npz" / "results.npz").unlink()


def _short_extrinsics(clip):
    z = dict(np.load(clip / "exports" / "mini_npz" / "results.npz"))
    np.savez(clip / "exports" / "mini_npz" / "results.npz", **{**z, "extrinsics": z["extrinsics"][:2]})


@pytest.mark.parametrize("plant, error, refusal", [
    (lambda c: (c / "frame_manifest.json").unlink(), FileNotFoundError, "no frame_manifest.json"),
    (_drop_bundle, FileNotFoundError, "run the depth stage first"),
    (_short_extrinsics, ValueError, "2 extrinsics"),
    (lambda c: edit_manifest(c, lambda m: m["frames"].pop()), ValueError, "seq_idx 0 to 2"),
    (lambda c: edit_manifest(c, lambda m: m["frames"][1].update(phase="dissection")), ValueError, "phase"),
    (lambda c: edit_manifest(c, lambda m: m.update(dataset="lapex")), ValueError, "the clip is lapex"),
    (lambda c: edit_manifest(c, lambda m: m.pop("dataset")), ValueError, "the clip is cholecseg8k"),
    (lambda c: (c / "seg_masks" / "000001_class.png").unlink(), ValueError, "mask is missing"),
    (lambda c: Image.fromarray(np.full((2 * H, 2 * W), 99, np.uint8)).save(c / "seg_masks" / "000001_class.png"),
     KeyError, "mask id 99"),
    (lambda c: (c / "input_images" / "000001.png").unlink(), FileNotFoundError, "000001.png"),
    (lambda c: edit_manifest(c, lambda m: m["frames"][1].pop("glb_centroid")), ValueError, "no glb_centroid"),
    (lambda c: (c / "pc_vis" / "frame_0001.glb").write_bytes(glb_bytes(np.zeros((H * W - 1, 3)))), ValueError,
     "holds 47 points"),
])
def test_a_clip_the_stage_cannot_vouch_for_is_refused(tmp_path, plant, error, refusal):
    clip = make_clip(tmp_path)
    plant(clip)
    with pytest.raises(error, match=refusal):
        export_clip(clip, "atlas_gt")
    assert not list((clip / "pc_vis").glob("*.json"))


def test_an_empty_triplet_list_is_no_timeline_and_is_read(tmp_path):
    clip = make_clip(tmp_path, triplets=[])
    assert export_clip(clip, "atlas_gt") == N


def test_a_clip_without_any_foreground_label_or_gt_frame_is_refused(tmp_path):
    clip = make_clip(tmp_path)
    for i in range(N):
        Image.fromarray(np.zeros((2 * H, 2 * W), np.uint8)).save(clip / "seg_masks" / f"{i:06d}_class.png")
    with pytest.raises(ValueError, match="no scene graph"):
        export_clip(clip, "atlas_gt")
    for p in (clip / "seg_masks").iterdir():
        p.unlink()
    edit_manifest(clip, lambda m: [f.update(has_gt=False) for f in m["frames"]])
    with pytest.raises(ValueError, match="no frame is a GT frame"):
        export_clip(clip, "atlas_gt")


def test_the_annotation_reader_refuses_a_dataset_it_has_no_reader_for(tmp_path):
    clip = make_clip(tmp_path)
    for manifest, name in [({"dataset": "lapex", "frames": []}, "'lapex'"), ({"frames": []}, "'cholecseg8k'")]:
        with pytest.raises(ValueError, match=f"no reader of the GT masks of dataset {name}"):
            annotation_labels(clip, manifest, (H, W))


# What the stage refuses in a tracked condition.

@pytest.mark.parametrize("write, error, refusal", [
    (lambda r: (write_condition(r) / "seed_info.json").unlink(), FileNotFoundError, "no seed_info.json"),
    (lambda r: write_condition(r, seed_source="external"), ValueError, "seed_source 'external'"),
    (lambda r: write_condition(r, sam_input="normal_edge"), ValueError, "the sam3d_edge track shows it"),
    (lambda r: write_condition(r, sam_input="rgb"), ValueError, "cut from 'rgb'"),
    (lambda r: write_condition(r, seed_frame=True), ValueError, "seed_frame True"),
    (lambda r: write_condition(r, seed=5), ValueError, "seed frame 5"),
    (lambda r: write_condition(r, frames=[0, 1, 2, 3]), ValueError, "label_0003.npy"),
    (lambda r: write_condition(r, frames=[]), FileNotFoundError, "no label_NNNN.npy"),
    (lambda r: np.save(write_condition(r) / "label_x.npy", np.zeros((H, W))), ValueError, "label_x.npy"),
    (lambda r: write_condition(r, shape=(H, W + 1)), ValueError, "the depth's grid"),
])
def test_a_condition_the_stage_cannot_vouch_for_is_refused(tmp_path, write, error, refusal):
    clip = make_clip(tmp_path)
    write(tmp_path / "tracks")
    with pytest.raises(error, match=refusal):
        export_clip(clip, "sam3d", tmp_path / "tracks", TAG)


def test_a_condition_whose_record_lists_one_frame_less_is_refused(tmp_path):
    clip = make_clip(tmp_path)
    d = write_condition(tmp_path / "tracks")
    info = read(d / "seed_info.json")
    info["frames"] = [0, 1]
    (d / "seed_info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match=r"lists frames \[0, 1\]"):
        export_clip(clip, "sam3d", tmp_path / "tracks", TAG)


# The command line.

def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["export", *argv])
    export.main()


@pytest.mark.parametrize("argv", [
    ["--track", "atlas_gt", "--tag", TAG],
    ["--track", "sam3d", "--tag", TAG],
    ["--track", "sam3d"],
])
def test_the_condition_is_named_for_a_tracked_track_and_only_for_it(tmp_path, monkeypatch, argv):
    make_clip(tmp_path)
    with pytest.raises(SystemExit, match="--tracks-root and --tag"):
        run_main(monkeypatch, "--input-dir", str(tmp_path), "--clips", CLIP, *argv)


def test_a_missing_clip_fails_first_and_a_failed_clip_after_the_others(tmp_path, monkeypatch):
    make_clip(tmp_path)
    with pytest.raises(SystemExit, match="no clip"):
        run_main(monkeypatch, "--input-dir", str(tmp_path), "--clips", CLIP, "nowhere", "--track", "atlas_gt")
    other = tmp_path / "other"
    make_clip(other)
    (other / CLIP).rename(tmp_path / "broken")
    (tmp_path / "broken" / "pc_vis" / "frame_0000.glb").unlink()
    with pytest.raises(SystemExit, match="1 of 2 clip"):
        run_main(monkeypatch, "--input-dir", str(tmp_path), "--clips", "broken", CLIP, "--track", "atlas_gt")
    assert (tmp_path / CLIP / "pc_vis" / "temporal_graph__atlas_gt.json").is_file()
