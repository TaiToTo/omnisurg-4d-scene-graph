"""Run `pipeline.export` on a user's own clip: its `annotation` track, and the `gt_tracked` track seeded from it.

The clip is `test_export_stage.make_clip`'s, recorded as a `custom` clip
whose manifest holds the class table, with masks on frames 0 and 1 only.
"""

import json

import numpy as np
import pytest
from PIL import Image

from pipeline import viewer_bundle
from pipeline.export import export_clip
from pipeline.export_labels import name_regions_by_class
from surgical_core.viewer.labels import label_table
from test_export_stage import LIVER, STOMACH, TAG, TOOL, H, W, edit_manifest, make_clip, read, write_condition

CLASSES = [{"id": LIVER, "name": "Liver", "color": [150, 100, 50], "instrument": False},
           {"id": STOMACH, "name": "Stomach", "color": [200, 100, 200], "instrument": False},
           {"id": TOOL, "name": "Grasper", "color": [255, 255, 255], "instrument": True}]


def custom_clip(root, masked=(0, 1)):
    """A user's own clip of three frames, with masks on the frames `masked`."""
    clip = make_clip(root)
    for i in range(3):
        if i not in masked:
            (clip / "seg_masks" / f"{i:06d}_class.png").unlink()

    def to_custom(m):
        m.update(dataset="custom", classes=CLASSES, dataset_name="Mine", procedure="Esophagectomy", video="v")
        for f in m["frames"]:
            f["has_gt"] = f["seq_idx"] in masked
            f["timestamp_sec"] = f["seq_idx"] / 2
    edit_manifest(clip, to_custom)
    return clip


def test_the_annotation_track_shows_the_masked_frames_with_the_manifests_names(tmp_path):
    clip = custom_clip(tmp_path)
    assert export_clip(clip, "annotation") == 2
    seg = read(clip / "pc_vis" / "seg_frame_0001__annotation.json")
    assert [(c["id"], c["name"]) for c in seg["classes"]] == [(TOOL, "Grasper"), (LIVER, "Liver"),
                                                              (STOMACH, "Stomach")]
    assert seg["provenance"]["source"] == "user_annotation"
    assert not (clip / "pc_vis" / "seg_frame_0002__annotation.json").exists()
    rec = viewer_bundle.bundle_clip(clip, tmp_path / "site", ["annotation"])
    assert rec["tracks"][0]["region_frames"] == [0, 1] and rec["tracks"][0]["instrument_ids"] == [TOOL]


def test_the_annotation_track_refuses_a_dataset_clip(tmp_path):
    with pytest.raises(ValueError, match="the annotation track shows custom's annotation, and the clip is atlas120k"):
        export_clip(make_clip(tmp_path), "annotation")


def test_the_atlas_track_refuses_a_custom_clip(tmp_path):
    with pytest.raises(ValueError, match="and the clip is custom"):
        export_clip(custom_clip(tmp_path), "atlas_gt")


def test_a_mask_id_the_manifest_lacks_is_refused(tmp_path):
    clip = custom_clip(tmp_path)
    Image.fromarray(np.full((2 * H, 2 * W), 99, np.uint8)).save(clip / "seg_masks" / "000000_class.png")
    with pytest.raises(ValueError, match=r"ids \[99\] are not in the manifest's class table"):
        export_clip(clip, "annotation")


def test_a_has_gt_flag_without_its_mask_is_refused(tmp_path):
    clip = custom_clip(tmp_path)
    (clip / "seg_masks" / "000001_class.png").unlink()
    with pytest.raises(ValueError, match="frame 1 is flagged has_gt=True but its mask is missing"):
        export_clip(clip, "annotation")


def test_a_custom_clip_without_a_class_list_is_refused(tmp_path):
    clip = custom_clip(tmp_path)
    edit_manifest(clip, lambda m: m.pop("classes"))
    with pytest.raises(ValueError, match="no `classes` list"):
        export_clip(clip, "annotation")


def test_gt_tracked_names_each_region_after_the_class_it_covered_on_the_seed_frame(tmp_path):
    clip = custom_clip(tmp_path)
    write_condition(tmp_path / "tracks", seed=1, seed_source="external", sam_input="rgb")
    assert export_clip(clip, "gt_tracked", tmp_path / "tracks", TAG) == 3
    seg0 = read(clip / "pc_vis" / "seg_frame_0000__gt_tracked.json")
    # Raw region 3 (left half) lies on the liver, 7 (right half) on the stomach, on seed frame 1.
    assert [c["name"] for c in seg0["classes"]] == ["Liver", "Stomach"]
    assert seg0["provenance"] == {"track": "gt_tracked", "stage": "propagated", "source": "sam3", "anchor_frame": 1}
    assert read(clip / "pc_vis" / "seg_frame_0001__gt_tracked.json")["provenance"]["source"] == "gt_seed"
    export_clip(clip, "annotation")
    rec = viewer_bundle.bundle_clip(clip, tmp_path / "site", ["gt_tracked", "annotation"])
    assert rec["tracks"][0]["region_frames"] == [0, 1, 2]


def test_gt_tracked_refuses_a_seed_frame_without_a_mask(tmp_path):
    clip = custom_clip(tmp_path)
    write_condition(tmp_path / "tracks", seed=2, seed_source="external", sam_input="rgb")
    with pytest.raises(ValueError, match="seed frame 2 has no annotation"):
        export_clip(clip, "gt_tracked", tmp_path / "tracks", TAG)


def test_gt_tracked_refuses_a_seed_sam_cut(tmp_path):
    clip = custom_clip(tmp_path)
    write_condition(tmp_path / "tracks", seed=1)
    with pytest.raises(ValueError, match="seed_source 'sam'; the gt_tracked track shows seeds from a mask"):
        export_clip(clip, "gt_tracked", tmp_path / "tracks", TAG)


def test_regions_of_one_class_are_numbered_and_a_region_over_background_keeps_its_number():
    classes = label_table([(5, "Lung", (1, 2, 3))], background_ids=(0,))
    regions = np.array([[1, 1, 2, 2, 3, 3]])
    class_ids = np.array([[5, 5, 5, 5, 0, 0]])
    table = name_regions_by_class(regions, class_ids, classes, [1, 2, 3])
    assert [table.name(i) for i in (1, 2, 3)] == ["Lung 1", "Lung 2", "obj 3"]
    with pytest.raises(ValueError, match="not on one grid"):
        name_regions_by_class(regions, class_ids.T, classes, [1])


def test_the_custom_seed_from_masks_and_the_export_agree_on_the_seed_grid(tmp_path):
    pytest.importorskip("matplotlib")
    from pipeline.seed_from_masks import seed_from_mask
    clip = custom_clip(tmp_path)
    seed = np.load(seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre"))
    assert seed.shape == (H, W) and set(np.unique(seed)) <= {-1, LIVER, STOMACH, TOOL}
    assert json.loads((clip / "frame_manifest.json").read_text())["frames"][1]["has_gt"] is True
