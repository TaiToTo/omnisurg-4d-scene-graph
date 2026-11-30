"""Run `pipeline.seed_from_masks` on small clips, and check the seed regions it writes and what it refuses."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("matplotlib")

from pipeline.seed_from_masks import seed_from_mask  # noqa: E402

N, H, W = 5, 3, 4          # DA3's grid
MH, MW = 6, 8              # the masks' size, twice DA3's grid


def make_clip(root, masked=(2,), mask=None):
    clip = root / "my_clip"
    (clip / "exports" / "mini_npz").mkdir(parents=True)
    np.savez(clip / "exports" / "mini_npz" / "results.npz", depth=np.ones((N, H, W), np.float32))
    (clip / "seg_masks").mkdir()
    for i in masked:
        m = mask if mask is not None else np.repeat(np.repeat(np.array(
            [[0, 3, 3, 0], [5, 5, 3, 3], [5, 5, 0, 0]], np.uint8), 2, 0), 2, 1)
        Image.fromarray(m).save(clip / "seg_masks" / f"{i:06d}_class.png")
    return clip


def test_the_centre_frame_seeds_each_class_as_a_region_on_DA3s_grid(tmp_path):
    out = seed_from_mask(make_clip(tmp_path), tmp_path / "seeds", "both_ways_from_centre")
    assert out == tmp_path / "seeds" / "my_clip" / "label_0002.npy"
    assert np.load(out).tolist() == [[-1, 3, 3, -1], [5, 5, 3, 3], [5, 5, -1, -1]]


def test_the_first_frame_seeds_forward(tmp_path):
    out = seed_from_mask(make_clip(tmp_path, masked=(0,)), tmp_path / "seeds", "forward_from_first")
    assert out.name == "label_0000.npy"


def test_a_seed_frame_without_a_mask_is_refused_and_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="seeds frame 2, which has no mask"):
        seed_from_mask(make_clip(tmp_path, masked=(0,)), tmp_path / "seeds", "both_ways_from_centre")


def test_a_clip_without_depth_is_refused(tmp_path):
    clip = make_clip(tmp_path)
    (clip / "exports" / "mini_npz" / "results.npz").unlink()
    with pytest.raises(FileNotFoundError, match="run the depth stage first"):
        seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre")


def test_a_mask_of_background_only_is_refused(tmp_path):
    clip = make_clip(tmp_path, mask=np.zeros((MH, MW), np.uint8))
    with pytest.raises(ValueError, match="holds no class"):
        seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre")


def test_an_existing_seed_is_kept_unless_overwrite_is_given(tmp_path):
    clip = make_clip(tmp_path)
    seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre")
    with pytest.raises(ValueError, match="exists"):
        seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre")
    seed_from_mask(clip, tmp_path / "seeds", "both_ways_from_centre", overwrite=True)
