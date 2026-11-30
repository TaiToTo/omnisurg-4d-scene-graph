"""Run `pipeline.import_clip` on small synthetic frames and masks, and check what it writes and refuses."""

import json

import cv2
import numpy as np
import pytest

from PIL import Image

from pipeline import import_clip as ic

W, H = 8, 6
TABLE = "id,name,r,g,b,instrument\n1,Liver,200,0,0,0\n2,Grasper,0,0,200,1\n"


def frames_dir(tmp_path, n=3, sizes=None):
    d = tmp_path / "frames"
    d.mkdir()
    for i in range(n):
        w, h = sizes[i] if sizes else (W, H)
        cv2.imwrite(str(d / f"t{i:03d}.png"), np.full((h, w, 3), 10 * i, np.uint8))
    return d


def class_csv(tmp_path, text=TABLE):
    p = tmp_path / "classes.csv"
    p.write_text(text)
    return p


def id_mask(left=1, right=2):
    m = np.full((H, W), left, np.uint8)
    m[:, W // 2:] = right
    m[0, 0] = 0
    return m


def masks_dir(tmp_path, masks: dict[str, np.ndarray]):
    d = tmp_path / "masks"
    d.mkdir(exist_ok=True)
    for name, m in masks.items():
        cv2.imwrite(str(d / name), m)
    return d


def run(tmp_path, **kw):
    args = dict(fps=2.0, out=tmp_path / "clips", name="c")
    args.update(kw)
    if "frames_dir" not in args:
        args["frames_dir"] = frames_dir(tmp_path)
    return ic.import_clip(**args)


def test_writes_frames_masks_and_manifest(tmp_path):
    clip = run(tmp_path, masks_dir=masks_dir(tmp_path, {"t001.png": id_mask()}), encoding="id",
               classes_csv=class_csv(tmp_path), procedure="Esophagectomy", video="case_01")
    assert sorted(p.name for p in (clip / "input_images").iterdir()) == ["000000.png", "000001.png", "000002.png"]
    assert [p.name for p in (clip / "seg_masks").iterdir()] == ["000001_class.png"]
    mask = cv2.imread(str(clip / "seg_masks" / "000001_class.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(mask, id_mask())
    man = json.loads((clip / "frame_manifest.json").read_text())
    assert man["dataset"] == "custom" and man["n_frames"] == 3 and man["procedure"] == "Esophagectomy"
    assert [f["timestamp_sec"] for f in man["frames"]] == [0.0, 0.5, 1.0]
    assert [f["has_gt"] for f in man["frames"]] == [False, True, False]
    assert [f["source"] for f in man["frames"]] == ["t000.png", "t001.png", "t002.png"]
    assert man["classes"][1] == {"id": 2, "name": "Grasper", "color": [0, 0, 200], "instrument": True}


def test_frames_without_masks(tmp_path):
    clip = run(tmp_path)
    assert not (clip / "seg_masks").exists()
    assert json.loads((clip / "frame_manifest.json").read_text())["classes"] == []


def test_rgb_mask_decodes_to_ids_with_black_as_background(tmp_path):
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:, :W // 2] = (200, 0, 0)
    rgb[:, W // 2:] = (0, 0, 200)
    rgb[0, 0] = (0, 0, 0)
    clip = run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)}),
               encoding="rgb", classes_csv=class_csv(tmp_path))
    mask = cv2.imread(str(clip / "seg_masks" / "000000_class.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(mask, id_mask())


def test_a_palette_mask_gives_its_indices_as_ids_or_its_palette_as_colours(tmp_path):
    im = Image.frombytes("P", (W, H), id_mask().tobytes())
    im.putpalette([0, 0, 0, 200, 0, 0, 0, 0, 200] + [0] * 759)
    d, f = masks_dir(tmp_path, {}), frames_dir(tmp_path)
    im.save(d / "t000.png")
    for encoding in ("id", "rgb"):
        clip = run(tmp_path, frames_dir=f, masks_dir=d, encoding=encoding, classes_csv=class_csv(tmp_path),
                   overwrite=True)
        mask = cv2.imread(str(clip / "seg_masks" / "000000_class.png"), cv2.IMREAD_UNCHANGED)
        assert np.array_equal(mask, id_mask()), encoding


def test_ids_above_255_are_written_as_16_bit(tmp_path):
    table = class_csv(tmp_path, "id,name,r,g,b\n300,A,1,2,3\n")
    m = np.full((H, W), 300, np.uint16)
    clip = run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": m}), encoding="id", classes_csv=table)
    out = cv2.imread(str(clip / "seg_masks" / "000000_class.png"), cv2.IMREAD_UNCHANGED)
    assert out.dtype == np.uint16 and int(out.max()) == 300


def test_overwrite_replaces_the_clip(tmp_path):
    run(tmp_path)
    with pytest.raises(ValueError, match="exists"):
        ic.import_clip(tmp_path / "frames", 2.0, tmp_path / "clips", "c")
    clip = ic.import_clip(tmp_path / "frames", 4.0, tmp_path / "clips", "c", overwrite=True)
    assert json.loads((clip / "frame_manifest.json").read_text())["fps_native"] == 4.0
    assert not list((tmp_path / "clips").glob(".*"))


@pytest.mark.parametrize("text, match", [
    ("id,name,r,g\n1,A,1,2\n", "lacks b"),
    ("id,name,r,g,b\n", "lists no class"),
    ("id,name,r,g,b\nx,A,1,2,3\n", "integers"),
    ("id,name,r,g,b\n1,A,1,2,300\n", "outside 0 to 255"),
    ("id,name,r,g,b\n70000,A,1,2,3\n", "outside 0 to 65535"),
    ("id,name,r,g,b\n1,A,1,2,3\n1,B,4,5,6\n", "id 1 is given twice"),
    ("id,name,r,g,b\n1,A,1,2,3\n2,B,1,2,3\n", "given twice"),
    ("id,name,r,g,b,instrument\n1,A,1,2,3,yes\n", "instrument must be 0 or 1"),
])
def test_refuses_a_bad_class_table(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        ic.read_class_table(class_csv(tmp_path, text))


def test_refuses_fewer_than_two_frames(tmp_path):
    with pytest.raises(ValueError, match="at least two"):
        run(tmp_path, frames_dir=frames_dir(tmp_path, n=1))


def test_refuses_frames_of_different_sizes(tmp_path):
    with pytest.raises(ValueError, match="the first frame is"):
        run(tmp_path, frames_dir=frames_dir(tmp_path, n=2, sizes=[(W, H), (W + 2, H)]))


def test_refuses_two_images_with_one_stem(tmp_path):
    d = frames_dir(tmp_path, n=2)
    cv2.imwrite(str(d / "t000.jpg"), np.zeros((H, W, 3), np.uint8))
    with pytest.raises(ValueError, match="share the stem t000"):
        run(tmp_path, frames_dir=d)


def test_refuses_a_mask_without_its_frame(tmp_path):
    with pytest.raises(ValueError, match="no frame has the stem of zzz.png"):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"zzz.png": id_mask()}), encoding="id",
            classes_csv=class_csv(tmp_path))


def test_refuses_a_lossy_mask(tmp_path):
    d = masks_dir(tmp_path, {})
    cv2.imwrite(str(d / "t000.jpg"), id_mask())
    with pytest.raises(ValueError, match="must be a PNG"):
        run(tmp_path, masks_dir=d, encoding="id", classes_csv=class_csv(tmp_path))


def test_refuses_an_id_the_table_does_not_list(tmp_path):
    with pytest.raises(ValueError, match=r"ids \[7\] are not in the class table"):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": id_mask(right=7)}), encoding="id",
            classes_csv=class_csv(tmp_path))


def test_refuses_a_colour_the_table_does_not_list(tmp_path):
    rgb = np.full((H, W, 3), (5, 6, 7), np.uint8)
    with pytest.raises(ValueError, match=r"colours \[\(7, 6, 5\)\]"):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": rgb}), encoding="rgb",
            classes_csv=class_csv(tmp_path))


def test_refuses_an_id_mask_of_three_channels(tmp_path):
    with pytest.raises(ValueError, match="one channel or a palette"):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": np.zeros((H, W, 3), np.uint8)}),
            encoding="id", classes_csv=class_csv(tmp_path))


def test_refuses_a_mask_of_another_size(tmp_path):
    with pytest.raises(ValueError, match="but its frame is"):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": np.ones((H, W + 1), np.uint8)}),
            encoding="id", classes_csv=class_csv(tmp_path))


@pytest.mark.parametrize("kw", [
    dict(masks_dir="m", encoding="id"),
    dict(classes_csv="c"),
    dict(masks_dir="m", encoding="png", classes_csv="c"),
])
def test_refuses_masks_without_their_encoding_and_table(tmp_path, kw):
    with pytest.raises(ValueError, match="masks need both"):
        run(tmp_path, **kw)


def test_refuses_a_rate_that_is_not_positive(tmp_path):
    with pytest.raises(ValueError, match="fps must be positive"):
        run(tmp_path, fps=0)


def test_a_failed_import_leaves_no_clip(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, masks_dir=masks_dir(tmp_path, {"t000.png": id_mask(right=7)}), encoding="id",
            classes_csv=class_csv(tmp_path))
    assert not (tmp_path / "clips" / "c").exists()
