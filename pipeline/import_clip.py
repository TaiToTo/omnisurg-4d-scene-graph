"""Import a user's own clip, frames and optional masks, into the clip directory the pipeline reads.

The frames are a directory of images whose names sort in time order. A mask
is a PNG with the stem of its frame, holding each pixel's class as an id or
as the colour the class table gives it. Masks may cover every frame or only
some. The class table is a CSV with the header `id,name,r,g,b`, and an
optional column `instrument` (1 for a tool the viewer can hide). Id 0 is
background. The clip's manifest records the class table, so the stages after
this one need nothing else from the user.

Usage:
    python -m pipeline.import_clip --frames /path/to/frames --fps 2 --out /path/to/clips --name my_clip \\
        [--masks /path/to/masks --mask-encoding id|rgb --classes classes.csv] \\
        [--dataset-name "My dataset"] [--procedure "Esophagectomy"] [--video case_01] [--overwrite]
"""

import argparse
import csv
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DATASET = "custom"
MANIFEST = "frame_manifest.json"
FRAME_SUFFIXES = (".png", ".jpg", ".jpeg")
# A mask must be lossless: JPEG compression changes the values at class borders into ids no class has.
MASK_SUFFIX = ".png"
MASK_ENCODINGS = ("id", "rgb")
# The PIL modes of a mask of each encoding: one channel of 8 or 16 bits or a palette, and three or four channels or
# a palette.
ID_MODES = ("L", "P", "I", "I;16")
RGB_MODES = ("RGB", "RGBA", "P")
CLASS_COLUMNS = ("id", "name", "r", "g", "b")
BACKGROUND_ID = 0


@dataclass(frozen=True)
class ClassEntry:
    """One row of the class table.

    Attributes:
        id: the class id a mask stores, 0 to 65535.
        name: the name in the legend and on the graph node.
        color: RGB, each in 0 to 255.
        instrument: a tool, which the viewer can hide from the cloud.
    """
    id: int
    name: str
    color: tuple[int, int, int]
    instrument: bool


def read_class_table(path: Path) -> list[ClassEntry]:
    """Read the class table CSV.

    Raises:
        ValueError: the header lacks a column of `CLASS_COLUMNS`, a cell is not a number where one is needed, an
            id or a colour is out of range or given twice, or `instrument` is neither 0 nor 1.
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    missing = [c for c in CLASS_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path}: the header lacks {', '.join(missing)}; it needs {','.join(CLASS_COLUMNS)}")
    entries, ids, colors = [], set(), set()
    for line, row in enumerate(rows, start=2):
        where = f"{path} line {line}"
        try:
            cid = int(row["id"])
            rgb = tuple(int(row[c]) for c in "rgb")
        except ValueError:
            raise ValueError(f"{where}: id, r, g and b must be integers") from None
        if not 0 <= cid <= 65535:
            raise ValueError(f"{where}: id {cid} is outside 0 to 65535")
        if not all(0 <= c <= 255 for c in rgb):
            raise ValueError(f"{where}: colour {rgb} is outside 0 to 255")
        instrument = (row.get("instrument") or "0").strip()
        if instrument not in ("0", "1"):
            raise ValueError(f"{where}: instrument must be 0 or 1, got {instrument!r}")
        if cid in ids:
            raise ValueError(f"{where}: id {cid} is given twice")
        # Two classes with one colour would make an RGB mask ambiguous.
        if rgb in colors:
            raise ValueError(f"{where}: colour {rgb} is given twice")
        ids.add(cid)
        colors.add(rgb)
        entries.append(ClassEntry(cid, row["name"].strip(), rgb, instrument == "1"))
    if not entries:
        raise ValueError(f"{path}: the class table lists no class")
    return entries


def list_frames(frames_dir: Path) -> list[Path]:
    """Return the frame images in name order.

    Raises:
        ValueError: the directory holds fewer than two images, or two images share a stem.
    """
    frames = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in FRAME_SUFFIXES)
    if len(frames) < 2:
        raise ValueError(f"{frames_dir}: {len(frames)} frame image(s); a clip needs at least two")
    stems = [p.stem for p in frames]
    twice = sorted({s for s in stems if stems.count(s) > 1})
    if twice:
        raise ValueError(f"{frames_dir}: two images share the stem {', '.join(twice)}")
    return frames


def match_masks(masks_dir: Path, frames: list[Path]) -> dict[int, Path]:
    """Return each mask by the index of the frame with its stem.

    Raises:
        ValueError: a file of the directory is not a PNG, a mask has no frame of its stem, or no mask is found.
    """
    index = {p.stem: i for i, p in enumerate(frames)}
    masks, orphans = {}, []
    for p in sorted(masks_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() != MASK_SUFFIX:
            raise ValueError(f"{p}: a mask must be a PNG, since a lossy format changes the class ids")
        if p.stem not in index:
            orphans.append(p.name)
            continue
        masks[index[p.stem]] = p
    if orphans:
        raise ValueError(f"{masks_dir}: no frame has the stem of {', '.join(orphans)}")
    if not masks:
        raise ValueError(f"{masks_dir}: no mask")
    return masks


def read_frame(path: Path) -> np.ndarray:
    """Read a frame as a BGR image of three channels.

    Raises:
        ValueError: OpenCV cannot read the image.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"{path}: cannot be read as an image")
    return img


def decode_mask(path: Path, encoding: str, classes: list[ClassEntry]) -> np.ndarray:
    """Read a mask into an (H, W) array of class ids.

    Id 0 is background whether the table lists it or not. In an RGB mask, black is id 0 unless the table gives
    black to a class. An id mask may be a palette PNG, whose pixels are the ids; PIL keeps them, where OpenCV
    would expand them to the palette's colours.

    Raises:
        ValueError: the image does not have the channels of its encoding, or holds an id or a colour that the
            class table does not list.
    """
    try:
        with Image.open(path) as im:
            mode = im.mode
            img = np.array(im.convert("RGB") if encoding == "rgb" and mode == "P" else im)
    except OSError:
        raise ValueError(f"{path}: cannot be read as an image") from None
    known = {c.id for c in classes} | {BACKGROUND_ID}
    if encoding == "id":
        if mode not in ID_MODES:
            raise ValueError(f"{path}: an id mask has one channel or a palette, this one is PIL mode {mode}")
        unknown = sorted(int(v) for v in np.unique(img) if int(v) not in known)
        if unknown:
            raise ValueError(f"{path}: ids {unknown} are not in the class table")
        return img.astype(np.int64)
    if mode not in RGB_MODES:
        raise ValueError(f"{path}: an RGB mask has three channels or a palette, this one is PIL mode {mode}")
    rgb = img[:, :, :3].astype(np.int64)
    key = (rgb[:, :, 0] << 16) | (rgb[:, :, 1] << 8) | rgb[:, :, 2]
    lut = {0: BACKGROUND_ID} | {(r << 16) | (g << 8) | b: c.id for c in classes for r, g, b in [c.color]}
    values, inverse = np.unique(key, return_inverse=True)
    unknown = [((int(v) >> 16) & 255, (int(v) >> 8) & 255, int(v) & 255) for v in values if int(v) not in lut]
    if unknown:
        raise ValueError(f"{path}: colours {unknown} are not in the class table")
    return np.array([lut[int(v)] for v in values], np.int64)[inverse].reshape(key.shape)


def write_png(path: Path, img: np.ndarray) -> None:
    """Write a PNG.

    Raises:
        RuntimeError: OpenCV reports the write failed. It reports a failure only by returning False.
    """
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"cannot write {path}")


def import_clip(frames_dir: Path, fps: float, out: Path, name: str, masks_dir: Path | None = None,
                encoding: str | None = None, classes_csv: Path | None = None, dataset_name: str = "Custom",
                procedure: str = "", video: str = "", overwrite: bool = False) -> Path:
    """Write one clip from a user's frames and masks, and return its directory.

    Raises:
        ValueError: `fps` is not positive; masks are given without an encoding or a class table, or a class
            table without masks; the clip exists and `overwrite` is false; or a check of `read_class_table`,
            `list_frames`, `match_masks`, `read_frame` or `decode_mask` fails, or a frame or a mask differs in
            size from the first frame.
    """
    # Check the arguments before anything is read.
    if not fps > 0:
        raise ValueError(f"fps must be positive, got {fps}")
    if (masks_dir is None) != (classes_csv is None) or (masks_dir is not None and encoding not in MASK_ENCODINGS):
        raise ValueError("masks need both --mask-encoding (id or rgb) and --classes, and --classes needs masks")
    target = out / name
    if target.exists() and not overwrite:
        raise ValueError(f"{target} exists; pass --overwrite to replace it")

    # Read the frames, the class table and the masks, and check their sizes.
    frames = list_frames(frames_dir)
    images = [read_frame(p) for p in frames]
    h, w = images[0].shape[:2]
    for p, img in zip(frames, images):
        if img.shape[:2] != (h, w):
            raise ValueError(f"{p}: {img.shape[1]}x{img.shape[0]}, but the first frame is {w}x{h}")
    classes = read_class_table(classes_csv) if classes_csv else []
    masks = {}
    if masks_dir is not None:
        for i, p in match_masks(masks_dir, frames).items():
            m = decode_mask(p, encoding, classes)
            if m.shape != (h, w):
                raise ValueError(f"{p}: {m.shape[1]}x{m.shape[0]}, but its frame is {w}x{h}")
            masks[i] = m

    # Write the clip into a hidden directory, then move it in, so a failure leaves no half clip.
    partial = out / f".{name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    (partial / "input_images").mkdir(parents=True)
    try:
        for i, img in enumerate(images):
            write_png(partial / "input_images" / f"{i:06d}.png", img)
        if masks:
            (partial / "seg_masks").mkdir()
            dtype = np.uint8 if max(c.id for c in classes) <= 255 else np.uint16
            for i, m in masks.items():
                write_png(partial / "seg_masks" / f"{i:06d}_class.png", m.astype(dtype))
        manifest = dict(
            dataset=DATASET, dataset_name=dataset_name, procedure=procedure, video=video, fps_native=fps,
            src_size=[w, h], out_size=[w, h], background_id=BACKGROUND_ID,
            classes=[dict(id=c.id, name=c.name, color=list(c.color), instrument=c.instrument) for c in classes],
            frames=[dict(seq_idx=i, source=p.name, timestamp_sec=i / fps, has_gt=i in masks)
                    for i, p in enumerate(frames)],
            n_frames=len(frames),
        )
        with open(partial / MANIFEST, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    partial.rename(target)
    return target


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--frames", type=Path, required=True, help="directory of frame images, in name order")
    ap.add_argument("--fps", type=float, required=True, help="frames per second of the given frames")
    ap.add_argument("--out", type=Path, required=True, help="directory that holds the clips")
    ap.add_argument("--name", required=True, help="the clip's name, its directory under --out")
    ap.add_argument("--masks", type=Path, help="directory of PNG masks, each with the stem of its frame")
    ap.add_argument("--mask-encoding", choices=MASK_ENCODINGS, help="id: a class id per pixel; rgb: its colour")
    ap.add_argument("--classes", type=Path, help="class table CSV: id,name,r,g,b[,instrument]")
    ap.add_argument("--dataset-name", default="Custom")
    ap.add_argument("--procedure", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    try:
        clip = import_clip(a.frames, a.fps, a.out, a.name, a.masks, a.mask_encoding, a.classes, a.dataset_name,
                           a.procedure, a.video, a.overwrite)
    except (ValueError, RuntimeError, OSError) as e:
        raise SystemExit(str(e)) from None
    print(f"wrote {clip}")


if __name__ == "__main__":
    main()
