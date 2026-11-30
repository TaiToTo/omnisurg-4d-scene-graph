"""Read the labels of each track the export stage writes, as label maps on the depth's grid.

`annotation_labels` reads a clip's GT masks as class ids, with the reader of the dataset its manifest
names, and the dataset's label table. `seeded_labels` reads a condition the tracking stage wrote,
renumbers its regions from 1 across its frames, and checks that its seed was cut from the input the
track's name says.
"""

import json
import re
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from evalkit.classes import ClassTable, load_table
from evalkit.inputs import ANCHORED_DATASETS, GT_FLAG, MASK_DIR, MASK_SUFFIX, gt_frames
from surgical_core.viewer.gt_tables import label_table_of
from surgical_core.viewer.labels import LabelTable, remap_to_instances

# The track that shows each dataset's GT masks, by its name, and the dataset.
ANNOTATION_TRACKS = {"atlas_gt": "atlas120k"}

# The tracks that show a tracking condition's regions, by their name, and the input the seed was cut from.
SEED_INPUTS = {"sam3d": "normal", "sam3d_edge": "normal_edge"}

SEED_INFO = "seed_info.json"
_LABEL = re.compile(r"label_(\d+)\.npy")


class FrameLabels(NamedTuple):
    """One frame's labels.

    Attributes:
        frame: the frame's index in the clip.
        id_map: (H, W) integer labels on the depth's grid, 0 for background.
        table: the labels' names and colours.
    """
    frame: int
    id_map: np.ndarray
    table: LabelTable


class SeededLabels(NamedTuple):
    """A tracking condition's labels on each frame it covers, its seed frame and the seed's record."""
    frames: list[FrameLabels]
    seed_frame: int
    seed_info: dict


def annotation_labels(clip_dir: Path, manifest: dict, shape: tuple[int, int]) -> list[FrameLabels]:
    """Return the class-id map and the label table of each GT frame of a clip, by the dataset its manifest names.

    The manifest's `dataset` key picks the reader; a manifest without one belongs to CholecSeg8k. This is
    the one place that knows how a dataset stores its GT, so a dataset is added here.

    Args:
        clip_dir: the clip.
        manifest: its `frame_manifest.json`.
        shape: the depth's (H, W), which the masks are resized to.

    Raises:
        ValueError: the dataset has no reader here, or its reader refuses the clip.
        KeyError: a mask holds an id the dataset's class table does not have.
    """
    dataset = manifest.get("dataset", "cholecseg8k")
    if dataset == "atlas120k":
        return _class_masks(clip_dir, manifest, load_table("atlas120k"), shape)
    raise ValueError(f"{clip_dir.name}: no reader of the GT masks of dataset {dataset!r}; "
                     f"the export stage reads {', '.join(sorted(ANNOTATION_TRACKS.values()))}")


def _class_masks(clip_dir: Path, manifest: dict, table: ClassTable, shape: tuple[int, int]) -> list[FrameLabels]:
    """Read each GT mask of a clip through its dataset's class table, as the evaluator finds and reads it.

    The masks are drawn as stored: a `filled` class is drawn as background, not filled from its neighbours.

    Raises:
        ValueError: `evalkit.inputs.gt_frames` refuses the manifest's flags against the masks on disk, or no
            frame is a GT frame.
    """
    frames = manifest["frames"]
    suffix = MASK_SUFFIX[table.dataset]
    path = {i: clip_dir / MASK_DIR / f"{i:06d}{suffix}" for i in range(len(frames))}
    with_mask = {i for i, p in path.items() if p.is_file()}
    gt = gt_frames(frames, GT_FLAG[table.dataset], with_mask, clip_dir.name,
                   anchored=table.dataset in ANCHORED_DATASETS)
    if not gt:
        raise ValueError(f"{clip_dir.name}: no frame is a GT frame, so the clip has no {table.dataset} annotation")
    labels = label_table_of(table)
    out = []
    for i in gt:
        with Image.open(path[i]) as image:
            ids = table.mask_ids(image)
        # Nearest neighbour: an id between two others would be a third class.
        out.append(FrameLabels(i, cv2.resize(ids, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST), labels))
    return out


def seeded_labels(label_dir: Path, track: str, n_frames: int, shape: tuple[int, int]) -> SeededLabels:
    """Read a condition the tracking stage wrote, with its regions renumbered from 1 across frames.

    Args:
        label_dir: the condition's directory for one clip, `<tracks-root>/<clip>/<tag>`.
        track: a track of `SEED_INPUTS`.
        n_frames: the clip's number of frames.
        shape: the depth's (H, W).

    Raises:
        FileNotFoundError: no `seed_info.json` or no label map.
        ValueError: one of these:
            - the seed was not cut by the tracking stage's segmenter (`seed_source` other than `sam`)
            - the seed was cut from another input than the track's (`sam_input`)
            - `seed_frame` is not an integer among the labelled frames
            - a file is not named `label_NNNN.npy`, or names a frame outside the clip
            - the labelled frames are not the `frames` the record lists
            - a label map is not an integer map of the depth's shape
    """
    # The seed's record: the tracking stage's own segmenter cut it, from the input the track's name says.
    info_path = label_dir / SEED_INFO
    if not info_path.is_file():
        raise FileNotFoundError(f"{label_dir} has no {SEED_INFO}, so where its seed came from is unknown")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("seed_source") != "sam":
        raise ValueError(f"{info_path}: seed_source {info.get('seed_source')!r}; the {track} track shows seeds "
                         "the tracking stage cut with SAM")
    want = SEED_INPUTS[track]
    if info.get("sam_input") != want:
        other = [t for t, mode in SEED_INPUTS.items() if mode == info.get("sam_input")]
        raise ValueError(f"{info_path}: the seed was cut from {info.get('sam_input')!r}, and the {track} track shows "
                         f"seeds cut from {want!r}" + (f"; the {other[0]} track shows it" if other else ""))
    seed = info.get("seed_frame")
    if type(seed) is not int:
        raise ValueError(f"{info_path}: seed_frame {seed!r} is not an integer")

    # The label maps, by frame.
    paths = {}
    for p in sorted(label_dir.glob("label_*.npy")):
        m = _LABEL.fullmatch(p.name)
        if m is None or not 0 <= int(m.group(1)) < n_frames:
            raise ValueError(f"{label_dir}: {p.name} is not label_NNNN.npy of a frame from 0 to {n_frames - 1}")
        paths[int(m.group(1))] = p
    if not paths:
        raise FileNotFoundError(f"{label_dir} holds no label_NNNN.npy")
    frames = sorted(paths)
    if info.get("frames") != frames:
        raise ValueError(f"{info_path}: lists frames {info.get('frames')}, but {label_dir} labels {frames}")
    if seed not in frames:
        raise ValueError(f"{info_path}: seed frame {seed} is not among the labelled frames")
    maps = []
    for i in frames:
        lab = np.load(paths[i])
        if lab.shape != shape or not np.issubdtype(lab.dtype, np.integer):
            raise ValueError(f"{paths[i]}: {lab.dtype} of shape {lab.shape}; the depth's grid is {shape}")
        maps.append(lab.astype(np.int64))

    # One id per tracked region across every frame, so a region keeps its id and its colour.
    remapped, table, _ = remap_to_instances(maps)
    return SeededLabels([FrameLabels(i, m, table) for i, m in zip(frames, remapped)], seed, info)
