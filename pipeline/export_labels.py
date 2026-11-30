"""Read the labels of each track the export stage writes, as label maps on the depth's grid.

`annotation_labels` reads a clip's GT masks as class ids, with the reader of the dataset its manifest
names, and the dataset's label table. `seeded_labels` reads a condition the tracking stage wrote,
renumbers its regions from 1 across its frames, and checks that its seed was cut from the input the
track's name says. `annotation_seeded_labels` reads a condition seeded from the clip's own mask, and
names each region after the class it covered on the seed frame.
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
from surgical_core.viewer.labels import LabelEntry, LabelTable, label_table, remap_to_instances
from surgical_core.viewer.palette import instance_color

# The track that shows each dataset's GT masks, by its name, and the dataset. `custom` is a user's own clip
# (`pipeline.import_clip`), whose manifest holds its class table.
ANNOTATION_TRACKS = {"atlas_gt": "atlas120k", "annotation": "custom"}
CUSTOM = "custom"
CUSTOM_GT_FLAG = "has_gt"
CUSTOM_MASK_SUFFIX = "_class.png"
BACKGROUND_ID = 0

# The track that shows a condition seeded from the clip's own mask, and the seed sources it reads: the tracking
# stage's `external` seeds, which `pipeline.seed_from_masks` writes, and the workbench's `gt` seeds.
ANNOTATION_SEEDED_TRACK = "gt_tracked"
ANNOTATION_SEED_SOURCES = ("external", "gt")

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
    if dataset == CUSTOM:
        return _custom_masks(clip_dir, manifest, shape)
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


def custom_label_table(manifest: dict, where: str) -> LabelTable:
    """Return the label table of a user's own clip, from the class table its manifest records; id 0 is background.

    Raises:
        ValueError: the manifest has no `classes` list, or `label_table` refuses an entry.
    """
    classes = manifest.get("classes")
    if not isinstance(classes, list):
        raise ValueError(f"{where}: a custom clip's manifest has no `classes` list")
    return label_table(((c["id"], c["name"], c["color"]) for c in classes if c["id"] != BACKGROUND_ID),
                       background_ids=(BACKGROUND_ID,))


def _custom_masks(clip_dir: Path, manifest: dict, shape: tuple[int, int]) -> list[FrameLabels]:
    """Read each mask of a user's own clip as class ids, and its label table from the manifest.

    Raises:
        ValueError: `custom_label_table` refuses the manifest; `evalkit.inputs.gt_frames` refuses the `has_gt`
            flags against the masks on disk; no frame has a mask; or a mask holds an id the table lacks.
    """
    table = custom_label_table(manifest, clip_dir.name)
    frames = manifest["frames"]
    path = {i: clip_dir / MASK_DIR / f"{i:06d}{CUSTOM_MASK_SUFFIX}" for i in range(len(frames))}
    with_mask = {i for i, p in path.items() if p.is_file()}
    gt = gt_frames(frames, CUSTOM_GT_FLAG, with_mask, clip_dir.name, anchored=False)
    if not gt:
        raise ValueError(f"{clip_dir.name}: no frame has a mask, so the clip has no annotation")
    known = set(table.entries) | table.background_ids
    out = []
    for i in gt:
        with Image.open(path[i]) as image:
            ids = np.array(image).astype(np.int32)
        unknown = sorted(int(v) for v in np.unique(ids) if int(v) not in known)
        if unknown:
            raise ValueError(f"{path[i]}: ids {unknown} are not in the manifest's class table")
        # Nearest neighbour: an id between two others would be a third class.
        out.append(FrameLabels(i, cv2.resize(ids, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
                               .astype(np.int64), table))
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
    info, seed = _seed_info(label_dir)
    if info.get("seed_source") != "sam":
        raise ValueError(f"{label_dir / SEED_INFO}: seed_source {info.get('seed_source')!r}; the {track} track "
                         "shows seeds the tracking stage cut with SAM")
    want = SEED_INPUTS[track]
    if info.get("sam_input") != want:
        other = [t for t, mode in SEED_INPUTS.items() if mode == info.get("sam_input")]
        raise ValueError(f"{label_dir / SEED_INFO}: the seed was cut from {info.get('sam_input')!r}, and the {track} "
                         f"track shows seeds cut from {want!r}" + (f"; the {other[0]} track shows it" if other else ""))
    frames, maps = _label_maps(label_dir, info, seed, n_frames, shape)

    # One id per tracked region across every frame, so a region keeps its id and its colour.
    remapped, table, _ = remap_to_instances(maps)
    return SeededLabels([FrameLabels(i, m, table) for i, m in zip(frames, remapped)], seed, info)


def annotation_seeded_labels(label_dir: Path, clip_dir: Path, manifest: dict, n_frames: int,
                             shape: tuple[int, int]) -> SeededLabels:
    """Read a condition seeded from the clip's own mask, and name each region after the class it covered.

    The names come from the clip's annotation on the seed frame (`annotation_labels`). The colours stay the
    regions' own, so two regions of one class stay apart through time.

    Raises:
        FileNotFoundError: no `seed_info.json` or no label map.
        ValueError: the seed is not of `ANNOTATION_SEED_SOURCES`, the seed frame has no annotation, or a check
            of `_seed_info`, `_label_maps` or `annotation_labels` fails.
    """
    info, seed = _seed_info(label_dir)
    if info.get("seed_source") not in ANNOTATION_SEED_SOURCES:
        raise ValueError(f"{label_dir / SEED_INFO}: seed_source {info.get('seed_source')!r}; the "
                         f"{ANNOTATION_SEEDED_TRACK} track shows seeds from a mask "
                         f"({', '.join(ANNOTATION_SEED_SOURCES)})")
    annotation = {fl.frame: fl for fl in annotation_labels(clip_dir, manifest, shape)}
    if seed not in annotation:
        raise ValueError(f"{clip_dir.name}: seed frame {seed} has no annotation, so its regions cannot be named")
    frames, maps = _label_maps(label_dir, info, seed, n_frames, shape)
    remapped, table, _ = remap_to_instances(maps)
    named = name_regions_by_class(remapped[frames.index(seed)], annotation[seed].id_map, annotation[seed].table,
                                  sorted(table.entries))
    return SeededLabels([FrameLabels(i, m, named) for i, m in zip(frames, remapped)], seed, info)


def name_regions_by_class(regions: np.ndarray, class_ids: np.ndarray, classes: LabelTable,
                          ids: list[int]) -> LabelTable:
    """Name each region after the foreground class that covers most of it, numbering the regions of one class.

    A region that covers only background keeps the name `obj N`. A class with one region gives its bare name;
    a class with several gives `<name> 1`, `<name> 2` in the order of the regions' ids. Each region keeps its
    instance colour.

    Args:
        regions: (H, W) region ids of the seed frame, 0 for background.
        class_ids: (H, W) class ids of the same frame, on the same grid.
        classes: the class ids' names.
        ids: the region ids to name.

    Raises:
        ValueError: the two maps differ in shape.
    """
    if regions.shape != class_ids.shape:
        raise ValueError(f"the regions {regions.shape} and the classes {class_ids.shape} are not on one grid")
    # The class that covers most of each region, or None for a region over background alone.
    cls_of: dict[int, int | None] = {}
    for i in ids:
        vals = class_ids[regions == i]
        fg = vals[[not classes.is_background(v) for v in vals]] if vals.size else vals
        if fg.size == 0:
            cls_of[i] = None
            continue
        uniq, counts = np.unique(fg, return_counts=True)
        cls_of[i] = int(uniq[int(np.argmax(counts))])
    # The names, numbered only where a class has several regions.
    per_class: dict[int | None, list[int]] = {}
    for i, c in cls_of.items():
        per_class.setdefault(c, []).append(i)
    entries = {}
    for i in ids:
        c = cls_of[i]
        if c is None:
            entries[int(i)] = LabelEntry(f"obj {int(i)}", instance_color(int(i)))
            continue
        siblings = per_class[c]
        name = classes.name(c) if len(siblings) == 1 else f"{classes.name(c)} {siblings.index(i) + 1}"
        entries[int(i)] = LabelEntry(name, instance_color(int(i)))
    return LabelTable(entries=entries, background_ids={0})


def _seed_info(label_dir: Path) -> tuple[dict, int]:
    """Return a condition's `seed_info.json` and its seed frame.

    Raises:
        FileNotFoundError: the condition has no `seed_info.json`.
        ValueError: `seed_frame` is not an integer.
    """
    info_path = label_dir / SEED_INFO
    if not info_path.is_file():
        raise FileNotFoundError(f"{label_dir} has no {SEED_INFO}, so where its seed came from is unknown")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    seed = info.get("seed_frame")
    if type(seed) is not int:
        raise ValueError(f"{info_path}: seed_frame {seed!r} is not an integer")
    return info, seed


def _label_maps(label_dir: Path, info: dict, seed: int, n_frames: int,
                shape: tuple[int, int]) -> tuple[list[int], list[np.ndarray]]:
    """Return a condition's labelled frames and their label maps.

    Raises:
        FileNotFoundError: no label map.
        ValueError: a file is not `label_NNNN.npy` of a frame of the clip; the labelled frames are not the
            `frames` the record lists; the seed frame is not among them; or a map is not an integer map of the
            depth's shape.
    """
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
        raise ValueError(f"{label_dir / SEED_INFO}: lists frames {info.get('frames')}, but {label_dir} labels {frames}")
    if seed not in frames:
        raise ValueError(f"{label_dir / SEED_INFO}: seed frame {seed} is not among the labelled frames")
    maps = []
    for i in frames:
        lab = np.load(paths[i])
        if lab.shape != shape or not np.issubdtype(lab.dtype, np.integer):
            raise ValueError(f"{paths[i]}: {lab.dtype} of shape {lab.shape}; the depth's grid is {shape}")
        maps.append(lab.astype(np.int64))
    return frames, maps
