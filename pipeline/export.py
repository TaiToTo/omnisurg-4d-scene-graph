"""Run the export stage: turn a track's labels and DA3's depth into the regions and scene graphs the viewer reads.

`pipeline.export_labels` reads the track's labels: a dataset's or a user's GT classes, or the regions a
tracking condition carried. For each labelled frame the stage writes `pc_vis/seg_frame_NNNN__<track>.json`, one
label per point of the frame's DA3 cloud, and, for a frame with a foreground label,
`pc_vis/graph_frame_NNNN__<track>.json`. It folds the scene graphs into
`pc_vis/temporal_graph__<track>.json`, and records a tracked track's condition in
`pc_vis/track_source__<track>.json`. The files go to a hidden directory first, and replace an earlier
run's only once every one is written. `docs/pipeline.md` lists what the stage refuses.

Usage:
    python -m pipeline.export --input-dir /path/to/clips --clips <clip> ... --track atlas_gt|annotation [--overwrite]
    python -m pipeline.export --input-dir /path/to/clips --clips <clip> ... --track sam3d|sam3d_edge|gt_tracked \\
        --tracks-root /path/to/tracks --tag track_rgb_<tag> [--overwrite]
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from pipeline.export_labels import (
    ANNOTATION_SEEDED_TRACK, ANNOTATION_TRACKS, SEED_INPUTS, annotation_labels, annotation_seeded_labels,
    seeded_labels)
from surgical_core.geometry.valid import valid_depth_mask
from surgical_core.viewer.glb import read_point_cloud_glb
from surgical_core.viewer.graph_frame import build_graph_frame
from surgical_core.viewer.provenance import ANCHOR, Provenance, seeded
from surgical_core.viewer.seg_frame import build_seg_frame
from surgical_core.viewer.temporal_graph import build_temporal_graph

TRACKS = (*ANNOTATION_TRACKS, *SEED_INPUTS, ANNOTATION_SEEDED_TRACK)
# The tracks that show a tracking condition, which `--tracks-root` and `--tag` name.
CONDITION_TRACKS = (*SEED_INPUTS, ANNOTATION_SEEDED_TRACK)
MANIFEST = "frame_manifest.json"
BUNDLE = Path("exports", "mini_npz", "results.npz")
# The keys of a manifest frame that a graph through time would put on its timeline, which is not built.
TIMELINE_KEYS = ("phase", "triplets", "tools_present")


def read_clip(clip_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Return a clip's manifest, and the depth, intrinsics and extrinsics of each of its frames.

    Raises:
        FileNotFoundError: the clip has no manifest or no depth bundle.
        ValueError: one of these:
            - the manifest's frames are not `seq_idx` 0 to N - 1 in order, N being the bundle's depth maps
            - the bundle does not hold one intrinsics and one extrinsics per depth map
            - a frame records a phase, a triplet or a tool, which the graph through time would leave out
    """
    manifest_path, npz_path = clip_dir / MANIFEST, clip_dir / BUNDLE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{clip_dir.name} has no {MANIFEST}")
    if not npz_path.is_file():
        raise FileNotFoundError(f"{clip_dir.name} has no {BUNDLE}; run the depth stage first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(npz_path) as npz:
        depth, K, E = npz["depth"], npz["intrinsics"], npz["extrinsics"]
    n = len(depth)
    if not (len(K) == len(E) == n):
        raise ValueError(f"{clip_dir.name}: {n} depth maps, {len(K)} intrinsics and {len(E)} extrinsics")
    frames = manifest.get("frames", [])
    if [f.get("seq_idx") for f in frames] != list(range(n)):
        raise ValueError(f"{clip_dir.name}: the manifest's frames are not seq_idx 0 to {n - 1}, the bundle's "
                         f"{n} depth maps, in order")
    annotated = [f["seq_idx"] for f in frames if any(f.get(k) for k in TIMELINE_KEYS)]
    if annotated:
        raise ValueError(f"{clip_dir.name}: frames {annotated[:5]} record a phase, a triplet or a tool, which the "
                         "graph through time does not hold")
    return manifest, depth, K, E


def read_rgb(clip_dir: Path, i: int, shape: tuple[int, int]) -> np.ndarray:
    """Return frame `i`'s image as RGB, resized to the depth's (H, W) for the viewer's 2D panel.

    Raises:
        FileNotFoundError: the image is missing or cannot be read.
    """
    path = clip_dir / "input_images" / f"{i:06d}.png"
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"{path} is missing or cannot be read")
    return cv2.cvtColor(cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def overlays(pc_vis: Path, track: str) -> list[Path]:
    """Return the files of `pc_vis` that the stage writes for `track`."""
    own = re.compile(rf"(?:(?:seg|graph)_frame_\d+|temporal_graph|track_source)__{re.escape(track)}\.json")
    return sorted(p for p in pc_vis.iterdir() if own.fullmatch(p.name)) if pc_vis.is_dir() else []


def track_source(label_dir: Path, track: str, n_labels: int, seed_info: dict) -> dict:
    """Return the record of the condition a tracked track shows: its directory, its tag and its seed's record."""
    return dict(track=track, label_dir=os.path.abspath(label_dir), variant=label_dir.name, n_labels=n_labels,
                seed_info=seed_info)


def _write_json(path: Path, obj, **kwargs) -> None:
    kwargs = kwargs or {"separators": (",", ":")}
    path.write_text(json.dumps(obj, **kwargs), encoding="utf-8")


def export_clip(clip_dir: Path, track: str, tracks_root: Path | None = None, tag: str | None = None,
                overwrite: bool = False) -> int:
    """Write one clip's overlays of one track into its `pc_vis/`, and return the number of labelled frames.

    Args:
        clip_dir: the clip.
        track: one of `TRACKS`.
        tracks_root: where a tracked track's conditions are; its labels are `<tracks_root>/<clip>/<tag>`.
        tag: the condition's directory name under each clip.
        overwrite: replace the track's overlays an earlier run wrote.

    Raises:
        FileNotFoundError: the clip lacks a file the stage reads: a manifest, a depth bundle, an image, or
            the cloud of a labelled frame; or a reader of `pipeline.export_labels` finds no labels.
        ValueError: one of these:
            - the clip holds overlays of the track and `overwrite` is false
            - `read_clip`, a reader of `pipeline.export_labels` or a builder refuses the clip
            - an annotation track's dataset is not the clip's
            - a labelled frame has no `glb_centroid`, or its cloud holds another number of points than
              the frame has valid depth pixels
            - no labelled frame has a foreground label, so the track has no scene graph
    """
    # Refuse an earlier run's overlays, then read the clip.
    pc_vis = clip_dir / "pc_vis"
    earlier = overlays(pc_vis, track)
    if earlier and not overwrite:
        raise ValueError(f"{clip_dir.name} holds {len(earlier)} {track} overlays; pass --overwrite to replace them")
    manifest, depth, K, E = read_clip(clip_dir)
    shape = depth.shape[1:]

    # Read the track's labels, and say where each frame's came from.
    record = None
    if track in ANNOTATION_TRACKS:
        dataset = manifest.get("dataset", "cholecseg8k")
        if dataset != ANNOTATION_TRACKS[track]:
            raise ValueError(f"{clip_dir.name}: the {track} track shows {ANNOTATION_TRACKS[track]}'s annotation, "
                             f"and the clip is {dataset}")
        frames = annotation_labels(clip_dir, manifest, shape)
        provenance = {fl.frame: Provenance(track, ANCHOR) for fl in frames}
    elif track in CONDITION_TRACKS:
        label_dir = Path(tracks_root) / clip_dir.name / tag
        labels = (seeded_labels(label_dir, track, len(depth), shape) if track in SEED_INPUTS
                  else annotation_seeded_labels(label_dir, clip_dir, manifest, len(depth), shape))
        frames = labels.frames
        provenance = {fl.frame: seeded(track, fl.frame, labels.seed_frame) for fl in frames}
        record = track_source(label_dir, track, len(frames), labels.seed_info)
    else:
        raise ValueError(f"unknown track {track!r}; one of {', '.join(TRACKS)}")

    # Write each labelled frame's regions and scene graph into a hidden directory.
    partial = pc_vis / f".export__{track}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    try:
        graphs = {}
        for fl in frames:
            i = fl.frame
            cloud = pc_vis / f"frame_{i:04d}.glb"
            centroid = manifest["frames"][i].get("glb_centroid")
            if not cloud.is_file():
                raise FileNotFoundError(f"{clip_dir.name}: frame {i} is labelled but has no {cloud.name}")
            if centroid is None:
                raise ValueError(f"{clip_dir.name}: frame {i} is labelled but has no glb_centroid; "
                                 "run the point-cloud stage first")
            # The regions: one label per point of the cloud, which holds the frame's valid depth pixels in order.
            seg = build_seg_frame(fl.id_map, read_rgb(clip_dir, i, shape), valid_depth_mask(depth[i]).reshape(-1),
                                  fl.table, provenance[i], track)
            n_points = len(read_point_cloud_glb(cloud))
            if n_points != len(seg["vertex_seg"]):
                raise ValueError(f"{clip_dir.name}: {cloud.name} holds {n_points} points, and the frame has "
                                 f"{len(seg['vertex_seg'])} pixels of valid depth")
            _write_json(partial / f"seg_frame_{i:04d}__{track}.json", seg)
            # The scene graph, written only for a frame with a foreground label.
            graph = build_graph_frame(fl.id_map, depth[i], K[i], E[i], np.asarray(centroid, np.float64), fl.table,
                                      provenance[i], track)
            if graph["nodes"]:
                _write_json(partial / f"graph_frame_{i:04d}__{track}.json", graph)
                graphs[i] = graph
        if not graphs:
            raise ValueError(f"{clip_dir.name}: no labelled frame has a foreground label, so {track} has no "
                             "scene graph")
        # The graph through time, and the condition a tracked track shows.
        _write_json(partial / f"temporal_graph__{track}.json", build_temporal_graph(graphs, track))
        if record is not None:
            _write_json(partial / f"track_source__{track}.json", record, ensure_ascii=False, indent=1)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    # Replace the earlier run's overlays with the new ones.
    for p in earlier:
        p.unlink()
    for p in sorted(partial.iterdir()):
        p.replace(pc_vis / p.name)
    partial.rmdir()
    return len(frames)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", required=True, help="The directory that holds the clips.")
    ap.add_argument("--clips", nargs="+", required=True, help="Clip directories under --input-dir.")
    ap.add_argument("--track", required=True, choices=TRACKS,
                    help="The labels to export: a dataset's GT masks (atlas_gt), a user's own masks (annotation), "
                         "or a tracking condition whose seed was cut from normals (sam3d) or normals with edges "
                         "(sam3d_edge), or taken from the clip's own mask (gt_tracked).")
    ap.add_argument("--tracks-root", help="Where each clip's conditions are. Needed for a tracking condition.")
    ap.add_argument("--tag", help="The condition's directory name under each clip, track_<track-base>_<tag>. "
                                  "Needed for a tracking condition.")
    ap.add_argument("--overwrite", action="store_true", help="Replace the track's overlays an earlier run wrote.")
    args = ap.parse_args()
    given = [a for a in (args.tracks_root, args.tag) if a]
    if len(given) != (2 if args.track in CONDITION_TRACKS else 0):
        raise SystemExit(f"--tracks-root and --tag name a tracking condition: {', '.join(CONDITION_TRACKS)} need both, "
                         f"{', '.join(ANNOTATION_TRACKS)} reads the clip's GT masks and takes neither")
    # Find the clips first: a mistyped clip name fails here, not halfway through the run.
    root = Path(args.input_dir)
    missing = [c for c in args.clips if not (root / c / MANIFEST).is_file()]
    if missing:
        raise SystemExit(f"no clip (a directory with {MANIFEST}) at: {', '.join(missing)}")
    # Run every clip, even after one fails, list the failures and exit non-zero.
    failed = []
    for name in args.clips:
        print(name)
        try:
            n = export_clip(root / name, args.track, args.tracks_root, args.tag, args.overwrite)
            print(f"  {n} labelled frame(s) of {args.track}")
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(args.clips)} clip(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
