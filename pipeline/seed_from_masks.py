"""Write a clip's seed regions from its own mask, one region per class, for the tracking stage's `--seed-labels`.

The seed frame is the one the tracking stage's rule picks: the centre frame
for `both_ways_from_centre`, the first for `forward_from_first`. That frame
must have a mask in `seg_masks/`. The mask is resampled to DA3's grid, the
nearest pixel, and each class becomes one region whose id is the class id;
background becomes -1. The tracking stage then carries the user's classes
through the clip, and the export stage names each tracked region after the
class it was seeded from.

Usage:
    python -m pipeline.seed_from_masks --input-dir /path/to/clips --seeds-root /path/to/seeds \\
        --rule both_ways_from_centre [--clips <clip> ...] [--overwrite]
    python -m pipeline.track ... --seed-labels /path/to/seeds --sam-input rgb --track-base rgb
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pipeline.track import BUNDLE, RULES, window

MANIFEST = "frame_manifest.json"
BACKGROUND_ID = 0


def seed_from_mask(clip_dir: Path, seeds_root: Path, rule: str, overwrite: bool = False) -> Path:
    """Write the seed regions of one clip and return the file.

    Raises:
        FileNotFoundError: the clip has no DA3 bundle, or no mask on the seed frame.
        ValueError: the seed file exists and `overwrite` is false, or the mask holds no class.
    """
    # Find the seed frame and DA3's grid.
    if not (clip_dir / BUNDLE).is_file():
        raise FileNotFoundError(f"{clip_dir.name} has no {BUNDLE}; run the depth stage first")
    with np.load(clip_dir / BUNDLE) as z:
        n, h, w = z["depth"].shape
    _, seed, _ = window(rule, n)
    out = seeds_root / clip_dir.name / f"label_{seed:04d}.npy"
    if out.exists() and not overwrite:
        raise ValueError(f"{out} exists; pass --overwrite to replace it")

    # Read the seed frame's mask and resample it to DA3's grid.
    mask_path = clip_dir / "seg_masks" / f"{seed:06d}_class.png"
    if not mask_path.is_file():
        raise FileNotFoundError(f"{clip_dir.name}: rule {rule} seeds frame {seed}, which has no mask "
                                f"({mask_path.name}); give that frame a mask or choose the other rule")
    with Image.open(mask_path) as im:
        ids = np.array(im).astype(np.int64)
    ids = cv2.resize(ids.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
    labels = np.where(ids == BACKGROUND_ID, -1, ids)
    if not (labels >= 0).any():
        raise ValueError(f"{mask_path}: the mask holds no class on DA3's grid")

    # Write the regions.
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, labels)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--input-dir", type=Path, required=True, help="directory that holds the clips")
    ap.add_argument("--seeds-root", type=Path, required=True, help="where to write <clip>/label_NNNN.npy")
    ap.add_argument("--rule", choices=RULES, required=True, help="the rule the tracking stage will run")
    ap.add_argument("--clips", nargs="+", help="clip names; every clip under --input-dir by default")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    names = a.clips or sorted(p.parent.name for p in a.input_dir.glob(f"*/{MANIFEST}"))
    if not names:
        raise SystemExit(f"no clip under {a.input_dir}")
    failed = []
    for name in names:
        try:
            print(f"{name}: {seed_from_mask(a.input_dir / name, a.seeds_root, a.rule, a.overwrite)}")
        except (FileNotFoundError, ValueError) as e:
            print(f"{name}: failed: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(names)} clip(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
