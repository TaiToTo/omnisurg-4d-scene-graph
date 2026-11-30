"""Mark the pixels on the seam between two labelled regions, which a scene graph leaves out of its nodes.

Back-projected, a pixel on the join between two regions often takes a depth
between the two surfaces and floats between them in the point cloud.
`class_boundary_mask` finds these pixels from the labels alone, so it also
finds a seam between two regions at the same depth. numpy only.
"""

import numpy as np

# The 8 neighbours of a pixel, as (row, column) offsets.
_NEIGHBOURS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


def class_boundary_mask(id_map: np.ndarray, valid: np.ndarray | None = None, dilate: int = 1) -> np.ndarray:
    """Return the pixels that have a neighbour of another label, grown by `dilate` pixels.

    Args:
        id_map: (H, W) integer labels.
        valid: (H, W) bool, the pixels to consider. A pixel outside it is no
            seam and makes no seam of its neighbour, so a region does not
            gain a seam against a hole in the depth. None considers every pixel.
        dilate: how many pixels to grow the seam by, within `valid`, to cover
            the blend of several pixels around a join. 0 grows nothing.

    Returns:
        (H, W) bool, True on a seam.

    Raises:
        ValueError: `id_map` is not 2-D, or `valid` has another shape.
    """
    id_map = np.asarray(id_map)
    if id_map.ndim != 2:
        raise ValueError(f"id_map must be 2-D (H, W); got shape {id_map.shape}")
    H, W = id_map.shape
    keep = np.ones((H, W), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if keep.shape != (H, W):
        raise ValueError(f"valid has shape {keep.shape}; the labels have {(H, W)}")

    # Mark the pixels outside `valid`, and those past the border, with two values no label takes. They are made
    # in int64: below the smallest label of an unsigned map, the subtraction would wrap onto a real label.
    labels = id_map.astype(np.int64)
    invalid = int(labels.min()) - 1 if labels.size else 0
    border = invalid - 1
    marked = np.where(keep, labels, invalid)
    pad = np.full((H + 2, W + 2), border, dtype=np.int64)
    pad[1:-1, 1:-1] = marked

    seam = np.zeros((H, W), dtype=bool)
    for dy, dx in _NEIGHBOURS:
        neighbour = pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        seam |= keep & (marked != invalid) & (neighbour != border) & (neighbour != invalid) & (neighbour != marked)
    if dilate > 0:
        seam = _dilate(seam, dilate) & keep
    return seam


def _dilate(mask: np.ndarray, times: int) -> np.ndarray:
    """Grow a bool mask to its 8 neighbours, `times` times."""
    H, W = mask.shape
    out = mask
    for _ in range(times):
        pad = np.zeros((H + 2, W + 2), dtype=bool)
        pad[1:-1, 1:-1] = out
        grown = out.copy()
        for dy, dx in _NEIGHBOURS:
            grown |= pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
        out = grown
    return out
