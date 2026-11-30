"""Build one frame's regions as the viewer reads them, from a label map on the depth's grid.

The labels may be a dataset's classes or a tracker's instances: the `LabelTable` names and colours
them. `vertex_seg` holds one label per point of the frame's cloud, in the cloud's order, which is the
order of the valid depth pixels. The image and the colours of the labels are kept for every pixel, for
the viewer's 2D panel. numpy only.
"""

import numpy as np

from surgical_core.viewer.labels import LabelTable
from surgical_core.viewer.palette import BACKGROUND_COLOR
from surgical_core.viewer.provenance import Provenance

# `vertex_seg` is stored as int16.
_INT16 = np.iinfo(np.int16)


def build_seg_frame(id_map: np.ndarray, rgb: np.ndarray, valid_flat: np.ndarray, table: LabelTable,
                    provenance: Provenance, track: str) -> dict:
    """Return one frame's regions: the image, the colour of each pixel's label, the classes and each point's label.

    Args:
        id_map: (H, W) integer labels, 0 for background, on the depth's grid.
        rgb: (H, W, 3) uint8 image at the same size.
        valid_flat: (H * W,) bool, the pixels the cloud holds a point for.
        table: names and colours the labels.
        provenance: where the labels came from.
        track: the track's name.

    Returns:
        `width`, `height`, `src_colors`, `seg_colors`, `classes` (id, name, colour and pixel centroid of
        each label present), `vertex_seg`, `track` and `provenance`.

    Raises:
        ValueError: the image or `valid_flat` is of another size than the labels, or a label at a valid
            pixel does not fit in int16, which would wrap it onto another label.
    """
    H, W = id_map.shape
    flat = id_map.reshape(-1)
    if rgb.shape[:2] != (H, W):
        raise ValueError(f"rgb resolution {rgb.shape[:2]} must match id_map {(H, W)}")
    if valid_flat.shape != (H * W,):
        raise ValueError(f"valid_flat {valid_flat.shape} must be ({H * W},)")

    # Take one label per point of the cloud, in the order the cloud stores its points.
    labels = flat[valid_flat]
    if labels.size and (int(labels.min()) < _INT16.min or int(labels.max()) > _INT16.max):
        raise ValueError(f"labels from {labels.min()} to {labels.max()} do not fit in int16")
    vertex_seg = labels.astype(np.int16)

    # Colour every pixel by its label, and list each label present with its centroid in the image.
    seg_colors = np.empty((H * W, 3), dtype=np.float64)
    seg_colors[:] = BACKGROUND_COLOR
    classes = []
    for cid in table.present_ids(id_map):
        col = table.color(cid)
        seg_colors[flat == cid] = col
        ys, xs = np.where(id_map == cid)
        classes.append({"id": cid, "name": table.name(cid), "color": col,
                        "centroid": [float(xs.mean()), float(ys.mean())]})

    return {
        "width": W,
        "height": H,
        "src_colors": rgb.reshape(-1, 3).astype(int).tolist(),
        "seg_colors": seg_colors.tolist(),
        "classes": classes,
        "vertex_seg": vertex_seg.tolist(),
        "track": track,
        "provenance": provenance.to_dict(),
    }
