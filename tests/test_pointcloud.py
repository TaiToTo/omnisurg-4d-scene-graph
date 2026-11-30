"""The seam between two labelled regions: where it is found, where it is not, and what it refuses."""

import numpy as np
import pytest

from surgical_core.pointcloud import class_boundary_mask


def halves(h=4, w=6, left=1, right=2, dtype=np.int32):
    ids = np.full((h, w), right, dtype=dtype)
    ids[:, : w // 2] = left
    return ids


def test_the_seam_is_the_two_columns_where_the_labels_meet():
    seam = class_boundary_mask(halves(), dilate=0)
    assert seam.any(axis=0).tolist() == [False, False, True, True, False, False]
    assert seam[:, 2:4].all()


def test_the_seam_grows_by_dilate_pixels():
    assert class_boundary_mask(halves(), dilate=1).any(axis=0).tolist() == [False, True, True, True, True, False]


def test_a_region_has_no_seam_against_a_hole_or_the_border():
    ids = np.ones((4, 6), np.int32)
    valid = np.ones((4, 6), bool)
    valid[1, 1] = False
    assert not class_boundary_mask(ids, valid=valid, dilate=0).any()
    # A pixel outside `valid` is no seam, even between two labels, and growing the seam does not reach it.
    ids, valid = halves(), np.ones((4, 6), bool)
    valid[0, 2] = False
    for dilate in (0, 1):
        seam = class_boundary_mask(ids, valid=valid, dilate=dilate)
        assert not seam[0, 2] and seam[1:, 2].all() and seam[:, 3].all()


def test_an_unsigned_map_keeps_its_largest_label():
    # Marking the holes with min - 1 in uint8 would wrap 0 - 1 onto 255, and the 255 region would read as holes.
    ids = halves(left=0, right=255, dtype=np.uint8)
    valid = np.ones(ids.shape, bool)
    valid[0, 0] = False
    assert class_boundary_mask(ids, valid=valid, dilate=0).any(axis=0).tolist() == [
        False, False, True, True, False, False]


def test_a_map_that_is_not_2d_or_a_mask_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="2-D"):
        class_boundary_mask(np.zeros((2, 3, 4), np.int32))
    with pytest.raises(ValueError, match="valid has shape"):
        class_boundary_mask(halves(), valid=np.ones((3, 3), bool))
