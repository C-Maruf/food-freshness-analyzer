import cv2
import numpy as np
import pytest

from freshness import darkspot


def fruit(spot_radius: int = 0) -> np.ndarray:
    """An orange disc on a white background, optionally with a brown spot."""
    img = np.full((300, 300, 3), 245, np.uint8)
    cv2.circle(img, (150, 150), 110, (30, 140, 240), -1)  # BGR orange
    if spot_radius:
        cv2.circle(img, (130, 140), spot_radius, (20, 40, 70), -1)  # dark brown
    return img


def test_clean_fruit_has_almost_no_spots():
    r = darkspot.analyze(fruit())
    assert r.ratio < 0.01
    assert r.fruit_pixels > 0


def test_detects_a_dark_spot():
    r = darkspot.analyze(fruit(spot_radius=25))
    assert r.count == 1
    # spot area / disc area = 25^2 / 110^2 ~ 0.052
    assert 0.03 < r.ratio < 0.08


def test_bigger_spot_means_more_coverage():
    assert darkspot.analyze(fruit(40)).ratio > darkspot.analyze(fruit(20)).ratio


def test_mask_matches_input_size_and_marks_spot():
    img = fruit(spot_radius=25)
    r = darkspot.analyze(img)
    assert r.mask.shape == img.shape[:2]
    assert r.mask[140, 130] == 2      # centre of the spot
    assert r.mask[5, 5] == 0          # background corner
    assert r.mask[150, 220] == 1      # healthy skin


def test_handles_non_contiguous_input():
    img = fruit(25)[:, ::-1]  # flipped view: negative stride
    assert darkspot.analyze(img).count == 1


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        darkspot.analyze(np.zeros((10, 10), np.uint8))
