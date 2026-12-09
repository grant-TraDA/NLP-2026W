import cv2
import numpy as np

from src.layout.preprocess import binarize, crop, preprocess


def _page():
    img = np.full((400, 600), 230, np.uint8)
    for y in range(60, 360, 40):
        cv2.rectangle(img, (50, y), (550, y + 12), 20, -1)  # dark "text lines"
    return img


def test_preprocess_keeps_shape_and_gray():
    color = cv2.cvtColor(_page(), cv2.COLOR_GRAY2BGR)
    out = preprocess(color, steps=("gray", "denoise", "contrast", "binarize"))
    assert out.shape == (400, 600) and out.dtype == np.uint8
    assert set(np.unique(out)) <= {0, 255}


def test_binarize_separates_text_from_paper():
    b = binarize(_page())
    assert b[65, 300] == 0 and b[40, 300] == 255


def test_crop_is_clipped_to_image():
    img = _page()
    assert crop(img, (590, 390, 50, 50), pad=4).shape == (14, 14)
    assert crop(img, (10, 10, 20, 30), pad=0).shape == (30, 20)
