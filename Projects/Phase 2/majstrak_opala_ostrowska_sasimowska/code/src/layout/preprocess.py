"""Image preprocessing before OCR of headline crops."""
import cv2
import numpy as np


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray, strength: int = 10) -> np.ndarray:
    """Non-local means: removes paper grain and speckle, keeps letter edges."""
    return cv2.fastNlMeansDenoising(gray, None, h=strength, templateWindowSize=7,
                                    searchWindowSize=21)


def enhance_contrast(gray: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE: local contrast, so faded and dark parts of a page both become readable."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def binarize(gray: np.ndarray, block: int = 51, c: int = 15) -> np.ndarray:
    """Adaptive (local) threshold: copes with uneven lighting and yellowed paper."""
    block = block if block % 2 else block + 1
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, c)


def preprocess(img: np.ndarray, steps=("gray", "denoise", "contrast")) -> np.ndarray:
    """Apply the chosen steps in a fixed order: gray, denoise, contrast, binarize."""
    out = to_gray(img)
    if "denoise" in steps:
        out = denoise(out)
    if "contrast" in steps:
        out = enhance_contrast(out)
    if "binarize" in steps:
        out = binarize(out)
    return out


def crop(img: np.ndarray, box, pad: int = 4) -> np.ndarray:
    """Crop (x, y, w, h) with a small margin, clipped to the image."""
    x, y, w, h = (int(round(v)) for v in box)
    H, W = img.shape[:2]
    return img[max(0, y - pad):min(H, y + h + pad), max(0, x - pad):min(W, x + w + pad)]
