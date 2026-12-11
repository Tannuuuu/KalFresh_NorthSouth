"""
features.py - Colour and texture features from one avocado photo.

Pipeline for every image (training and inference use the same code):
1. prepare_image: segment on a copy with the longest side SEGMENT_LONG_SIDE, crop the
   fruit bounding box plus padding from the original, pad to square with the median
   background colour, resize to IMAGE_SIZE and segment again.
2. normalise_colour: if the background is neutral and bright, scale each BGR channel
   so the background matches the training background reference.
3. extract_features: colour statistics (RGB, HSV with circular hue, true CIELAB),
   colour indices, dark-skin share, spread statistics and texture inside the eroded
   fruit mask.

`refs` (built from training images by dataset.build_feature_refs and stored in the
model bundle) holds: ref_lab (mean CIELAB of Stage 1 training fruit), bg_ref_bgr
(training background colour) and delta_e_p99 (scale for the colour-change map).
"""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

from config import (
    BG_MIN_FRAC, BG_MIN_V, COLOUR_MAP_ALPHA, CROP_PAD_FRAC, DARK_A_MIN, DARK_EXR_MIN,
    DARK_L_MAX, FLESH_B_MIN, FLESH_L_MIN, ERODE_KSIZE, GLCM_LEVELS, IMAGE_SIZE, MASK_MAX_FRAC, MASK_MIN_FRAC,
    SEG_BLUR_KSIZE, SEG_BRIGHT_BG, SEG_CORNER_PX, SEG_MIN_CONTOUR_FRAC, SEG_MORPH_KSIZE,
    SEGMENT_LONG_SIDE,
)

BACKGROUND_WARNING = "Background not neutral; colour-based results may be less reliable."

FEATURE_NAMES = [
    'mean_r', 'mean_g', 'mean_b', 'std_r', 'std_g', 'std_b',
    'norm_r', 'norm_g', 'norm_b',
    'exg', 'exr', 'ndci', 'rg_ratio',
    'h_mean', 'h_std', 's_mean', 's_std', 'v_mean', 'v_std',
    'l_mean', 'l_std', 'a_mean', 'a_std', 'b_mean', 'b_std',
    'chroma', 'delta_e',
    'browning_ratio', 'color_decay_index',
    'dark_skin_pct', 'p10_l', 'p25_l', 'p90_a', 'heterogeneity_index',
    'glcm_contrast', 'glcm_homogeneity', 'glcm_energy', 'laplacian_var'
]

EPS = 1e-6


def load_image(img_or_path) -> np.ndarray:
    """Return a 3-channel uint8 BGR image from a path or an array (grey/BGRA accepted)."""
    if isinstance(img_or_path, str):
        img = cv2.imread(img_or_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not read image at {img_or_path}")
        return img
    img = np.asarray(img_or_path)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def to_lab(img_bgr: np.ndarray) -> np.ndarray:
    """True CIELAB: L* 0-100, a*/b* signed (float32)."""
    return cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def segment_fruit(img: np.ndarray) -> tuple:
    """
    Otsu segmentation of the fruit. Returns (mask uint8 0/255, ok) where ok means the
    fruit covers between MASK_MIN_FRAC and MASK_MAX_FRAC of the image.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (SEG_BLUR_KSIZE, SEG_BLUR_KSIZE), 0)

    c = SEG_CORNER_PX
    corners = [blurred[:c, :c], blurred[:c, -c:], blurred[-c:, :c], blurred[-c:, -c:]]
    is_bright_bg = float(np.mean([np.mean(x) for x in corners])) > SEG_BRIGHT_BG
    mode = cv2.THRESH_BINARY_INV if is_bright_bg else cv2.THRESH_BINARY
    _, mask = cv2.threshold(blurred, 0, 255, mode + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SEG_MORPH_KSIZE, SEG_MORPH_KSIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        largest = max(cnts, key=cv2.contourArea)
        solid = np.zeros_like(mask)
        cv2.drawContours(solid, [largest], -1, 255, -1)
        if np.mean(solid > 0) > SEG_MIN_CONTOUR_FRAC:
            mask = solid

    frac = float(np.mean(mask > 0))
    return mask, bool(MASK_MIN_FRAC <= frac <= MASK_MAX_FRAC)


def prepare_image(img: np.ndarray) -> tuple:
    """
    Crop the fruit keeping its aspect ratio. Returns (img IMAGE_SIZE², mask, ok).
    When the first segmentation fails, returns the plain resized image and ok=False.
    """
    h, w = img.shape[:2]
    scale = SEGMENT_LONG_SIDE / max(h, w)
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    small_mask, ok = segment_fruit(small)
    if not ok:
        return cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA), small_mask, False

    ys, xs = np.where(small_mask > 0)
    y0, y1 = ys.min() / scale, (ys.max() + 1) / scale
    x0, x1 = xs.min() / scale, (xs.max() + 1) / scale
    pad_y, pad_x = (y1 - y0) * CROP_PAD_FRAC, (x1 - x0) * CROP_PAD_FRAC
    y0, y1 = int(max(0, np.floor(y0 - pad_y))), int(min(h, np.ceil(y1 + pad_y)))
    x0, x1 = int(max(0, np.floor(x0 - pad_x))), int(min(w, np.ceil(x1 + pad_x)))
    crop = img[y0:y1, x0:x1]

    bg_pixels = small[small_mask == 0]
    bg_colour = np.median(bg_pixels, axis=0) if len(bg_pixels) else np.median(small.reshape(-1, 3), axis=0)
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    square = np.empty((side, side, 3), np.uint8)
    square[:] = np.round(bg_colour).astype(np.uint8)
    oy, ox = (side - ch) // 2, (side - cw) // 2
    square[oy:oy + ch, ox:ox + cw] = crop

    out = cv2.resize(square, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    mask, ok = segment_fruit(out)
    return out, mask, ok


def measure_background(img: np.ndarray, mask: np.ndarray) -> tuple:
    """Return (background share, median background BGR or None, median background HSV value)."""
    bg = mask == 0
    frac = float(np.mean(bg))
    if not bg.any():
        return frac, None, 0.0
    bg_bgr = np.median(img[bg].astype(np.float32), axis=0)
    v = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][bg]))
    return frac, bg_bgr, v


def background_is_neutral(frac: float, v: float) -> bool:
    return frac >= BG_MIN_FRAC and v >= BG_MIN_V


def normalise_colour(img: np.ndarray, mask: np.ndarray, bg_ref_bgr) -> tuple:
    """
    White-reference correction. Returns (image, warnings). Each BGR channel is scaled so
    the background median equals bg_ref_bgr; skipped with a warning if the background
    is too small or too dark.
    """
    frac, bg_bgr, v = measure_background(img, mask)
    if bg_bgr is None or not background_is_neutral(frac, v):
        return img, [BACKGROUND_WARNING]
    gain = np.asarray(bg_ref_bgr, np.float32) / np.maximum(bg_bgr, 1.0)
    out = np.clip(np.round(img.astype(np.float32) * gain), 0, 255).astype(np.uint8)
    return out, []


def circular_hue_stats(h: np.ndarray) -> tuple:
    """Circular mean and std of OpenCV hue (0-179); both returned in the same units."""
    theta = np.deg2rad(np.asarray(h, np.float64) * 2.0)
    s, c = np.mean(np.sin(theta)), np.mean(np.cos(theta))
    mean = (np.rad2deg(np.arctan2(s, c)) % 360.0) / 2.0
    r = float(np.clip(np.hypot(s, c), 1e-12, 1.0))
    std = np.rad2deg(np.sqrt(-2.0 * np.log(r))) / 2.0
    return float(mean), float(std)


def dark_skin_mask(lab: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Per pixel: L* < DARK_L_MAX or (a* > DARK_A_MIN and ExR > DARK_EXR_MIN), ExR = 1.4r - g."""
    total = rgb.sum(axis=1) + EPS
    exr_pixel = 1.4 * rgb[:, 0] / total - rgb[:, 1] / total
    return (lab[:, 0] < DARK_L_MAX) | ((lab[:, 1] > DARK_A_MIN) & (exr_pixel > DARK_EXR_MIN))


def eroded_mask(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ERODE_KSIZE, ERODE_KSIZE))
    return cv2.erode(mask, kernel, iterations=1) > 0


def texture_features(gray: np.ndarray, inner: np.ndarray) -> dict:
    """GLCM (fruit-only, averaged over 4 angles) and Laplacian variance inside `inner`."""
    q = (gray.astype(np.int32) * GLCM_LEVELS // 256 + 1).astype(np.uint8)
    q[~inner] = 0
    glcm = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=GLCM_LEVELS + 1, symmetric=True, normed=False)
    glcm = glcm[1:, 1:, :, :].astype(np.float64)
    glcm /= np.maximum(glcm.sum(axis=(0, 1), keepdims=True), EPS)
    lap = cv2.Laplacian(gray, cv2.CV_64F)[inner]
    return {
        'glcm_contrast': float(graycoprops(glcm, 'contrast').mean()),
        'glcm_homogeneity': float(graycoprops(glcm, 'homogeneity').mean()),
        'glcm_energy': float(graycoprops(glcm, 'energy').mean()),
        'laplacian_var': float(lap.var()) if lap.size else 0.0,
    }


def pixel_delta_e(lab_pixels: np.ndarray, ref_lab) -> np.ndarray:
    return np.sqrt(((lab_pixels - np.asarray(ref_lab, np.float32)) ** 2).sum(axis=-1))


def prepare_and_normalise(img_or_path, refs: dict, normalise: bool = True) -> tuple:
    """Load, crop and (optionally) normalise. Returns (img, mask, ok, warnings)."""
    img = load_image(img_or_path)
    prepared, mask, ok = prepare_image(img)
    if not ok:
        return prepared, mask, False, []
    warnings = []
    if normalise:
        prepared, warnings = normalise_colour(prepared, mask, refs["bg_ref_bgr"])
    return prepared, mask, True, warnings


def compute_features(img: np.ndarray, mask: np.ndarray, ref_lab) -> dict:
    """All FEATURE_NAMES for a prepared (and normalised) image and its fruit mask."""
    fruit = mask > 0
    bgr = img[fruit].astype(np.float32)
    b, g, r = bgr[:, 0], bgr[:, 1], bgr[:, 2]
    mean_r, mean_g, mean_b = float(r.mean()), float(g.mean()), float(b.mean())
    total = mean_r + mean_g + mean_b + EPS
    norm_r, norm_g, norm_b = mean_r / total, mean_g / total, mean_b / total
    exg = float(2.0 * norm_g - norm_r - norm_b)
    exr = float(1.4 * norm_r - norm_g)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[fruit].astype(np.float32)
    h_mean, h_std = circular_hue_stats(hsv[:, 0])

    lab = to_lab(img)[fruit]
    l_ch, a_ch, b_ch = lab[:, 0], lab[:, 1], lab[:, 2]
    l_mean, a_mean, b_mean = float(l_ch.mean()), float(a_ch.mean()), float(b_ch.mean())
    l_std, a_std = float(l_ch.std()), float(a_ch.std())
    ref = np.asarray(ref_lab, np.float64)

    # Colour indices: exg (excess green), exr (excess red), ndci (green-red normalised
    # difference), rg_ratio, browning_ratio (exr relative to exg).
    # Statistics: color_decay_index (a* shift from the Stage 1 reference, divided by L*),
    # heterogeneity_index (product of L* and a* spreads), percentiles of L* and a*.
    # dark_skin_pct: share of fruit pixels that are dark and not green (normal Hass skin
    # darkening, not decay). Texture (texture_features): GLCM statistics and laplacian_var
    # (fine texture: variance of the Laplacian inside the eroded mask).
    feats = {
        'mean_r': mean_r, 'mean_g': mean_g, 'mean_b': mean_b,
        'std_r': float(r.std()), 'std_g': float(g.std()), 'std_b': float(b.std()),
        'norm_r': norm_r, 'norm_g': norm_g, 'norm_b': norm_b,
        'exg': exg, 'exr': exr,
        'ndci': float((mean_g - mean_r) / (mean_g + mean_r + EPS)),
        'rg_ratio': float(mean_r / (mean_g + EPS)),
        'h_mean': h_mean, 'h_std': h_std,
        's_mean': float(hsv[:, 1].mean()), 's_std': float(hsv[:, 1].std()),
        'v_mean': float(hsv[:, 2].mean()), 'v_std': float(hsv[:, 2].std()),
        'l_mean': l_mean, 'l_std': l_std, 'a_mean': a_mean, 'a_std': a_std,
        'b_mean': b_mean, 'b_std': float(b_ch.std()),
        'chroma': float(np.hypot(a_mean, b_mean)),
        'delta_e': float(np.sqrt((l_mean - ref[0]) ** 2 + (a_mean - ref[1]) ** 2 + (b_mean - ref[2]) ** 2)),
        'browning_ratio': float(exr / (exg + 0.5)),
        'color_decay_index': float((a_mean - ref[1]) / (l_mean + EPS)),
        'dark_skin_pct': float(dark_skin_mask(lab, bgr[:, ::-1]).mean() * 100.0),
        'p10_l': float(np.percentile(l_ch, 10)),
        'p25_l': float(np.percentile(l_ch, 25)),
        'p90_a': float(np.percentile(a_ch, 90)),
        'heterogeneity_index': float(l_std * a_std / 100.0),
    }
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    feats.update(texture_features(gray, eroded_mask(mask)))
    return {k: feats[k] for k in FEATURE_NAMES}


def flesh_share(img: np.ndarray, mask: np.ndarray) -> float:
    """Share of fruit pixels that are pale and yellow like avocado flesh (L* > FLESH_L_MIN, b* > FLESH_B_MIN)."""
    lab = to_lab(img)[mask > 0]
    if not len(lab):
        return 0.0
    return float(np.mean((lab[:, 0] > FLESH_L_MIN) & (lab[:, 2] > FLESH_B_MIN)))


def extract_features(img_or_path, refs: dict, normalise: bool = True) -> dict:
    """
    Returns {"ok", "features" (dict in FEATURE_NAMES order, or None), "warnings",
    "mask_fraction", "flesh_share"}. ok is False when the fruit is not found in the image.
    """
    img, mask, ok, warnings = prepare_and_normalise(img_or_path, refs, normalise)
    frac = float(np.mean(mask > 0))
    if not ok:
        return {"ok": False, "features": None, "warnings": [], "mask_fraction": frac, "flesh_share": 0.0}
    return {
        "ok": True,
        "features": compute_features(img, mask, refs["ref_lab"]),
        "warnings": warnings,
        "mask_fraction": frac,
        "flesh_share": flesh_share(img, mask),
    }


def generate_colour_change_map(img_or_path, refs: dict) -> np.ndarray:
    """
    RGB overlay of per-pixel CIELAB ΔE from the fresh reference, on fruit pixels only.
    Fixed scale: 0 → 0 and refs['delta_e_p99'] → 255 (no per-image min-max).
    """
    img, mask, ok, _ = prepare_and_normalise(img_or_path, refs)
    if not ok:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    de = pixel_delta_e(to_lab(img), refs["ref_lab"])
    level = np.clip(de / max(float(refs["delta_e_p99"]), EPS), 0.0, 1.0)
    level = np.round(level * 255).astype(np.uint8)
    level[mask == 0] = 0
    heat = cv2.applyColorMap(level, cv2.COLORMAP_JET)
    overlay = img.copy()
    fruit = mask > 0
    overlay[fruit] = cv2.addWeighted(img[fruit], 1 - COLOUR_MAP_ALPHA, heat[fruit], COLOUR_MAP_ALPHA, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
