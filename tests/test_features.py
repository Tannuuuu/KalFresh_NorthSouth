import numpy as np
import pytest

REFS = {"ref_lab": [50.0, -10.0, 20.0], "bg_ref_bgr": [200.0, 200.0, 200.0], "delta_e_p99": 40.0}


def _synthetic_fruit(bg, seed=0):
    """Textured dark-green ellipse on the given background (H x W x 3 uint8)."""
    rng = np.random.default_rng(seed)
    h, w = 400, 300
    img = bg.copy()
    yy, xx = np.mgrid[0:h, 0:w]
    inside = ((yy - 200) / 150.0) ** 2 + ((xx - 150) / 100.0) ** 2 <= 1.0
    fruit_rng = np.random.default_rng(123)
    fruit = np.stack([
        40 + fruit_rng.integers(0, 30, (h, w)),
        90 + fruit_rng.integers(0, 40, (h, w)),
        50 + fruit_rng.integers(0, 30, (h, w)),
    ], axis=-1).astype(np.uint8)
    img[inside] = fruit[inside]
    return img


def test_lab_units():
    from features import to_lab

    lab = to_lab(np.full((2, 2, 3), 255, np.uint8))
    assert lab[..., 0].mean() == pytest.approx(100.0, abs=0.5)
    assert abs(lab[..., 1]).max() < 0.5
    assert abs(lab[..., 2]).max() < 0.5


def test_circular_hue():
    from features import circular_hue_stats

    mean, std = circular_hue_stats(np.array([175.0, 5.0]))
    assert min(mean, 180.0 - mean) < 1.0
    assert std < 10.0


def test_dark_skin_pixel_rule():
    from features import dark_skin_mask

    lab = np.array([[30.0, -20.0, 0.0], [60.0, 0.0, 0.0], [60.0, -20.0, 0.0], [60.0, 0.0, 0.0]])
    rgb = np.array([[10, 10, 10], [200, 50, 50], [200, 50, 50], [50, 200, 50]], dtype=np.float32)
    assert dark_skin_mask(lab, rgb).tolist() == [True, True, False, False]


def test_blank_white_not_found():
    from features import extract_features

    out = extract_features(np.full((300, 300, 3), 255, np.uint8), REFS)
    assert out["ok"] is False
    assert out["features"] is None


def test_full_frame_green_is_error():
    from features import extract_features

    img = np.zeros((400, 400, 3), np.uint8)
    img[:] = (40, 140, 60)
    img[:4, :] = img[-4:, :] = img[:, :4] = img[:, -4:] = 255
    assert extract_features(img, REFS)["ok"] is False


def test_deterministic():
    from features import extract_features

    img = _synthetic_fruit(np.full((400, 300, 3), 230, np.uint8))
    a = extract_features(img, REFS)
    b = extract_features(img.copy(), REFS)
    assert a["ok"] is True
    assert a["features"] == b["features"]


def test_texture_ignores_background():
    from features import extract_features

    plain = np.full((400, 300, 3), 230, np.uint8)
    noisy = (230 + np.random.default_rng(5).integers(-15, 16, (400, 300, 3))).astype(np.uint8)
    a = extract_features(_synthetic_fruit(plain), REFS, normalise=False)["features"]
    b = extract_features(_synthetic_fruit(noisy), REFS, normalise=False)["features"]
    for k in ("glcm_contrast", "glcm_homogeneity", "glcm_energy", "laplacian_var"):
        assert b[k] == pytest.approx(a[k], rel=0.01), k


def test_aspect_ratio_kept():
    from features import prepare_image

    img = _synthetic_fruit(np.full((400, 300, 3), 230, np.uint8))
    out, mask, ok = prepare_image(img)
    assert ok
    ys, xs = np.where(mask > 0)
    ratio = (ys.max() - ys.min() + 1) / (xs.max() - xs.min() + 1)
    assert ratio == pytest.approx(1.5, rel=0.08)


def test_normalise_neutral_background():
    from features import normalise_colour

    img = np.full((100, 100, 3), 100, np.uint8)
    img[:, :, 0] = 180  # bluish-white background
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 40:60] = 255
    out, warnings = normalise_colour(img, mask, [200.0, 200.0, 200.0])
    assert warnings == []
    assert out[0, 0].tolist() == [200, 200, 200]


def test_normalise_dark_background_warns():
    from features import BACKGROUND_WARNING, normalise_colour

    img = np.full((100, 100, 3), 40, np.uint8)
    mask = np.zeros((100, 100), np.uint8)
    out, warnings = normalise_colour(img, mask, [200.0, 200.0, 200.0])
    assert warnings == [BACKGROUND_WARNING]
    assert BACKGROUND_WARNING == "Background not neutral; colour-based results may be less reliable."
    assert np.array_equal(out, img)


def test_colour_change_map_shape():
    from features import generate_colour_change_map

    img = _synthetic_fruit(np.full((400, 300, 3), 230, np.uint8))
    out = generate_colour_change_map(img, REFS)
    assert out.ndim == 3 and out.shape[2] == 3


def test_feature_names_match_output():
    from features import FEATURE_NAMES, extract_features

    out = extract_features(_synthetic_fruit(np.full((400, 300, 3), 230, np.uint8)), REFS)
    assert list(out["features"]) == FEATURE_NAMES
    assert "dark_skin_pct" in FEATURE_NAMES and "decay_pct" not in FEATURE_NAMES
