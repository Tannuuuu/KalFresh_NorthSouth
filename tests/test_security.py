import io
import json
import os
import shutil

import pytest


@pytest.mark.bundle
def test_tampered_bundle_refused(tmp_path):
    from config import MODEL_PATH
    from predict import bundle_hash_path, load_bundle

    path = tmp_path / "model_bundle.joblib"
    shutil.copy(MODEL_PATH, path)
    shutil.copy(bundle_hash_path(MODEL_PATH), bundle_hash_path(str(path)))
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_bundle(str(path))


@pytest.mark.bundle
def test_missing_hash_refused(tmp_path):
    from config import MODEL_PATH
    from predict import load_bundle

    path = tmp_path / "model_bundle.joblib"
    shutil.copy(MODEL_PATH, path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_bundle(str(path))


@pytest.mark.bundle
def test_committed_bundle_hash_matches():
    from config import MODEL_PATH
    from predict import bundle_hash_path, file_sha256

    with open(bundle_hash_path(MODEL_PATH), encoding="utf-8") as f:
        assert f.read().split()[0] == file_sha256(MODEL_PATH)


def _png(w, h):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("1", (w, h)).save(buf, format="PNG")
    return buf.getvalue()


def test_megapixel_limit():
    from safety import image_too_large

    assert image_too_large(_png(6000, 5000)) is True
    assert image_too_large(_png(400, 300)) is False


def test_unreadable_header_is_too_large():
    from safety import image_too_large

    assert image_too_large(b"not an image") is True


def test_esc():
    from safety import esc

    assert esc('<b onclick="x">&') == "&lt;b onclick=&quot;x&quot;&gt;&amp;"


def test_devcontainer_and_streamlit_config():
    import tomllib

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dc = open(os.path.join(root, ".devcontainer", "devcontainer.json"), encoding="utf-8").read()
    assert "enableCORS" not in dc and "enableXsrfProtection" not in dc
    jsonc = "\n".join(line for line in dc.splitlines() if not line.strip().startswith("//"))
    assert json.loads(jsonc)["postAttachCommand"]["server"] == "streamlit run app.py"
    with open(os.path.join(root, ".streamlit", "config.toml"), "rb") as f:
        assert tomllib.load(f)["server"]["maxUploadSize"] == 10


def test_app_has_fixed_upload_error_and_no_temp_files():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(root, "app.py"), encoding="utf-8").read()
    assert "Error reading uploaded file: {e}" not in src
    assert "logging.exception" in src
    assert "NamedTemporaryFile" not in src
