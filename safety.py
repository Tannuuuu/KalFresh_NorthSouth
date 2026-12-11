"""
safety.py - Small input-safety helpers used by the Streamlit app.
"""

import html
import io

from PIL import Image

from config import MAX_UPLOAD_MEGAPIXELS


def esc(text) -> str:
    """HTML-escape any string before it is inserted into st.html."""
    return html.escape(str(text), quote=True)


def image_too_large(data: bytes) -> bool:
    """True if the image header says width × height exceeds MAX_UPLOAD_MEGAPIXELS, or cannot be read.
    Only the header is read; the pixels are not decoded."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            w, h = img.size
    except Exception:
        return True
    return w * h > MAX_UPLOAD_MEGAPIXELS * 1e6
