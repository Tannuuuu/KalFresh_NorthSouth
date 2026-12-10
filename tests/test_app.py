import os

import pytest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.mark.bundle
def test_app_renders_sample():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    pred = at.session_state["prediction"]
    assert "ripening_stage" in pred
    assert "error" not in pred
