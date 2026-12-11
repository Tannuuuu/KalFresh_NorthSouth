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


@pytest.mark.dataset
@pytest.mark.bundle
def test_home_stage_cards_show_full_names():
    from streamlit.testing.v1 import AppTest

    from config import GROUP_NAMES

    at = AppTest.from_file(APP, default_timeout=180).run()
    html = " ".join(el.proto.body for el in at.get("html"))
    assert "{GROUP_NAMES" not in html
    for name in GROUP_NAMES.values():
        assert name in html
