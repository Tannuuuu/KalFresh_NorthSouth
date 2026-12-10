import pytest


@pytest.mark.dataset
@pytest.mark.bundle
def test_predict_returns_dict(heldout_image_path):
    from predict import predict

    res = predict(heldout_image_path)
    assert isinstance(res, dict)
    assert res
