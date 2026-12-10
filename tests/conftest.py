import os

import pytest

import config

HAS_DATASET = os.path.isdir(config.DATASET_DIR)
HAS_BUNDLE = os.path.exists(config.MODEL_PATH)


def pytest_runtest_setup(item):
    if item.get_closest_marker("dataset") and not HAS_DATASET:
        pytest.skip("dataset folder not present")
    if item.get_closest_marker("bundle") and not HAS_BUNDLE:
        pytest.skip("model bundle not present")


@pytest.fixture(scope="session")
def heldout_df():
    from dataset import build_or_load_dataset, get_train_test_split

    df = build_or_load_dataset()
    _, test_df = get_train_test_split(df, test_ratio=config.TEST_RATIO, random_state=config.RANDOM_SEED)
    return test_df


@pytest.fixture(scope="session")
def heldout_image_path(heldout_df):
    row = heldout_df[heldout_df["Ripening Index Classification"] == 1].iloc[0]
    from evaluate import image_path_for

    return image_path_for(row["File Name"])
