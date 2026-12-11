import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_readme_metrics_in_sync():
    from scripts.sync_readme_metrics import END, START, metrics_block

    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert START in readme and END in readme
    between = readme.split(START, 1)[1].split(END, 1)[0]
    assert between == metrics_block()


def test_license_and_dataset_note():
    assert os.path.exists(os.path.join(ROOT, "LICENSE"))
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    assert "10.17632/3xd9n945v8" in readme
    assert "Xavier" in readme
