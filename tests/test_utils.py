from src.utils import load_dataset


def test_load_dataset_shape():
    df = load_dataset()
    assert "target" in df.columns
    assert len(df) > 0
    assert df["target"].nunique() == 2
