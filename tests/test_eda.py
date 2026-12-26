import pandas as pd

from aurascan.eda import REQUIRED_COLUMNS, validate_metadata


def _valid_frame():
    return pd.DataFrame({
        "lesion_id": ["L1", "L2"],
        "image_id": ["I1", "I2"],
        "dx": ["nv", "mel"],
        "dx_type": ["histo", "follow_up"],
        "age": [45, 60],
        "sex": ["male", "female"],
        "localization": ["back", "arm"],
    })


def test_valid_metadata_has_no_issues():
    assert validate_metadata(_valid_frame()) == []


def test_missing_required_column_is_reported():
    frame = _valid_frame().drop(columns=["lesion_id"])
    assert any("lesion_id" in issue for issue in validate_metadata(frame))


def test_duplicate_image_id_is_reported():
    frame = _valid_frame()
    frame.loc[1, "image_id"] = "I1"
    assert any("duplicate" in issue for issue in validate_metadata(frame))


def test_unknown_label_is_reported():
    frame = _valid_frame()
    frame.loc[0, "dx"] = "unknown"
    assert any("Unexpected" in issue for issue in validate_metadata(frame))
