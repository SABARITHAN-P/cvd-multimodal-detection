"""Unit tests for the HMC-QU manifest helpers (filename parsing, label rule, duplicate grouping)."""

import pytest

from src.core.exceptions import FeatureExtractionError
from src.data_ingestion.echo_hmcqu_manifest import (
    assign_duplicate_groups,
    parse_video_name,
    video_label_documented_rule,
)


@pytest.mark.parametrize("stem,pid,flag,token,space", [
    ("ES0001 _4CH_1", "ES000001", "", "4CH", True),
    ("ES00010_CH2_2", "ES000010", "", "CH2", False),
    ("ES000100 N_4CH_1", "ES000100", "N", "4CH", True),
    ("ES000174 n_4CH_1", "ES000174", "n", "4CH", True),
    ("ES000125_2CH_1", "ES000125", "", "2CH", False),
])
def test_parse_video_name(stem, pid, flag, token, space):
    parsed = parse_video_name(stem)
    assert parsed["patient_id"] == pid
    assert parsed["filename_flag"] == flag
    assert parsed["view_token"] == token
    assert parsed["name_has_space"] is space


def test_parse_video_name_rejects_unknown_pattern():
    with pytest.raises(FeatureExtractionError):
        parse_video_name("ES0001_PLAX_1")


def test_video_label_rule_any_mi_segment_makes_video_mi():
    assert video_label_documented_rule(["non-MI"] * 6) == "non-MI"
    assert video_label_documented_rule(["non-MI"] * 5 + ["MI"]) == "MI"
    assert video_label_documented_rule(["MI"] * 6) == "MI"


def test_video_label_rule_rejects_missing_segment():
    with pytest.raises(FeatureExtractionError):
        video_label_documented_rule(["non-MI"] * 5 + [None])


def test_duplicate_groups_link_by_file_or_decoded_content():
    def vid(vid_id, fmd5, cmd5):
        return {"video_id": vid_id, "file_md5": fmd5, "content_md5": cmd5}

    videos = [vid("a", "f1", "c1"), vid("b", "f1", "c1"), vid("c", "f2", "c2"), vid("d", "f3", "c2"), vid("e", "f4", "c4")]
    assign_duplicate_groups(videos)
    by_id = {v["video_id"]: v for v in videos}
    assert by_id["a"]["dup_group_id"] == by_id["b"]["dup_group_id"] != ""
    assert by_id["a"]["dup_match"] == "identical_file_bytes"
    assert by_id["c"]["dup_group_id"] == by_id["d"]["dup_group_id"] != ""
    assert by_id["c"]["dup_match"] == "identical_decoded_frames_only"
    assert by_id["e"]["dup_group_id"] == ""
