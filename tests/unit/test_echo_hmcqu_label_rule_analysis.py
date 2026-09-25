"""Unit tests for the HMC-QU label-rule analysis calculations (synthetic manifest, no dataset needed)."""

import pandas as pd
import pytest

from src.data_ingestion.echo_hmcqu_label_rule_analysis import (
    EXCLUDED_DISCORDANT,
    EXCLUDED_SINGLE_VIEW,
    UNDEFINED,
    disagreement_patterns,
    label_all,
    patient_label,
    rule_summary,
    wilson_half_width,
)


def _row(a4, a2):
    return pd.Series({"a4c_available": a4 is not None, "a4c_video_label": a4 or "",
                      "a2c_available": a2 is not None, "a2c_video_label": a2 or ""})


@pytest.mark.parametrize("a4,a2,expected", [
    ("MI", "MI", ("MI", "MI", "MI", "MI")),
    ("MI", "non-MI", ("MI", "MI", "non-MI", EXCLUDED_DISCORDANT)),
    ("non-MI", "MI", ("non-MI", "MI", "non-MI", EXCLUDED_DISCORDANT)),
    ("non-MI", "non-MI", ("non-MI", "non-MI", "non-MI", "non-MI")),
    ("MI", None, ("MI", "MI", UNDEFINED, EXCLUDED_SINGLE_VIEW)),
    ("non-MI", None, ("non-MI", UNDEFINED, "non-MI", EXCLUDED_SINGLE_VIEW)),
    (None, "MI", (UNDEFINED, "MI", UNDEFINED, EXCLUDED_SINGLE_VIEW)),
])
def test_rules_three_valued_logic(a4, a2, expected):
    row = _row(a4, a2)
    assert tuple(patient_label(row, r) for r in "ABCD") == expected


def _manifest():
    pairs = [("MI", "MI"), ("MI", "non-MI"), ("non-MI", "MI"), ("non-MI", "non-MI"), ("MI", None), (None, "MI")]
    rows = []
    for i, (a4, a2) in enumerate(pairs):
        r = _row(a4, a2).to_dict()
        r.update(patient_id=f"P{i}", label_agreement=("DISAGREE" if a4 and a2 and a4 != a2 else "AGREE"))
        rows.append(r)
    return pd.DataFrame(rows)


def test_rule_summary_counts_are_exact():
    man = _manifest()
    s = rule_summary(man, label_all(man)).set_index("rule")
    assert (s.loc["A", "MI"], s.loc["A", "non_MI"], s.loc["A", "undefined_or_excluded"]) == (3, 2, 1)
    assert (s.loc["B", "MI"], s.loc["B", "non_MI"], s.loc["B", "undefined_or_excluded"]) == (5, 1, 0)
    assert (s.loc["C", "MI"], s.loc["C", "non_MI"], s.loc["C", "undefined_or_excluded"]) == (1, 3, 2)
    assert (s.loc["D", "MI"], s.loc["D", "non_MI"], s.loc["D", "undefined_or_excluded"]) == (1, 1, 4)
    assert s.loc["D", "excluded_discordant"] == 2 and s.loc["D", "discordant_excluded"] == 2
    assert s.loc["A", "discordant_included"] == 2 and s.loc["A", "labelled_a4c_only"] == 1
    assert s.loc["C", "labelled_a2c_only"] == 0
    for r in "ABCD":
        assert s.loc[r, "MI"] + s.loc[r, "non_MI"] + s.loc[r, "undefined_or_excluded"] == len(man)


def test_disagreement_patterns():
    dis = pd.DataFrame([
        {"a4c_video_label": "MI", "a2c_video_label": "non-MI", "a4c_mi_segments": 1, "a2c_mi_segments": 0,
         "a4c_segment_labels": "SEG3=MI;SEG9=non-MI", "a2c_segment_labels": "SEG4=non-MI;SEG10=non-MI"},
        {"a4c_video_label": "non-MI", "a2c_video_label": "MI", "a4c_mi_segments": 0, "a2c_mi_segments": 2,
         "a4c_segment_labels": "SEG3=non-MI;SEG9=non-MI", "a2c_segment_labels": "SEG4=MI;SEG10=MI"},
    ])
    p = disagreement_patterns(dis)
    assert p["direction"] == {"A4C_MI_A2C_nonMI": 1, "A4C_nonMI_A2C_MI": 1}
    assert (p["single_segment"], p["multiple_segments"]) == (1, 1)
    assert p["mi_segment_frequency_by_direction"]["A4C_nonMI_A2C_MI"] == {"SEG4": 1, "SEG10": 1}


def test_wilson_half_width_shrinks_with_n():
    assert wilson_half_width(0.5, 57) > wilson_half_width(0.5, 105) > 0
