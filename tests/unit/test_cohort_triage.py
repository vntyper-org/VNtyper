"""Cohort triage view: caller agreement, confidence split, row order, coverage and provenance."""

import math
import re
from pathlib import Path

import pandas as pd
import pytest

from vntyper.cli import load_config
from vntyper.scripts import cohort_summary
from vntyper.scripts.cohort_categories import (
    caller_agreement,
    order_rows_by_category,
    positive_confidence_counts,
    sample_categories,
    unify_kestrel_result,
)
from vntyper.scripts.cohort_profiles import group_evidence_provenance
from vntyper.scripts.coverage_presentation import coverage_qc_summary

pytestmark = pytest.mark.unit

_KESTREL_LOGIC = {
    "rules": [
        {"conditions": {"Confidence": {"operator": "in", "value": ["High_Precision"]}}, "result": "High_Precision"},
        {"conditions": {"Confidence": {"operator": "in", "value": ["Low_Precision"]}}, "result": "Low_Precision"},
        {"conditions": {"Confidence": {"operator": "in", "value": ["Flagged"]}}, "result": "Low_Precision_flagged"},
    ],
    "default": "negative",
}

_ORDER = ["Positive", "Positive_Flagged", "Unestablished", "Negative"]


# --------------------------------------------------------------------------- caller_agreement


def test_caller_agreement_counts_every_pair_with_totals() -> None:
    kestrel = pd.Series({"a": "Positive", "b": "Positive", "c": "Negative", "d": "Positive_Flagged"})
    advntr = pd.Series({"a": "Positive", "b": "Negative", "c": "Negative", "d": "Positive"})

    table = caller_agreement(kestrel, advntr)

    assert table["columns"] == _ORDER
    assert [row["category"] for row in table["rows"]] == _ORDER
    assert table["rows"][0] == {"category": "Positive", "cells": [1, 0, 0, 1], "total": 2}
    assert table["rows"][1] == {"category": "Positive_Flagged", "cells": [1, 0, 0, 0], "total": 1}
    assert table["rows"][3] == {"category": "Negative", "cells": [0, 0, 0, 1], "total": 1}
    assert table["column_totals"] == [2, 0, 0, 2]
    assert table["total"] == 4


def test_caller_agreement_counts_a_sample_missing_on_one_side_as_unestablished() -> None:
    table = caller_agreement(pd.Series({"a": "Positive"}), pd.Series({"b": "Negative"}))

    assert table["rows"][0]["cells"] == [0, 0, 1, 0]
    assert table["rows"][2]["cells"] == [0, 0, 0, 1]
    assert table["total"] == 2


def test_caller_agreement_of_empty_series_is_all_zero() -> None:
    table = caller_agreement(pd.Series(dtype=str), pd.Series(dtype=str))

    assert table["total"] == 0
    assert all(row["cells"] == [0, 0, 0, 0] for row in table["rows"])


# ------------------------------------------------------------------ positive_confidence_counts


def test_positive_confidence_splits_positive_samples_by_precision() -> None:
    frame = pd.DataFrame(
        [
            {"Sample": "hi", "Confidence": "High_Precision"},
            {"Sample": "hi", "Confidence": "Low_Precision"},
            {"Sample": "lo", "Confidence": "Low_Precision"},
            {"Sample": "lo", "Confidence": "Flagged"},
            {"Sample": "flag", "Confidence": "Flagged"},
            {"Sample": "neg", "Confidence": "Nothing"},
        ]
    )
    original = frame.copy()

    assert positive_confidence_counts(frame, _KESTREL_LOGIC) == {"high": 1, "low": 1}
    pd.testing.assert_frame_equal(frame, original)


def test_positive_confidence_agrees_with_the_positive_category_count() -> None:
    frame = pd.DataFrame(
        [{"Sample": s, "Confidence": c} for s, c in [("a", "High_Precision"), ("b", "Low_Precision"), ("c", "Low")]]
    )
    counts = positive_confidence_counts(frame, _KESTREL_LOGIC)
    categories = sample_categories(frame, _KESTREL_LOGIC, unify_kestrel_result)

    assert counts["high"] + counts["low"] == int((categories == "Positive").sum())


def test_a_flagged_only_cohort_has_no_positive_confidence() -> None:
    frame = pd.DataFrame([{"Sample": "a", "Confidence": "Flagged"}])

    assert positive_confidence_counts(frame, _KESTREL_LOGIC) == {"high": 0, "low": 0}


@pytest.mark.parametrize("frame", [pd.DataFrame(), pd.DataFrame([{"Confidence": "High_Precision"}])])
def test_positive_confidence_without_rows_or_samples_is_zero(frame: pd.DataFrame) -> None:
    assert positive_confidence_counts(frame, _KESTREL_LOGIC) == {"high": 0, "low": 0}


# ---------------------------------------------------------------------- order_rows_by_category


def test_rows_are_ordered_calls_first_and_stable_within_a_category() -> None:
    frame = pd.DataFrame({"Sample": ["n1", "p1", "u1", "f1", "n2", "p2", "x"], "v": range(7)})
    categories = pd.Series(
        {"n1": "Negative", "n2": "Negative", "p1": "Positive", "p2": "Positive", "u1": "Unestablished"}
        | {"f1": "Positive_Flagged"}
    )
    original = frame.copy()

    ordered = order_rows_by_category(frame, categories)

    assert list(ordered["Sample"]) == ["p1", "p2", "f1", "u1", "n1", "n2", "x"]
    pd.testing.assert_frame_equal(frame, original)


def test_numeric_sample_names_are_matched_as_strings() -> None:
    frame = pd.DataFrame({"Sample": [1, 2]})

    ordered = order_rows_by_category(frame, pd.Series({"1": "Negative", "2": "Positive"}))

    assert list(ordered["Sample"]) == [2, 1]


def test_a_frame_without_samples_is_returned_as_an_unchanged_copy() -> None:
    frame = pd.DataFrame({"v": [2, 1]})

    ordered = order_rows_by_category(frame, pd.Series(dtype=str))

    pd.testing.assert_frame_equal(ordered, frame)
    assert ordered is not frame


# ------------------------------------------------------------------------- coverage_qc_summary


def test_coverage_summary_orders_known_statuses_then_unknown_ones() -> None:
    statuses = ["FAIL", "PASS", "FUTURE", None, math.nan, "", "  ", "REDUCED", "PASS", "NOT_EVALUATED"]

    summary = coverage_qc_summary(statuses)

    assert [(entry["status"], entry["count"]) for entry in summary] == [
        ("PASS", 2),
        ("REDUCED", 1),
        ("FAIL", 1),
        ("NOT_EVALUATED", 1),
        ("FUTURE", 1),
    ]
    assert summary[0] == {"status": "PASS", "word": "Adequate", "tone": "ok", "count": 2}
    assert summary[2]["tone"] == "caution"
    assert summary[4] == {"status": "FUTURE", "word": "FUTURE", "tone": "none", "count": 1}


def test_coverage_summary_of_nothing_is_empty() -> None:
    assert coverage_qc_summary([]) == []
    assert coverage_qc_summary(pd.Series([None, math.nan])) == []


# ------------------------------------------------------------------- group_evidence_provenance


def test_evidence_provenance_is_grouped_in_first_seen_order() -> None:
    items: list[dict[str, object]] = [
        {"sample": "a", "revision": "r1", "assertion": "x"},
        {"sample": "b", "revision": "r2", "assertion": "x"},
        {"sample": "c", "revision": "r1", "assertion": "x"},
        {"sample": "d", "revision": "r1", "assertion": None},
    ]

    assert group_evidence_provenance(items) == [
        {"revision": "r1", "assertion": "x", "samples": ["a", "c"], "count": 2},
        {"revision": "r2", "assertion": "x", "samples": ["b"], "count": 1},
        {"revision": "r1", "assertion": None, "samples": ["d"], "count": 1},
    ]


def test_no_evidence_provenance_gives_no_groups() -> None:
    assert group_evidence_provenance([]) == []


# ------------------------------------------------------------------------------ rendered report


def _kestrel_row(sample: str, confidence: str, flag: str = "Not flagged") -> dict:
    return {
        "Sample": sample,
        "Motif": "X-X",
        "Variant": "GG",
        "POS": "60",
        "REF": "G",
        "ALT": "GG",
        "Depth_Score": "0.3",
        "Confidence": confidence,
        "Flag": flag,
    }


def _render(tmp_path: Path, advntr_df=None, **kwargs) -> str:
    kestrel_df = pd.DataFrame(
        [
            _kestrel_row("neg_first", "Negative"),
            _kestrel_row("high_one", "High_Precision"),
            _kestrel_row("low_one", "Low_Precision"),
            _kestrel_row("flagged_one", "Low_Precision", flag="Depth_Score_flagged"),
        ]
    )
    cohort_summary.generate_cohort_summary_report(
        output_dir=str(tmp_path),
        kestrel_df=kestrel_df,
        advntr_df=pd.DataFrame() if advntr_df is None else advntr_df,
        summary_file="cohort_summary.html",
        config=load_config(None),
        **kwargs,
    )
    return (tmp_path / "cohort_summary.html").read_text(encoding="utf-8")


def _kpi(html: str, label: str) -> str:
    match = re.search(rf'kpi-label">{re.escape(label)}</div>\s*<div class="kpi-value">(.*?)</div>', html)
    assert match, label
    return match.group(1)


def test_the_kpis_split_unflagged_positives_by_confidence(tmp_path: Path) -> None:
    html = _render(tmp_path)

    assert "High Precision Calls" not in html
    assert _kpi(html, "Kestrel Positive") == "2"
    assert "+ 1 flagged, not counted" in html
    assert _kpi(html, "Kestrel confidence") == "1 high · 1 low"


def test_the_kestrel_table_lists_positive_samples_before_negative_ones(tmp_path: Path) -> None:
    html = _render(tmp_path)

    assert html.index(">high_one<") < html.index(">neg_first<")
    assert html.index(">flagged_one<") < html.index(">neg_first<")


def test_without_adventr_results_there_is_no_agreement_table(tmp_path: Path) -> None:
    html = _render(tmp_path)

    assert "Kestrel and adVNTR agreement" not in html
    assert "adVNTR Positive" not in html


def test_with_adventr_results_the_agreement_table_is_plain_and_counted(tmp_path: Path) -> None:
    advntr_df = pd.DataFrame(
        [
            {"Sample": "high_one", "VID": "1", "Variant": "I22_2_G_LEN1", "Flag": "Not flagged"},
            {"Sample": "neg_first", "VID": "1", "Variant": "I22_2_G_LEN1", "Flag": "Not flagged"},
        ]
    )

    html = _render(tmp_path, advntr_df=advntr_df)

    table = re.search(r'<table class="agreement-table">.*?</table>', html, re.DOTALL)
    assert table
    assert "sortable" not in table.group(0)
    assert '<th scope="row">Positive</th>' in table.group(0)
    assert _kpi(html, "adVNTR Positive") == "2"
    assert "1 also positive by Kestrel" in html


def test_the_coverage_summary_counts_each_status(tmp_path: Path) -> None:
    html = _render(tmp_path, coverage_statuses=["PASS", "REDUCED", "REDUCED", "FAIL", None])

    assert "VNTR coverage" in html
    assert "<strong>Reduced</strong> (REDUCED): 2" in html
    assert 'aria-label="Coverage QC across 4 samples: Adequate 1, Reduced 2, Insufficient 1"' in html
    assert _kpi(html, "Coverage") == "1 adequate"


def test_without_coverage_statuses_there_is_no_coverage_summary(tmp_path: Path) -> None:
    assert "VNTR coverage" not in _render(tmp_path)


def test_provenance_sample_lists_sit_inside_closed_details(tmp_path: Path) -> None:
    from vntyper.modules.advntr.artifact_evidence import ASSERTION

    html = _render(
        tmp_path,
        advntr_evidence_provenance=[
            {"sample": "high_one", "revision": "rev-1", "assertion": ASSERTION},
            {"sample": "low_one", "revision": "rev-1", "assertion": ASSERTION},
        ],
    )

    provenance = html[html.index("<h2>Run provenance</h2>") :]
    assert provenance.count("<details>") == 1
    assert "<summary>2 samples</summary>" in provenance
    outside = re.sub(r"<details>.*?</details>", "", provenance, flags=re.DOTALL)
    assert "high_one" not in outside
    assert "low_one" not in outside
    assert "<details open" not in provenance


# --------------------------------------------------------------------------- review fixes


def test_caller_agreement_matches_a_numeric_and_a_text_sample_name() -> None:
    table = caller_agreement(pd.Series({1: "Positive"}), pd.Series({"1": "Positive"}))

    assert table["total"] == 1
    assert table["rows"][0]["cells"] == [1, 0, 0, 0]


def test_rows_with_numeric_samples_are_ordered_against_numeric_categories() -> None:
    frame = pd.DataFrame({"Sample": [1, 2]})

    ordered = order_rows_by_category(frame, pd.Series({1: "Negative", 2: "Positive"}))

    assert ordered["Sample"].tolist() == [2, 1]


def test_coverage_tokens_are_counted_without_surrounding_whitespace() -> None:
    summary = coverage_qc_summary([" PASS ", "FAIL\n", "PASS"])

    assert [(entry["status"], entry["count"]) for entry in summary] == [("PASS", 2), ("FAIL", 1)]


def test_an_empty_and_a_missing_assertion_are_one_group() -> None:
    groups = group_evidence_provenance(
        [{"sample": "a", "revision": "r1", "assertion": ""}, {"sample": "b", "revision": "r1", "assertion": None}]
    )

    assert len(groups) == 1
    assert groups[0]["count"] == 1 + 1


def test_the_coverage_kpi_states_its_denominator_when_some_samples_have_none(tmp_path: Path) -> None:
    html = _render(tmp_path, coverage_statuses=["REDUCED", "FAIL"], sample_names=["a", "b", "c", "d"])

    assert _kpi(html, "Coverage") == "0 adequate"
    assert "2 of 4 samples have a coverage QC" in html


def test_the_advntr_kpi_names_its_flagged_calls(tmp_path: Path) -> None:
    advntr_df = pd.DataFrame(
        [
            {"Sample": "high_one", "VID": "1", "Variant": "I22_2_G_LEN1", "Flag": "Not flagged"},
            {"Sample": "low_one", "VID": "1", "Variant": "I22_2_G_LEN1", "Flag": "Low_Coverage"},
        ]
    )

    html = _render(tmp_path, advntr_df=advntr_df)

    assert "+ 1 flagged, not counted" in html.split("adVNTR Positive", 1)[1].split("</div>\n      </div>", 1)[0]


def test_a_single_sample_provenance_group_says_sample(tmp_path: Path) -> None:
    html = _render(tmp_path, advntr_evidence_provenance=[{"sample": "high_one", "revision": "r1", "assertion": None}])

    assert "<summary>1 sample</summary>" in html


def test_without_call_frequency_rows_there_is_no_empty_table_box(tmp_path: Path) -> None:
    html = _render(tmp_path, call_frequency_df=pd.DataFrame())

    call_frequency = html[html.index("<h2>Call frequency</h2>") :]
    assert "No variant calls to group." in call_frequency.split("<h2>", 2)[1]
