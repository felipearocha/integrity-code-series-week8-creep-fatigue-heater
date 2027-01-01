"""
Transcription checks for validation/measured. Agreement of the model with the data is not asserted.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation", "measured"))

import compare  # noqa: E402


def test_table_8a_transcription():
    rows = compare.read("nims2025_tube_rupture.csv")
    assert len(rows) == 33
    assert [int(r["stress_MPa"]) for r in rows if r["T_C"] == "600"] == [189, 155, 124, 77]


def test_shigeyama_table_a2():
    rows = compare.read("shigeyama2024_rupture.csv")
    times = {(r["material"], int(r["stress_MPa"])): float(r["time_h"]) for r in rows}
    assert times == {
        (m, s): t
        for s, row in ((120, (1289.7, 233.3, 150.3, 463.2, 152.0, 142.1)),
                       (100, (9159.1, 3341.8, 568.8, 939.0, 715.8, 994.2)),
                       (80, (38440.0, 19703.0, 3780.0, 8642.8, 2852.6, 7291.5)))
        for m, t in zip("ABCDEF", row)
    }
    assert {r["material"] for r in rows if r["condition"] == "virgin"} == {"A", "B"}


def test_comparison_script_runs(tmp_path):
    figure = tmp_path / "comparison.png"
    groups = compare.main(figure)
    assert figure.stat().st_size > 0
    assert sum(len(v) for v in groups.values()) == 33 + 18
    assert all(np.isfinite(v).all() and min(v) > 0 for v in groups.values())


def test_holdout_criterion_is_the_one_fixed_beforehand():
    assert compare.verdict([0.6, 0.6, 1.9, 1.9, 5.0, 5.0]) == "PASS"
    assert compare.verdict([0.6, 0.6, 1.9, 2.1, 5.0, 5.0]).startswith("FAIL")  # 3 of 6
    assert compare.verdict([0.6, 2.1, 2.1, 2.1, 2.1, 2.1]).startswith("FAIL")  # median 2.1
