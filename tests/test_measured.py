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


def _column(name, key):
    return [float(r[key]) for r in compare.read(name)]


def test_izuno_table_3():
    rows = compare.read("izuno2020_gr91_plate.csv")
    assert [(int(r["T_C"]), int(r["stress_MPa"])) for r in rows] == [
        *((550, s) for s in (240, 220, 200, 190, 170)),
        *((600, s) for s in (160, 140, 130, 110, 100, 90)),  # 90 MPa: corrected label, see the header
        *((650, s) for s in (90, 80, 70, 50))]
    assert _column("izuno2020_gr91_plate.csv", "time_h") == [
        290.7, 2392.5, 10432.9, 18514.7, 47104.5, 501.4, 2550.2, 6036.8, 19907.0, 40307.4, 73960.9,
        928.0, 2726.1, 8385.6, 60181.2]
    assert _column("izuno2020_gr91_plate.csv", "min_rate_per_h") == [
        1.76e-4, 1.05e-5, 3.58e-6, 1.44e-6, 3.46e-7, 9.65e-5, 1.48e-5, 5.33e-6, 9.60e-7, 5.48e-7, 2.83e-7,
        3.50e-5, 1.18e-5, 4.75e-6, 6.19e-7]


def test_zhou_table_2_and_wang_table_2():
    rows = compare.read("zhou2024_p91_elbow.csv")
    assert [(int(r["T_C"]), int(r["stress_MPa"]), int(r["time_h"])) for r in rows] == [
        (550, 120, 5524), (550, 130, 1598), (550, 140, 594), (575, 100, 1550), (575, 120, 363),
        (575, 140, 54), (600, 85, 2739), (600, 95, 767), (600, 105, 116)]
    assert _column("wang2020_gr91_rate.csv", "min_rate_pct_per_h") == [0.0013]


def test_comparison_script_runs(tmp_path):
    figure = tmp_path / "comparison.png"
    groups = compare.main(figure)
    assert figure.stat().st_size > 0
    assert sum(len(v) for v in groups.values()) == 33 + 18 + 15 + 9
    assert all(np.isfinite(v).all() and min(v) > 0 for v in groups.values())


def test_holdout_criterion_is_the_one_fixed_beforehand():
    assert compare.verdict([0.6, 0.6, 1.9, 1.9, 5.0, 5.0]) == "PASS"
    assert compare.verdict([0.6, 0.6, 1.9, 2.1, 5.0, 5.0]).startswith("FAIL")  # 3 of 6
    assert compare.verdict([0.6, 2.1, 2.1, 2.1, 2.1, 2.1]).startswith("FAIL")  # median 2.1
