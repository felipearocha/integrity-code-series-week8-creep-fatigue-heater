"""
Transcription checks for validation/measured. Agreement of the model with the data is not asserted.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validation", "measured"))

import compare  # noqa: E402


def test_nims_table_8_and_7_agree():
    """Two independent transcriptions: Table 7 coefficients return the Table 8(a) times."""
    rows = compare.read("nims2025_tube_rupture.csv")
    assert len(rows) == 20
    assert [int(r["stress_MPa"]) for r in rows if r["T_C"] == "600"] == [189, 155, 124, 77]
    for r in rows:
        t = compare.nims(compare.NIMS_RUPTURE, float(r["T_C"]), float(r["stress_MPa"]), r["regime"])
        assert t == pytest.approx(float(r["time_h"]), rel=0.05)  # strengths are printed to 1 MPa


def test_nims_table_9_agrees_with_table_3():
    """Minimum rate (Table 9) and rupture time satisfy the Monkman-Grant line of Table 3,
    within two of its standard errors (SEE 0.091 in log10 hours, tube)."""
    A, B = compare.NIMS_MG
    for r in compare.read("nims2025_tube_rupture.csv"):
        rate = compare.nims(compare.NIMS_RATE, float(r["T_C"]), float(r["stress_MPa"]), r["regime"])
        assert abs(A + B * np.log10(rate) - np.log10(float(r["time_h"]))) < 2 * 0.091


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
    assert sum(len(v) for v in groups.values()) == 20 + 18 + 20
    assert all(np.isfinite(v).all() and min(v) > 0 for v in groups.values())
