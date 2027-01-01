"""
Check the creep laws in src against published Grade 91 data.

    python validation/measured/compare.py

Prints predicted/measured statistics and writes comparison.png. Nothing is fitted here.

Split and acceptance criterion, fixed before the law was changed (2027-01-01):
  Law source:  NIMS 2025 T91 tube regressions, Tables 4, 7 and 9 of Kimura et al., coefficients as
               printed. No refit.
  Hold-out:    the 18 Shigeyama et al. (2024) rupture tests, not used by those regressions.
               Verdict on the 6 virgin tests only (the law is for virgin material): median
               predicted/measured within 0.5 to 2 AND at least 4 of 6 within a factor of 2.
               All 18 are reported; no pass is claimed for service-exposed or renormalised steel.
  Consistency: inside the validity range, minimum rate x rupture time agrees with the NIMS
               Monkman-Grant line (Table 3) within two standard errors (SEE 0.091 in log10).
  Minimum rate: no independent Grade 91 data used, so no validation claim for it.
  Not blind:   the same tests and regressions were already compared with the previous laws.

Deviation, noted 2027-01-01 after the split above was committed: Table 4 (proof stress, the source's
regime boundary) is not used. The src law takes the shorter of the two Table 7 branches, because the
boundary rule misses one Table 8(a) entry and jumps at the boundary. For all 18 hold-out tests both
rules pick the same branch, so the hold-out numbers do not depend on this choice.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from src import config  # noqa: E402
from src.creep_engine import (hoop_stress_thin_wall, is_extrapolated,  # noqa: E402
                              min_creep_rate, rupture_time)

# Kimura et al. (2025) Table 3, T91 tube: log10(t_r [h]) = A + B log10(rate [%/h]), SEE in log10 h
NIMS_MG = (0.9594725, -0.8301514)
NIMS_MG_SEE = 0.091
# Range of rate x time at the 20 Table 8(a) strengths from 550 to 650 C, %
NIMS_PRODUCT_PCT = (1.3, 6.3)

PER_S_TO_PCT_PER_H = 3600.0 * 100.0


def read(name):
    with open(HERE / name, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def hours(T_C, stress_MPa):
    return rupture_time(stress_MPa * 1e6, T_C + 273.15)


def product_pct(T_C, stress_MPa):
    """Model minimum rate x model rupture time [%]."""
    return min_creep_rate(stress_MPa * 1e6, T_C + 273.15) * PER_S_TO_PCT_PER_H * hours(T_C, stress_MPa)


def mg_deviation(T_C, stress_MPa):
    """log10(model t_r) minus log10(t_r) of the Monkman-Grant line at the model rate."""
    rate = min_creep_rate(stress_MPa * 1e6, T_C + 273.15) * PER_S_TO_PCT_PER_H
    return np.log10(hours(T_C, stress_MPa)) - (NIMS_MG[0] + NIMS_MG[1] * np.log10(rate))


def valid_states():
    """(T_C, stress) on a grid, restricted to the validity range."""
    return [(T, s) for T in np.arange(500.0, 701.0, 5.0) for s in np.arange(30.0, 336.0, 1.0)
            if not is_extrapolated(s * 1e6, T + 273.15)]


def stats(ratios):
    r = np.asarray(ratios)
    return {"n": len(r), "mean": r.mean(), "median": np.median(r), "min": r.min(), "max": r.max(),
            "factor2": np.mean((r >= 0.5) & (r <= 2.0)),
            "rms_log10": np.sqrt(np.mean(np.log10(r) ** 2))}


def verdict(virgin_ratios):
    """The criterion fixed in the module docstring."""
    r = np.asarray(virgin_ratios)
    ok = 0.5 <= np.median(r) <= 2.0 and np.sum((r >= 0.5) & (r <= 2.0)) >= 4
    return "PASS" if ok else "FAIL: calibrated, not validated"


def sampled_range():
    """Temperatures [C] and hoop stresses [MPa] spanned by the Monte Carlo ranges in config."""
    p = config.MC_RANGES["pressure_Pa"]
    w = config.MC_RANGES["wall_thickness_m"]
    lo = hoop_stress_thin_wall(p[0], config.TUBE_OD, w[1]) / 1e6
    hi = hoop_stress_thin_wall(p[1], config.TUBE_OD, w[0]) / 1e6
    return (560.0, 580.0, 620.0, 630.0), (lo, hi)


def figure(groups, points, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5))
    styles = ("ko", "bs", "r^", "gD")
    for (name, ratios), style in zip(groups, styles):
        measured = points[name]
        a.loglog(measured, np.asarray(measured) * ratios, style, label=name, mfc="none"
                 if style == "ko" else None)
    x = np.array((50.0, 3e5))
    a.plot(x, x, "k-", lw=0.8)
    a.plot(x, 2 * x, "k--", lw=0.6)
    a.plot(x, x / 2, "k--", lw=0.6)
    a.set(xlim=x, xlabel="published rupture time [h]", ylabel="model rupture time [h]",
          title="Rupture time (dashed: factor 2)")
    a.legend(fontsize=8)
    temps, (lo, hi) = sampled_range()
    grid = np.linspace(lo, hi, 300)
    for T, colour in zip(temps, ("C0", "C1", "C2", "C3")):
        y = np.array([product_pct(T, s) for s in grid])
        out = np.array([is_extrapolated(s * 1e6, T + 273.15) for s in grid])
        b.plot(grid, np.where(out, np.nan, y), color=colour, label=f"{T:.0f} C")
        b.plot(grid, np.where(out, y, np.nan), color=colour, ls=":")
    b.axhspan(*NIMS_PRODUCT_PCT, color="0.85", label="NIMS products at\nTable 8(a) strengths")
    b.set(xlabel="hoop stress [MPa]", ylabel="minimum rate x rupture time [%]",
          title="Consistency (dotted: extrapolated)", ylim=(0, 7))
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(figure_path=HERE / "comparison.png"):
    sets = {"NIMS Table 8(a), source of the law": [
        (float(d["T_C"]), float(d["stress_MPa"]), float(d["time_h"]))
        for d in read("nims2025_tube_rupture.csv")]}
    shigeyama = read("shigeyama2024_rupture.csv")
    for condition in ("virgin", "service-exposed", "renormalised"):
        sets[f"hold-out, {condition}"] = [
            (float(d["T_C"]), float(d["stress_MPa"]), float(d["time_h"]))
            for d in shigeyama if d["condition"] == condition]
    groups = {name: [hours(T, s) / t for T, s, t in rows] for name, rows in sets.items()}
    groups_all = [r for name, g in groups.items() if name.startswith("hold-out") for r in g]
    points = {name: [t for _, _, t in rows] for name, rows in sets.items()}

    print("rupture, model / published   n    mean  median    min     max  within x2  rms log10")
    for name, ratios in [*groups.items(), ("hold-out, all", groups_all)]:
        s = stats(ratios)
        print(f"{name:36s} {s['n']:3d} {s['mean']:7.2f} {s['median']:7.2f} {s['min']:6.2f}"
              f" {s['max']:7.2f} {s['factor2']:8.0%} {s['rms_log10']:9.2f}")

    print("\nHold-out tests one by one (material, condition, MPa, measured h, model h, ratio)")
    for d in shigeyama:
        T, s, t = float(d["T_C"]), float(d["stress_MPa"]), float(d["time_h"])
        print(f"  {d['material']} {d['condition']:16s} {s:4.0f} {t:9.1f} {hours(T, s):9.0f} {hours(T, s) / t:6.2f}")
    print(f"\nCriterion on the virgin tests: {verdict(groups['hold-out, virgin'])}")

    states = valid_states()
    deviation = max(abs(mg_deviation(T, s)) for T, s in states)
    product = [product_pct(T, s) for T, s in states]
    print(f"\nInside the validity range ({len(states)} states):")
    print(f"  largest Monkman-Grant deviation {deviation:.3f} in log10 (limit {2 * NIMS_MG_SEE:.3f})")
    print(f"  rate x time {min(product):.2f} to {max(product):.2f} %")
    temps, (lo, hi) = sampled_range()
    sampled = [product_pct(T, s) for T in temps for s in np.linspace(lo, hi, 200)]
    design = hoop_stress_thin_wall(config.INTERNAL_PRESSURE, config.TUBE_OD,
                                   config.TUBE_WT_NOMINAL) / 1e6
    T_design = config.DESIGN_TEMPERATURE - 273.15
    print(f"Over the sampled inputs, extrapolated states included: {min(sampled):.2f} to {max(sampled):.2f} %")
    print(f"Design point ({design:.1f} MPa, {T_design:.0f} C): rupture {hours(T_design, design):.3g} h,"
          f" rate x time {product_pct(T_design, design):.2f} %,"
          f" extrapolated: {is_extrapolated(design * 1e6, config.DESIGN_TEMPERATURE)}")
    figure(list(groups.items()), points, figure_path)
    return groups


if __name__ == "__main__":
    main()
