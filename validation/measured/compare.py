"""
Compare the model on main with published measurements for Grade 91.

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
from src.creep_engine import (hoop_stress_thin_wall, norton_creep_rate,  # noqa: E402
                              rupture_time_api530)

# Kimura et al. (2025), doi:10.1080/27660400.2025.2588872, CC BY 4.0, tube steels.
# log10(y) = (b0 + b1 L + b2 L^2 + b3 L^3) / (T_C + 273.15) - C, L = log10(stress in MPa)
NIMS_RUPTURE = {  # Table 7, y = rupture time [h]
    "high": (36.09361, (7.658599e4, -4.899833e4, 2.259875e4, -4.144382e3)),
    "low": (20.77372, (2.771036e4, -1.369250e3, -7.347882e2)),
}
NIMS_RATE = {  # Table 9, y = minimum creep rate [%/h]
    "high": (-43.25105, (-4.806372e4, -3.456799e3, 2.890537e3, 1.804780e2)),
    "low": (-26.51684, (-3.287088e4, 8.830962e2, 1.069077e3)),
}
NIMS_MG = (0.9594725, -0.8301514)  # Table 3: log10(t_r [h]) = A + B log10(rate [%/h])

PER_S_TO_PCT_PER_H = 3600.0 * 100.0


def read(name):
    with open(HERE / name, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def nims(table, T_C, stress_MPa, regime):
    C, b = table[regime]
    L = np.log10(stress_MPa)
    return 10.0 ** (sum(bi * L**i for i, bi in enumerate(b)) / (T_C + 273.15) - C)


def lm_hours(T_C, stress_MPa):
    return rupture_time_api530(stress_MPa * 1e6, T_C + 273.15)


def norton_pct_per_h(T_C, stress_MPa):
    return norton_creep_rate(stress_MPa * 1e6, T_C + 273.15) * PER_S_TO_PCT_PER_H


def stats(ratios):
    r = np.asarray(ratios)
    return {"n": len(r), "mean": r.mean(), "median": np.median(r), "min": r.min(), "max": r.max(),
            "factor2": np.mean((r >= 0.5) & (r <= 2.0)),
            "rms_log10": np.sqrt(np.mean(np.log10(r) ** 2))}


def rupture_rows():
    """(group, T_C, stress, measured hours, predicted hours)."""
    rows = [("NIMS regression, virgin tube", float(d["T_C"]), float(d["stress_MPa"]), float(d["time_h"]))
            for d in read("nims2025_tube_rupture.csv")]
    rows += [(f"Shigeyama tests, {d['condition']}", float(d["T_C"]), float(d["stress_MPa"]), float(d["time_h"]))
             for d in read("shigeyama2024_rupture.csv")]
    return [(g, T, s, t, lm_hours(T, s)) for g, T, s, t in rows]


def rate_rows():
    """(T_C, stress, regression rate %/h, Norton rate %/h)."""
    out = []
    for d in read("nims2025_tube_rupture.csv"):
        T, s = float(d["T_C"]), float(d["stress_MPa"])
        out.append((T, s, nims(NIMS_RATE, T, s, d["regime"]), norton_pct_per_h(T, s)))
    return out


def model_range():
    """Temperatures [C] and hoop stresses [MPa] spanned by the Monte Carlo ranges in config."""
    p = config.MC_RANGES["pressure_Pa"]
    w = config.MC_RANGES["wall_thickness_m"]
    lo = hoop_stress_thin_wall(p[0], config.TUBE_OD, w[1]) / 1e6
    hi = hoop_stress_thin_wall(p[1], config.TUBE_OD, w[0]) / 1e6
    mid = hoop_stress_thin_wall(config.INTERNAL_PRESSURE, config.TUBE_OD, config.TUBE_WT_NOMINAL) / 1e6
    return (560.0, 580.0, 620.0, 630.0), (lo, mid, hi)


def monkman_grant_rows():
    """(T_C, stress, model rate*time [%], measured Monkman-Grant product at the model's own rate [%])."""
    A, B = NIMS_MG
    temps, stresses = model_range()
    out = []
    for T in temps:
        for s in stresses:
            rate = norton_pct_per_h(T, s)
            out.append((T, s, rate * lm_hours(T, s), rate * 10.0 ** (A + B * np.log10(rate))))
    return out


def figure(rupture, rates, path):
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    styles = {"NIMS regression, virgin tube": "ko", "Shigeyama tests, virgin": "bs",
              "Shigeyama tests, service-exposed": "r^", "Shigeyama tests, renormalised": "gD"}
    for group, style in styles.items():
        pts = [(t, p) for g, _, _, t, p in rupture if g == group]
        ax[0].loglog(*zip(*pts), style, label=group)
    ax[1].loglog([r[2] for r in rates], [r[3] for r in rates], "ko", label="NIMS regression, virgin tube")
    for a, lim, name in ((ax[0], (50, 3e5), "rupture time [h]"), (ax[1], (3e-6, 5.0), "minimum creep rate [%/h]")):
        x = np.array(lim)
        a.plot(x, x, "k-", lw=0.8)
        a.plot(x, 2 * x, "k--", lw=0.6)
        a.plot(x, x / 2, "k--", lw=0.6)
        a.set(xlim=lim, xlabel=f"measured {name}", ylabel=f"predicted {name}")
        a.legend(fontsize=8)
    ax[0].set_title("Larson-Miller (dashed: factor 2)")
    ax[1].set_title("Norton")
    temps, stresses = model_range()
    grid = np.linspace(stresses[0], stresses[-1], 100)
    for T, colour in zip(temps, ("C0", "C1", "C2", "C3")):
        rate = np.array([norton_pct_per_h(T, s) for s in grid])
        ax[2].semilogy(grid, rate * [lm_hours(T, s) for s in grid], color=colour, label=f"{T:.0f} C")
    x = [norton_pct_per_h(T, s) for T in temps for s in stresses]
    mg = [r * 10 ** (NIMS_MG[0] + NIMS_MG[1] * np.log10(r)) for r in x]
    ax[2].axhspan(min(mg), max(mg), color="0.8", label="NIMS Monkman-Grant\nat the same rates")
    ax[2].set(xlabel="hoop stress [MPa]", ylabel="Norton rate x Larson-Miller time [%]",
              title="Model consistency")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(figure_path=HERE / "comparison.png"):
    rupture, rates = rupture_rows(), rate_rows()
    print("predicted / measured        n    mean  median    min     max  within x2  rms log10")
    groups = [(f"Rupture, {g}", [p / t for gg, _, _, t, p in rupture if gg == g])
              for g in dict.fromkeys(r[0] for r in rupture)]
    groups.append(("Min. rate, NIMS regression, virgin tube", [n / m for _, _, m, n in rates]))
    for name, ratios in groups:
        s = stats(ratios)
        print(f"{name:44s} {s['n']:3d} {s['mean']:7.2f} {s['median']:7.2f} {s['min']:6.2f} {s['max']:7.1f}"
              f" {s['factor2']:8.0%} {s['rms_log10']:9.2f}")
    print("\n  T_C  stress  model rate x time [%]  measured product at that rate [%]")
    for T, s, model, measured in monkman_grant_rows():
        print(f"{T:5.0f} {s:7.1f} {model:18.3g} {measured:25.3g}")
    figure(rupture, rates, figure_path)
    return dict(groups)


if __name__ == "__main__":
    main()
