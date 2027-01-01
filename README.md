# Integrity Code Series — Week 8

## High-Temperature Creep-Fatigue Interaction in Fired Heater Tubes

[![CI](https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater/actions/workflows/ci.yml/badge.svg)](https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests: 333 passing](https://img.shields.io/badge/tests-333%20passing-brightgreen.svg)](tests)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20172467.svg)](https://doi.org/10.5281/zenodo.20172467)

---

**Material:** 9Cr-1Mo-V-Nb (ASME Grade T91 / P91)  
**Context:** Marathon Martinez CSB Report (2025-03-13), API STD 560:2026  
**Standards referenced:** API 530, API 579-1/ASME FFS-1 Part 10, ASME Section III Division 5, API 571

## Problem Statement

A fired heater tube operating in the creep regime degrades through three coupled mechanisms: time-dependent creep deformation, thermal fatigue from startup/shutdown cycles, and oxide scale growth that reduces structural wall thickness. Oxide growth thins the wall, thinning increases hoop stress, higher stress accelerates creep, and the combined creep and fatigue damage is assessed against the bilinear interaction envelope cited for Gr91 in ASME III-5.

**The question:** at what operating conditions does the tube cross from safe to unsafe, and how sensitive is that boundary to temperature excursions?

## Key Results

Values at the 100,000 h design life, from `python run_all.py`.

| Condition | D_creep | D_fatigue | D_creep limit at this D_fatigue | Headroom | Status |
|-----------|---------|-----------|---------------------------------|----------|--------|
| Design (580 C, 5 MPa) | 0.016 | 0.006 | 0.942 | 61x | Inside envelope, creep laws extrapolated |
| Hot spot (+40 C) | 0.268 | 0.006 | 0.942 | 3.5x | Inside envelope, creep laws extrapolated |

> A 40 C hot spot increases creep damage by **17x**. It still sits inside the envelope at 100,000 h. The envelope is crossed at about **+59 C (639 C)**, at the end of the design life.

**Read these with three limits.** The design point (42.5 MPa, 580 C) is **outside the data behind the creep laws**: the predicted rupture time there is 6.4 million h and the source stops at 100,000 h. The rupture curve is a **mean** curve, not a minimum design curve. Against single tests on virgin material it runs from 0.43 to 4.8 times the measured life (median 1.05, 21 tests) (see [Comparison with measurements](#comparison-with-measurements)).

### Change from the previously published values

The creep rate and rupture laws were replaced by the NIMS 2025 Grade T91 tube regressions. The archived release (v1.0.1, Zenodo) predates this change and carries the previous creep laws.

| Published result | v1.0.1 (archived) | main before this change | New |
|---|---|---|---|
| Design (580 C, 5 MPa): D_creep | 0.043 | 0.043 | 0.016 |
| Design: headroom to the envelope | 2.3x | 22x | 61x |
| Design: predicted rupture time | not published | 2.4 million h | 6.4 million h (extrapolated) |
| Hot spot +40 C: D_creep | 0.647 | 0.647 | 0.268 |
| Hot spot: headroom to the envelope | "Exceeded, Fail" | 1.5x | 3.5x |
| Creep damage ratio, hot spot / design | 15x | 15x | 17x |
| Envelope crossed at 100,000 h | not published | +46 C (626 C) | +59 C (639 C) |
| D_fatigue, design and hot spot | 0.003 | 0.006 | 0.006 |
| Sweep samples surviving 100,000 h | not published | 77% | 88% |
| Failures: envelope / strain limit (of 2,000) | not published | 205 / 252 | 245 / 0 |
| Spearman: temperature, pressure, wall | -0.59, -0.50, +0.40 | -0.53, -0.42, +0.34 | -0.43, -0.34, +0.29 |
| Spearman: delta T, cycles per year | -0.08, -0.15 | -0.03, 0.00 | -0.01, -0.04 |
| Surrogate held-out R2 (log life) | not published | 0.952 | 0.943 |
| Omega branch failure time | not published | 36,300 h | 36,300 h |

![Hoop stress and wall thickness, NIMS-rate and Omega creep strain, creep-fatigue damage path, and tube life over temperature and pressure](assets/hero_creep_fatigue_week8.png)

## Sensitivity Analysis (Monte Carlo)

2,000 Latin Hypercube samples across 5 parameters. 88% of samples survive to 100,000 h, so life is censored there and the correlations below are rank correlations on censored data. The creep laws are extrapolated in 88% of samples. 245 samples fail; the life histogram counts 244, because one fails on the last step, at exactly 100,000 h.

| Parameter | Spearman rho | Effect |
|-----------|-------------|--------|
| Temperature | -0.43 | **Dominant**: exponential via Larson-Miller |
| Pressure | -0.34 | Strong: linear via Barlow hoop stress |
| Wall thickness | +0.29 | Protective: inverse stress relationship |
| Delta T | -0.01 | Negligible: fatigue damage stays far below creep damage |
| Cycles/year | -0.04 | Negligible: same reason |

![Spearman rank correlation of tube life with the five sampled inputs](assets/sensitivity_tornado.png)

## Governing Equations

[**view the full rendered reference**](https://htmlpreview.github.io/?https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater/blob/main/docs/equations.html)

The equations below render natively on GitHub; the full MathJax reference lives in
**[docs/equations.html](docs/equations.html)**. Constants and their confidence are in [Key Assumptions](#key-assumptions) and [Source Confidence Tiers](#source-confidence-tiers).

### Minimum Creep Rate and Rupture Time (NIMS 2025, Grade T91 tube)

```math
\log_{10} y = \frac{b_0 + b_1 L + b_2 L^2 + b_3 L^3}{T_C + 273.15} - C, \qquad L = \log_{10}\sigma_{\mathrm{MPa}}
```

$y$ is the rupture time $t_r$ in hours or the minimum creep rate in %/h. Coefficients are the printed ones of Kimura et al. (2025), [doi:10.1080/27660400.2025.2588872](https://doi.org/10.1080/27660400.2025.2588872) (CC BY 4.0): Table 7 for rupture, Table 9 for rate, each with a high-stress and a low-stress branch (`config.NIMS_RUPTURE`, `config.NIMS_RATE`).

**Branch choice.** The source splits the regimes at 50% of the 0.2% proof stress. Applied literally, with its Table 4 proof stress, that misses one Table 8(a) entry (650 C, 93 MPa, 1,000 h gives 1,736 h) and jumps at the boundary. This package takes the **shorter rupture time and the higher rate** of the two branches: it returns all 33 tube strengths of Table 8(a) and is continuous in stress.

**Validity range.** 500 to 700 C, 30 to 335 MPa, rupture time 100 to 100,000 h (the extent of Table 8(a)). Outside it a state is flagged as extrapolated (`creep_engine.is_extrapolated`, `TubeLifeResult.extrapolated`, the sweep's `extrapolated` array and the `run_all.py` output). The design point is outside.

### MPC Omega Method (Tertiary)

```math
\dot{\varepsilon} = \dot{\varepsilon}_0\,\exp\left(\Omega\,\varepsilon_{cr}\right)
```

Integrating gives strain and rupture time:

```math
\varepsilon_{cr}(t) = -\frac{1}{\Omega}\ln\left(1-\frac{t}{t_r}\right), \qquad t_r = \frac{1}{\Omega\,\dot{\varepsilon}_0}
```

$\Omega = 7.5$ (dimensionless) and $\dot{\varepsilon}_0 = 3.2\times10^{-10}$ /s are **[ASSUMED]** and fixed: they do not vary with stress or temperature. Strain diverges at $t_r$ = 115,741 h, and $1/\Omega = 0.133$ is reached at $0.632\,t_r$. The Key Results use the NIMS laws, not this branch.

### Parabolic Oxide Growth (Wagner 1933)

```math
x^{2} = k_p\,t, \qquad k_p = k_{p0}\,\exp\left(-\frac{Q_{ox}}{R\,T}\right)
```

$x$ is oxide thickness in m, $t$ time in s, $k_{p0} = 4.08\times10^{-4}$ m²/s and $Q_{ox} = 250$ kJ/mol, both **[ASSUMED]**. Effective metal loss is $0.60\,x$ **[ASSUMED]** (spallation estimate).

### Coffin-Manson Thermal Fatigue

```math
\Delta\varepsilon = C_1\,N_f^{-\beta_1} + C_2\,N_f^{-\beta_2}
```

$\Delta\varepsilon$ is total strain range, $N_f$ cycles to failure. $C_1 = 0.0045$, $\beta_1 = 0.085$ (Basquin elastic term), $C_2 = 0.48$, $\beta_2 = 0.58$ (Coffin-Manson plastic term). Reference: Fournier et al. (2008), *Int. J. Fatigue* 30, 1797–1812.

### Creep-Fatigue Interaction

```math
D_f = \sum_j \frac{n_j}{N_{f,j}}, \qquad D_c = \sum_k \frac{\Delta t_k}{t_{r,k}}
```

$D_f$ is the fatigue damage fraction ($n_j$ applied cycles), $D_c$ the creep damage fraction by the time-fraction rule ($\Delta t_k$ hold time). The Gr91 bilinear envelope runs $(1,0) \to (0.1,\,0.01) \to (0,1)$ in $(D_f, D_c)$, the intersection commonly cited for 9Cr-1Mo-V in ASME III-5.

### Hoop Stress (Barlow)

```math
\sigma = \frac{P\,D_{\text{mean}}}{2\,t_{\text{eff}}}, \qquad t_{\text{eff}}(t) = t_{\text{nominal}} - 0.60\,\sqrt{k_p\,t}
```

$P$ is internal pressure, $D_{\text{mean}}$ the mean diameter, $t_{\text{eff}}$ the remaining wall. The wall-thinning term couples oxidation to stress. The $0.60$ metal-loss fraction is **[ASSUMED]**.

## Comparison with measurements

```bash
python validation/measured/compare.py
```

The split and the acceptance criterion were written into `compare.py` and committed before the creep laws were changed:

- **Law:** the NIMS 2025 regressions as printed. No refit.
- **Hold-out:** 18 single rupture tests at 625 C, 80 to 120 MPa (Shigeyama et al. 2024, [doi:10.3390/met14020148](https://doi.org/10.3390/met14020148), Table A2, CC BY 4.0), not used by those regressions. The verdict is on the 6 virgin tests: median model/measured within 0.5 to 2 and at least 4 of 6 within a factor of 2.
- The hold-out is independent of the fit but was not blind: the same tests had been compared with the previous laws.

**Fit error** is the source's own standard error in log10: rupture 0.158 (high stress) and 0.150 (low), minimum rate 0.229 and 0.141. The 33 Table 8(a) strengths return their times within 6%, which checks the transcription, not the physics.

| Rupture time, model / measured | n | mean | median | min | max | within factor 2 |
|---|---|---|---|---|---|---|
| Hold-out, virgin | 6 | 1.5 | 0.85 | 0.43 | 4.8 | 67% (4 of 6) |
| Hold-out, service-exposed | 9 | 6.5 | 7.3 | 2.3 | 10 | 0% |
| Hold-out, renormalised | 3 | 3.5 | 2.4 | 1.9 | 6.1 | 33% |
| Hold-out, all | 18 | 4.3 | 4.5 | 0.43 | 10 | 28% |
| Added later, virgin plate | 15 | 1.1 | 1.1 | 0.44 | 2.8 | 87% (13 of 15) |
| Added later, aberrant service-exposed elbow | 9 | 172 | 152 | 23 | 513 | 0% |

**Verdict: the virgin-material criterion is met, with no margin on the count.** The evidence is narrow: 6 tests, two heats (a plate and a pipe, against a tube law), one temperature, up to 38,440 h. The law **over-predicts the life of service-exposed steel by 2 to 10 times** and must not be used for it.

### Data added after the law was fixed

These were found later. No criterion was set for them in advance, so they do not enter the verdict above.

- **Virgin Gr.91 plate** (Izuno et al. 2020, [doi:10.1080/14686996.2020.1738268](https://doi.org/10.1080/14686996.2020.1738268), Table 3, CC BY 4.0): 15 rupture times and minimum creep rates at 550, 600 and 650 C, 50 to 240 MPa, 290 to 73,961 h. Tested at NIMS, the laboratory behind the regressions, but on a plate, so not in the tube regression. Its printed composition differs from all 11 data sheet heats; the closest is plate MgC (8.74 against 8.87 Cr, other elements within 0.02), and the same heat is not excluded. One temperature label is printed a row early in the source; the correction is explained in the CSV header.
- **Aberrant P91 elbow** (Zhou et al. 2024, [doi:10.1038/s41598-024-55557-w](https://doi.org/10.1038/s41598-024-55557-w), Table 2, CC BY 4.0): 9 rupture times at 550 to 600 C after 20,000 h of service, from a mis-heat-treated pipe with 0.14 C. The law **over-predicts its life by 23 to 513 times**.
- **Base metal rate point** (Wang et al. 2020, [doi:10.3390/ma13183985](https://doi.org/10.3390/ma13183985), Table 2, CC BY 4.0): one minimum creep rate at 650 C and 100 MPa, steel with 0.061 C.

All 21 virgin tests of the two sources (6 hold-out, 15 plate) are inside the validity range: median model/measured 1.05, 0.43 to 4.8, 17 of 21 within a factor of 2. None is outside it. Of the service-exposed tests, the 9 Shigeyama tests are inside (median 7.3), and the elbow has 5 inside (median 172, 23 to 513) and 4 outside (median 127, 68 to 272), split on the predicted time as `is_extrapolated` does.

| Minimum creep rate, model / measured | n | mean | median | min | max | within factor 2 |
|---|---|---|---|---|---|---|
| Virgin plate (Izuno 2020) | 15 | 0.86 | 0.81 | 0.30 | 1.2 | 93% (14 of 15) |
| Virgin base metal (Wang 2020) | 1 | | 4.7 | | | 0% |

**Extrapolation of the design case.** The mean rupture time reaches 100,000 h at 102.4 MPa for 580 C and at 77.3 MPa for 600 C, 2.4 and 1.8 times the design hoop stress of 42.5 MPa.

![Model against published rupture time, consistency of rate and rupture time, and model against published minimum creep rate](validation/measured/comparison.png)

**Consistency.** Inside the validity range, minimum rate times rupture time is 1.3 to 6.2% and stays within 0.15 in log10 of the NIMS Monkman-Grant line (limit 0.18, two standard errors). The previous pair of laws ran from 0.0015% to 117% over the sampled inputs; the same inputs now give 0.32 to 2.6%, the low end from extrapolated states.

**Not validated:**

- The design point (42.5 MPa, 580 C) and anything else beyond 100,000 h.
- The minimum creep rate beyond one plate from the same laboratory as the regressions and one base metal point.
- Temperatures below 550 C or above 650 C against these tests, and tube product form.
- The Omega branch, primary and tertiary creep, and the 5% strain limit.
- Oxide growth and wall thinning, Coffin-Manson fatigue, the creep-fatigue envelope and the coupled tube life.
- Service-exposed material, multiaxial stress and the fireside or process environment.

## Architecture

```
src/
├── config.py              Material properties, operating conditions
├── creep_engine.py        NIMS T91 rate and rupture, Omega (API 579-1)
├── oxidation.py           Parabolic oxide growth, wall thinning
├── fatigue.py             Coffin-Manson, thermal cycling
├── creep_fatigue.py       ASME III-5 interaction envelope
├── tube_model.py          Coupled creep-fatigue-oxidation simulation
├── surrogate.py           GBR surrogate model for fast prediction
├── visualization.py       All figures in assets/
├── monte_carlo.py         LHS parametric sweep, Spearman sensitivity
├── cybersecurity.py       STRIDE threat model, SHA-256 audit chain
└── utils.py               Unit conversions
tests/
├── conftest.py            Fixtures and path setup
├── test_creep.py          39 tests — NIMS rate and rupture, Omega, hoop stress
├── test_oxidation.py      38 tests — parabolic kinetics, wall degradation
├── test_fatigue.py        43 tests — Coffin-Manson, thermal strain
├── test_creep_fatigue.py  36 tests — ASME III-5 envelope, damage rules
├── test_tube_model.py     46 tests — coupled simulation, failure record, key results
├── test_surrogate.py      21 tests — GBR training, cross-validation
├── test_monte_carlo.py    33 tests — LHS sampling, sensitivity
├── test_cybersecurity.py  37 tests — audit chain, STRIDE coverage
├── test_visualization.py  34 tests — project structure, figure generation
└── test_measured.py        6 tests — published data and hold-out criterion
validation/measured/       Published creep data, comparison script and figure
docs/
└── equations.html         Rendered (MathJax) governing-equations reference
run_all.py                 Cases, sweep, surrogate and all figures (about 1 minute)
```

## Quick Start

```bash
git clone https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater.git
cd integrity-code-series-week8-creep-fatigue-heater
pip install -r requirements.txt
python -m pytest tests/ -v
python run_all.py
```

## Key Assumptions

| Parameter | Value | Source | Flag |
|-----------|-------|--------|------|
| Internal pressure | 5.0 MPa | Catalytic reformer | [ASSUMED] |
| Design temperature | 580 C (853 K) | High-severity reformer | [ASSUMED] |
| Thermal cycle | 300 K, 8 cycles/yr | Startup/shutdown | [ASSUMED] |
| Oxide metal loss | 60% of scale | Spallation estimate | [ASSUMED] |
| Max wall loss | 40% of nominal | Retirement criterion | [ASSUMED] |
| Oxidation k_p0, Q_ox | 4.08e-4 m²/s, 250 kJ/mol | Not traced to a published table | [ASSUMED] |
| Omega, initial rate | 7.5, 3.2e-10 /s | Fixed values, not MPC data | [ASSUMED] |
| E, CTE | 160 GPa, 12.5e-6 /K | Typical for 9Cr-1Mo-V | [ASSUMED] |
| Creep rupture and minimum rate | Tables 7 and 9 | Kimura et al. 2025, T91 tube | Published |
| Coffin-Manson | Fournier 2008 | T91 at 500-600 C | Published |

## Limitations

- **Omega branch:** $\Omega$ and $\dot{\varepsilon}_0$ are fixed, so it does not respond to stress or temperature. It is not consistent with the NIMS laws: the NIMS rate is 2.8e-13 /s at design (extrapolated), about 1,200 times below $\dot{\varepsilon}_0$. Treat it as a demonstration of tertiary acceleration.
- **Oxidation coupling is weak:** with these kinetics the scale reaches 8.5 µm at 100,000 h and hoop stress rises 0.09%. Creep damage is set by temperature and initial stress.
- **Creep damage** uses a NIMS mean rupture curve, not an API 530 or code minimum curve.
- **Extrapolation:** the design and hot-spot cases are outside the creep data (see [Comparison with measurements](#comparison-with-measurements)).
- **Creep strain** is minimum rate times time, without primary or tertiary creep, so the 5% limit is not reached in the sweep.
- **Fatigue** uses a fully constrained elastic thermal strain, no hold-time effect and no through-wall gradient.
- **Temperature is constant** in each run. A hot spot is a uniform offset, not a transient.
- **Marathon Martinez** is context only. That failure was a short-term overheat during startup, not the long-term creep-fatigue modelled here.

## Cybersecurity (STRIDE)

STRIDE threat model with 7 assessed threats:
- **Spoofing:** Triple-redundant TMT with 2-of-3 voting
- **Tampering:** SHA-256 hash chain on all model parameters and outputs
- **Repudiation:** Immutable audit log for alarm overrides
- **Information Disclosure:** Role-based access to proprietary correlations
- **Denial of Service:** Local TMT data buffering for DCS communication loss
- **Elevation of Privilege:** Restricted alarm setpoint modification

## Escalation Table

| Week | Domain | Escalation |
|------|--------|------------|
| 1-6 | Corrosion / RBI | RBI, CUI, PINNs, minimum thickness, CCD automation |
| 7 | Hydrogen pipeline | Diffusion PDE, pit-to-crack, HA-FCG, LHS+GBR |
| **8** | **Creep-fatigue** | **New physics domain, triple coupling, Omega nonlinearity, ASME III-5** |

## References

1. API STD 530 — Calculation of Heater-Tube Thickness in Petroleum Refineries
2. API 579-1/ASME FFS-1 — Fitness-For-Service, Part 10 (Creep Assessment)
3. ASME Section III Division 5 — High Temperature Reactors
4. Kimura et al. (2025), Creep data sheet for 9Cr-1Mo-V-Nb steel tubes, plates and pipe, Sci. Technol. Adv. Mater.: Methods 5(1):2588872
5. Fournier et al. 2008, Int. J. Fatigue 30, 1797-1812
6. Wagner 1933, Z. Phys. Chem. 21B, 25-41
7. Marathon Martinez CSB Report (2025-03-13)

## Source Confidence Tiers

Every equation and constant in this package is tagged to its origin, in three tiers:

- **T1 (published form or paper):** the MPC Omega, Larson-Miller and parabolic oxidation equation forms; the NIMS 2025 T91 tube rupture and rate coefficients; the Coffin-Manson coefficients from Fournier et al. 2008.
- **T2 (derived):** the choice of the more damaging stress-regime branch of the NIMS regressions.
- **T3 (assumed):** every row flagged **[ASSUMED]** in the Key Assumptions table. The (0.1, 0.01) envelope intersection is the value commonly cited for 9Cr-1Mo-V in ASME III-5 and was not checked against the code text.

Where a value is an assumption rather than a standard number it is flagged, not presented as measured.

## Disclaimer

Research tool only. Not for design, fitness-for-service, or safety-critical decisions without site-specific calibration and independent PE review.

## License

MIT — Felipe Rocha. See [LICENSE](LICENSE).


## How to Cite

If this software contributes to your work, please cite both the software (this repository) and the underlying methods it implements.

**Software (archived release, previous creep laws):**

> Rocha, F. (2026). *Integrity Code Series - Week 8 - High-Temperature Creep-Fatigue Interaction in Fired Heater Tubes* (Version 1.0.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.20172467

**BibTeX:**

```bibtex
@software{rocha_2026_week8,
  author       = {Rocha, Felipe},
  title        = {{Integrity Code Series - Week 8 - High-Temperature Creep-Fatigue Interaction in Fired Heater Tubes}},
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.1},
  doi          = {10.5281/zenodo.20172467},
  url          = {https://doi.org/10.5281/zenodo.20172467}
}
```

The two DOIs Zenodo provides are:

| DOI                                  | What it points to                                                  |
|--------------------------------------|--------------------------------------------------------------------|
| `10.5281/zenodo.20172467` (concept)   | Always resolves to the latest version - use this for citation.     |
| `10.5281/zenodo.20172468` (version)   | Pinned to v1.0.1 specifically - use when reproducibility matters.  |

A machine-readable citation file is also available in [`CITATION.cff`](CITATION.cff) - GitHub will display a "Cite this repository" widget at the top right of the repo page that exports BibTeX / APA / RIS automatically.

## Integrity Code Series

Part of an ongoing series of physics-first integrity simulators by Felipe Rocha:

| # | Repo | Domain |
|---|---|---|
| Week 3 | [integrity-code-series-week3-f1-lap-simulation](https://github.com/felipearocha/integrity-code-series-week3-f1-lap-simulation) | F1 lap simulation (six-state model) |
| Week 6 | [integrity-code-series-week6-smartphone-galvanic](https://github.com/felipearocha/integrity-code-series-week6-smartphone-galvanic) | Smartphone galvanic corrosion (Laplace + Butler-Volmer) |
| Week 7 | [integrity-code-series-week7-h2-lferw](https://github.com/felipearocha/integrity-code-series-week7-h2-lferw) | LF-ERW H2 conversion (H diffusion + HA-FCG + B31.12-form MAOP) |
| **Week 8** | **[integrity-code-series-week8-creep-fatigue-heater](https://github.com/felipearocha/integrity-code-series-week8-creep-fatigue-heater)** | **Creep-fatigue 9Cr-1Mo (NIMS creep/Omega + Coffin-Manson) — this repo** |
| Week 9 | [integrity-code-series-week9-cui](https://github.com/felipearocha/integrity-code-series-week9-cui) | CUI thermohygro-electrochemical (2 PDEs + Butler-Volmer, Strang) |
| Week 10 | [integrity-code-series-week10-nnph-scc](https://github.com/felipearocha/integrity-code-series-week10-nnph-scc) | NNpHSCC full-physics (Chen-Sutherby-Xing + BS 7910) |
| Week 11 | [integrity-code-series-week11-erosion-corrosion-multiphase](https://github.com/felipearocha/integrity-code-series-week11-erosion-corrosion-multiphase) | Erosion-corrosion multiphase (NORSOK M-506 + DNV-RP-O501 + G119 + API 579 Part 5) |
| Bonus | [Vibration-Accelerated-Corrosion-Coupled-Mechano-Electrochemical-Simulation](https://github.com/felipearocha/Vibration-Accelerated-Corrosion-Coupled-Mechano-Electrochemical-Simulation) | Vibration-accelerated corrosion (SDOF + Butler-Volmer + Archard) |
| Bonus | [synthetic-integrity-digital-twin-piml](https://github.com/felipearocha/synthetic-integrity-digital-twin-piml) | Physics-informed neural-network surrogate |
| Bonus | [integrity-data-foundation](https://github.com/felipearocha/integrity-data-foundation) | Engineering data validation baseline |
