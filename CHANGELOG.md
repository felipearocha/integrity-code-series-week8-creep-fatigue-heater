# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Comparison data found after the law was fixed: 15 rupture times and minimum rates from a virgin Gr.91 plate (median model/measured 1.08 and 0.81), 9 rupture times from an aberrant service-exposed P91 elbow (over-predicted 23 to 513 times) and one base metal rate point. No model constant changed
- `compare.py` prints the inside/outside validity split and the stress for 100,000 h at 580 and 600 C

### Changed (results differ from v1.0.1)
- Minimum creep rate and rupture time are now the NIMS 2025 Grade T91 tube regressions (Kimura et al. 2025, Tables 7 and 9), replacing the Norton law (median 51x high against those data) and the three-anchor Larson-Miller fit. Of the two stress-regime branches the more damaging is used
- API: `norton_creep_rate` -> `min_creep_rate`, `rupture_time_api530` -> `rupture_time`, `integrate_creep_norton` -> `integrate_creep_min_rate`; `larson_miller_parameter` and `rupture_stress_from_lmp` removed
- States outside 500-700 C, 30-335 MPa or 100-100,000 h rupture are flagged as extrapolated. The design point is one of them
- Hold-out against 18 independent rupture tests, criterion fixed beforehand: virgin median 0.85, 4 of 6 within a factor of 2 (met, no margin); service-exposed 2 to 10 times long

The archived release (v1.0.1, Zenodo) predates this change and carries the previous creep laws.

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

### Fixed
- `simulate_tube_life`: a failed run reported 0 h and zeroed the last history entry. Omega baseline 0 h -> 36,300 h. All 457 failed sweep samples had 0 h life and 100% wall loss.
- `omega_rupture_strain` -> `omega_characteristic_strain`: 1/Omega is reached at 0.632 t_r, it is not a rupture strain
- `simulate_tube_life`: the envelope and wall-loss checks lagged the state by one step. Failure time was one step late, and a crossing in the last step was reported as survived. Sweep (200 h steps): interaction / rupture counts 204 / 253 -> 205 / 252; survivors 1,543 and the rounded correlations are unchanged; surrogate held-out R2 0.954 -> 0.952
- Stress beyond the LMP fit scored zero creep damage; it now counts as full damage
- README key results and sensitivity table now match the code: D_f 0.003 -> 0.006; the +40 C hot spot is inside the envelope (was "Fail"); Spearman -0.59/-0.50/+0.40/-0.15/-0.08 -> -0.53/-0.42/+0.34/0.00/-0.03
- pyproject: valid `build-backend`, so `pip install .` works; ruff target matches `requires-python`
- TEST_SUMMARY: counts match the collected suite
- Docstring of `omega_creep_rate`: `T` and `sigma` are not used

### Added
- `validation/measured/`: rupture time and minimum creep rate against published Grade 91 data (NIMS 2025, Shigeyama et al. 2024)
- `run_all.py` and `src/visualization.py`: every figure in `assets/` now comes from computed results and is regenerated

### Changed
- Oxidation rate constants, Omega constants, the Larson-Miller constant and fit, E and CTE are tagged `[ASSUMED]`: their cited tables and figures could not be verified
- Removed the Code Case N-812 and ORNL/TM-2018/868 cites and the Oxidation of Metals 64 cite for the same reason

### CI
- Remove the ruff format step, which always passed (`|| true`) over 19 unformatted files
- Bump checkout and setup-python to v7, cache to v6
- Dependabot keeps pip floors unless required and groups github-actions updates

## [1.0.1] - 2026-05-13

### Changed
- chore(release): prep v1.0.1 - Zenodo metadata, DOI badge, How to Cite
- chore(meta): add CI matrix, Dependabot, and Integrity Code Series cross-links
- Lint cleanup: unused imports, unused variables, lambda assignments

## [1.0.0] - 2026-04-09

### Added
- Norton power-law creep engine calibrated to NIMS Data Sheet 43A (T91 at 550-600C)
- MPC Omega method for tertiary creep acceleration per API 579-1 Part 10
- Larson-Miller parameter rupture prediction per API 530 7th Edition
- Parabolic oxidation model (Wagner 1933) with Quadakkers 2005 kinetics
- Coffin-Manson thermal fatigue with Fournier 2008 parameters for T91
- ASME Section III Division 5 creep-fatigue interaction envelope (Code Case N-812)
- Coupled tube life simulation with oxide-stress-creep feedback loop
- Gradient Boosted Regression surrogate model for fast life prediction
- Latin Hypercube Sampling Monte Carlo with Spearman sensitivity analysis
- SHA-256 audit chain and STRIDE threat model for cybersecurity
- 324 passing tests across 9 test files
- Hero figure, secondary plots, and animated GIF

### References
- Anchor: Marathon Martinez CSB Report (2025-03-13)
- API 530 7th Ed., API 579-1/ASME FFS-1 Part 10, ASME Section III Division 5
- NIMS Creep Data Sheet No. 43A (2014)
- Fournier et al. 2008, Int. J. Fatigue 30, 1797-1812
- Quadakkers et al. 2005, Oxidation of Metals 64, 175-209
- Maruyama et al. 2001 (activation energy)
