"""
Comprehensive test suite for src/creep_engine.py.

Tests the NIMS minimum creep rate and rupture time, Omega method, hoop stress,
and integration routines. Includes edge cases, physics monotonicity, and known benchmarks.
"""

import csv
import os

import pytest
import numpy as np


class TestMinCreepRate:
    """Tests for the minimum creep rate."""

    def test_zero_stress_gives_zero_rate(self, creep_engine):
        """Zero applied stress should give zero creep rate."""
        rate = creep_engine.min_creep_rate(sigma=0.0, T=873.15)
        assert rate == 0.0, "Zero stress must give zero creep rate"

    def test_negative_stress_gives_zero_rate(self, creep_engine):
        """Negative stress is unphysical and should return zero."""
        rate = creep_engine.min_creep_rate(sigma=-1.0e6, T=873.15)
        assert rate == 0.0

    def test_zero_temperature_gives_zero_rate(self, creep_engine):
        """Zero absolute temperature is unphysical, returns zero."""
        rate = creep_engine.min_creep_rate(sigma=1.0e8, T=0.0)
        assert rate == 0.0

    def test_negative_temperature_gives_zero_rate(self, creep_engine):
        """Negative absolute temperature is unphysical, returns zero."""
        rate = creep_engine.min_creep_rate(sigma=1.0e8, T=-100.0)
        assert rate == 0.0

    def test_positive_stress_positive_rate(self, creep_engine):
        """Positive stress and temperature must give positive rate."""
        rate = creep_engine.min_creep_rate(sigma=100.0e6, T=873.15)
        assert rate > 0.0, "Positive stress must give positive rate"

    def test_rate_increases_with_temperature(self, creep_engine, config):
        """Creep rate increases exponentially with temperature."""
        T_low = 823.15  # 550 C
        T_high = 923.15  # 650 C
        sigma = 100.0e6  # 100 MPa

        rate_low = creep_engine.min_creep_rate(sigma, T_low)
        rate_high = creep_engine.min_creep_rate(sigma, T_high)

        assert rate_high > rate_low, "Rate must increase with temperature"
        assert rate_high / rate_low > 10.0, "Temperature dependence should be strong"

    def test_rate_increases_with_stress(self, creep_engine):
        """Creep rate increases with applied stress, across both stress regimes."""
        rates = [creep_engine.min_creep_rate(s * 1e6, 873.15) for s in range(30, 340, 5)]
        assert all(b > a for a, b in zip(rates, rates[1:]))
        assert rates[-1] / rates[0] > 100.0

    def test_known_benchmark_rate(self, creep_engine):
        """Table 9, low-stress branch, 100 MPa and 600 C (L = 2):
        (-32870.88 + 883.0962 * 2 + 1069.077 * 4) / 873.15 + 26.51684 = -4.2092,
        10^-4.2092 %/h = 6.178e-5 %/h = 1.716e-10 /s.
        """
        rate = creep_engine.min_creep_rate(100.0e6, 873.15)
        assert rate == pytest.approx(1.716e-10, rel=0.002)


def _table_8a():
    path = os.path.join(os.path.dirname(__file__), "..", "validation", "measured",
                        "nims2025_tube_rupture.csv")
    with open(path, encoding="utf-8") as f:
        return [(float(r["T_C"]), float(r["stress_MPa"]), float(r["time_h"]))
                for r in csv.DictReader(line for line in f if not line.startswith("#"))]


class TestNimsLaw:
    """Constants and behaviour of the sourced laws (Kimura et al. 2025)."""

    def test_coefficients_as_printed(self, config):
        """Table 7 (rupture) and Table 9 (minimum rate), T91 tube."""
        assert config.NIMS_RUPTURE == {
            "high": (36.09361, (76585.99, -48998.33, 22598.75, -4144.382)),
            "low": (20.77372, (27710.36, -1369.25, -734.7882)),
        }
        assert config.NIMS_RATE == {
            "high": (-43.25105, (-48063.72, -3456.799, 2890.537, 180.478)),
            "low": (-26.51684, (-32870.88, 883.0962, 1069.077)),
        }

    def test_returns_every_table_8a_strength(self, creep_engine):
        """All 33 T91 tube strengths of Table 8(a), 500 to 700 C, printed to 1 MPa."""
        rows = _table_8a()
        assert len(rows) == 33
        for T_C, stress, hours in rows:
            # The printed strength is rounded to 1 MPa: the time must lie within +/- 0.5 MPa
            assert (creep_engine.rupture_time((stress + 0.5) * 1e6, T_C + 273.15) <= hours
                    <= creep_engine.rupture_time((stress - 0.5) * 1e6, T_C + 273.15)), (T_C, stress)

    def test_half_proof_stress_boundary_misses_one_entry(self, creep_engine, config):
        """Why the shorter branch is used. Table 4 proof stress at 650 C puts 93 MPa in the
        low-stress regime, whose branch gives 1,736 h where Table 8(a) prints 1,000 h."""
        proof = 10 ** (2.7539 - 1.0376e-3 * 650 + 4.6529e-6 * 650**2 - 6.4261e-9 * 650**3)
        assert 93.0 < 0.5 * proof
        low = creep_engine._nims(config.NIMS_RUPTURE, 93.0e6, 923.15)["low"]
        assert 10**low == pytest.approx(1736.0, rel=0.005)

    def test_monkman_grant_consistency(self, creep_engine):
        """Rate x rupture time follows the Table 3 line, log10 t_r = 0.9594725
        - 0.8301514 log10(rate %/h), within twice its SEE of 0.091, everywhere in range."""
        checked = 0
        for T in range(773, 974, 5):
            for s in range(30, 336, 2):
                if creep_engine.is_extrapolated(s * 1e6, T):
                    continue
                rate = creep_engine.min_creep_rate(s * 1e6, T) * 3.6e5  # %/h
                t_r = creep_engine.rupture_time(s * 1e6, T)
                assert abs(np.log10(t_r) - 0.9594725 + 0.8301514 * np.log10(rate)) < 0.182
                assert 1.3 < rate * t_r < 6.3  # percent, as at the Table 8(a) strengths
                checked += 1
        assert checked > 500

    def test_design_point_is_extrapolated(self, creep_engine):
        """42.5 MPa, 580 C ruptures at millions of hours; the source stops at 1e5."""
        assert creep_engine.rupture_time(42.5e6, 853.15) > 1.0e6
        assert creep_engine.is_extrapolated(42.5e6, 853.15)

    def test_validity_limits(self, creep_engine):
        assert not creep_engine.is_extrapolated(100.0e6, 873.15)
        assert creep_engine.is_extrapolated(100.0e6, 760.0)  # below 500 C
        assert creep_engine.is_extrapolated(29.0e6, 923.15)  # below 30 MPa
        assert creep_engine.is_extrapolated(300.0e6, 923.15)  # rupture under 100 h


class TestRuptureTime:
    """Behaviour of the mean rupture time."""

    def test_zero_stress_never_ruptures(self, creep_engine):
        assert creep_engine.rupture_time(0.0, 873.15) == np.inf

    def test_higher_temperature_shorter_life(self, creep_engine):
        assert creep_engine.rupture_time(100.0e6, 923.15) < creep_engine.rupture_time(100.0e6, 823.15)

    def test_higher_stress_shorter_life(self, creep_engine):
        for T in (773.15, 873.15, 973.15):
            times = [creep_engine.rupture_time(s * 1e6, T) for s in range(20, 450, 5)]
            assert all(b < a for a, b in zip(times, times[1:]))


class TestOmegaCreepRate:
    """Tests for MPC Omega method creep rate."""

    def test_increases_with_accumulated_strain(self, creep_engine, config):
        """Omega method rate increases exponentially with creep strain."""
        T = 873.15
        sigma = 100.0e6

        eps0 = 0.0
        eps1 = 0.005
        eps2 = 0.015

        rate0 = creep_engine.omega_creep_rate(eps0, T, sigma)
        rate1 = creep_engine.omega_creep_rate(eps1, T, sigma)
        rate2 = creep_engine.omega_creep_rate(eps2, T, sigma)

        assert rate0 < rate1 < rate2, "Rate must increase with strain"

    def test_initial_rate_at_zero_strain(self, creep_engine, config):
        """At zero strain, rate should equal eps_dot_0."""
        T = 873.15
        sigma = 100.0e6
        eps = 0.0

        rate = creep_engine.omega_creep_rate(eps, T, sigma)

        # Should be approximately eps_dot_0
        assert abs(rate - config.OMEGA_EPS_DOT_0) < 1.0e-11, \
            "Rate at zero strain must equal eps_dot_0"

    def test_characteristic_strain_reached_before_rupture(self, creep_engine, config):
        """eps = 1/Omega occurs at (1 - 1/e) * t_r, from eps(t) = -ln(1 - t/t_r)/Omega."""
        eps_c = creep_engine.omega_characteristic_strain()
        assert abs(eps_c - 1.0 / config.OMEGA_PARAM) < 1.0e-10

        t_r = creep_engine.omega_rupture_time()
        times, strains, _ = creep_engine.integrate_creep_omega(
            lambda t, eps: 100.0e6, 873.15, t_r / 20000, 1.5 * t_r
        )
        assert abs(times[-1] / t_r - (1.0 - np.exp(-1.0))) < 0.002


class TestOmegaRuptureTime:
    """Tests for Omega method rupture time."""

    def test_rupture_time_formula(self, creep_engine, config):
        """t_r = 1 / (Omega * eps_dot_0)."""
        t_r = creep_engine.omega_rupture_time()
        expected = 1.0 / (config.OMEGA_PARAM * config.OMEGA_EPS_DOT_0)

        assert abs(t_r - expected) < 1.0e-15, "Rupture time formula incorrect"

    def test_positive_rupture_time(self, creep_engine):
        """Rupture time must be positive."""
        t_r = creep_engine.omega_rupture_time()
        assert t_r > 0.0


class TestHoopStress:
    """Tests for thin-wall hoop stress formula."""

    def test_thin_wall_formula_correctness(self, creep_engine):
        """Verify Barlow's formula: sigma = P*D_mean/(2*t)."""
        pressure = 5.0e6  # 5 MPa
        od = 0.1143  # m
        wt = 0.00635  # m

        sigma = creep_engine.hoop_stress_thin_wall(pressure, od, wt)

        d_mean = od - wt
        expected = pressure * d_mean / (2.0 * wt)

        assert abs(sigma - expected) < 1.0, "Hoop stress formula incorrect"

    def test_zero_wall_gives_infinity(self, creep_engine):
        """Zero wall thickness should give infinite stress."""
        pressure = 5.0e6
        od = 0.1143
        wt = 0.0

        sigma = creep_engine.hoop_stress_thin_wall(pressure, od, wt)
        assert sigma == np.inf, "Zero wall must give infinite stress"

    def test_negative_wall_gives_infinity(self, creep_engine):
        """Negative wall thickness (unphysical) gives infinity."""
        pressure = 5.0e6
        od = 0.1143
        wt = -0.01

        sigma = creep_engine.hoop_stress_thin_wall(pressure, od, wt)
        assert sigma == np.inf

    def test_stress_decreases_with_wall_thickness(self, creep_engine):
        """Hoop stress decreases as wall thickness increases."""
        pressure = 5.0e6
        od = 0.1143

        wt1 = 0.005
        wt2 = 0.010

        sigma1 = creep_engine.hoop_stress_thin_wall(pressure, od, wt1)
        sigma2 = creep_engine.hoop_stress_thin_wall(pressure, od, wt2)

        assert sigma1 > sigma2, "Stress must decrease with wall thickness"

    def test_stress_increases_with_pressure(self, creep_engine):
        """Hoop stress increases linearly with pressure."""
        od = 0.1143
        wt = 0.00635

        p1 = 3.0e6
        p2 = 6.0e6

        sigma1 = creep_engine.hoop_stress_thin_wall(p1, od, wt)
        sigma2 = creep_engine.hoop_stress_thin_wall(p2, od, wt)

        ratio = sigma2 / sigma1
        assert abs(ratio - 2.0) < 0.01, "Stress should scale linearly with pressure"

    def test_stress_increases_with_od(self, creep_engine):
        """Hoop stress increases with outside diameter (at constant ID)."""
        pressure = 5.0e6
        wt = 0.00635

        od1 = 0.1
        od2 = 0.15

        sigma1 = creep_engine.hoop_stress_thin_wall(pressure, od1, wt)
        sigma2 = creep_engine.hoop_stress_thin_wall(pressure, od2, wt)

        assert sigma2 > sigma1, "Stress should increase with OD"


class TestMinRateIntegration:
    """Tests for minimum-rate creep integration routine."""

    def test_integration_runs_without_error(self, creep_engine):
        """Basic integration should complete."""
        T = 873.15
        dt_s = 100.0  # 100 second time step
        total_time_s = 1000.0  # 1000 seconds

        # Constant stress function
        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_min_rate(
            sigma_func, T, dt_s, total_time_s
        )

        assert len(times) > 0
        assert len(strains) == len(times)
        assert len(rates) == len(times)

    def test_integration_converges(self, creep_engine):
        """Integration should show monotonic strain accumulation."""
        T = 873.15
        dt_s = 100.0
        total_time_s = 10000.0

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_min_rate(
            sigma_func, T, dt_s, total_time_s
        )

        # Strains should be monotonically increasing
        for i in range(len(strains)-1):
            assert strains[i+1] >= strains[i], "Strain must increase monotonically"

    def test_integration_respects_max_strain(self, creep_engine):
        """Integration should stop at max_strain criterion."""
        T = 873.15
        dt_s = 10.0
        total_time_s = 1.0e6  # Long time
        max_strain = 0.02

        sigma_const = 200.0e6  # High stress for faster creep
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_min_rate(
            sigma_func, T, dt_s, total_time_s, max_strain=max_strain
        )

        # Final strain should not exceed max_strain by much
        assert strains[-1] <= max_strain * 1.01, \
            "Final strain should not significantly exceed max_strain"

    def test_integration_rates_positive(self, creep_engine):
        """All creep rates during integration should be positive."""
        T = 873.15
        dt_s = 100.0
        total_time_s = 5000.0

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_min_rate(
            sigma_func, T, dt_s, total_time_s
        )

        assert all(r >= 0.0 for r in rates), "All rates must be non-negative"

    def test_integration_time_array_consistent(self, creep_engine):
        """Time array should be consistent with dt and total_time."""
        T = 873.15
        dt_s = 200.0
        total_time_s = 2000.0

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_min_rate(
            sigma_func, T, dt_s, total_time_s
        )

        # Times should increase with roughly constant steps
        assert times[0] == 0.0, "First time should be zero"
        assert times[-1] <= total_time_s + dt_s, "Last time should not exceed total"


class TestOmegaIntegration:
    """Tests for Omega creep integration routine."""

    def test_omega_integration_runs(self, creep_engine):
        """Omega integration should complete without error."""
        T = 873.15
        dt_s = 100.0
        total_time_s = 100000.0

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_omega(
            sigma_func, T, dt_s, total_time_s
        )

        assert len(times) > 0
        assert len(strains) == len(times)

    def test_omega_integration_reaches_characteristic_strain(self, creep_engine, config):
        """Omega integration should reach the characteristic strain 1/Omega given enough time."""
        T = 873.15
        # Omega rupture time = 1/(Omega * eps_dot_0)
        # Use long enough total time to actually reach rupture
        omega = config.OMEGA_PARAM
        eps_dot_0 = config.OMEGA_EPS_DOT_0
        t_rupture_s = 1.0 / (omega * eps_dot_0)
        dt_s = t_rupture_s / 500  # 500 steps to reach rupture
        total_time_s = t_rupture_s * 1.5  # 50% margin

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_omega(
            sigma_func, T, dt_s, total_time_s
        )

        characteristic_strain = 1.0 / omega

        assert strains[-1] > characteristic_strain * 0.9, \
            "Should approach the characteristic strain"

    def test_omega_rates_increasing(self, creep_engine):
        """Omega rates should accelerate as strain increases."""
        T = 873.15
        dt_s = 100.0
        total_time_s = 100000.0

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_omega(
            sigma_func, T, dt_s, total_time_s
        )

        # Rates should generally increase
        early_rate = rates[len(rates)//4]
        late_rate = rates[-2]

        assert late_rate > early_rate, "Omega rates should accelerate with strain"

    def test_omega_integration_with_custom_params(self, creep_engine):
        """Omega integration with custom omega and eps_dot_0."""
        T = 873.15
        dt_s = 100.0
        total_time_s = 10000.0
        omega_custom = 5.0
        eps_dot_0_custom = 1.0e-10

        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const

        times, strains, rates = creep_engine.integrate_creep_omega(
            sigma_func, T, dt_s, total_time_s,
            omega=omega_custom, eps_dot_0=eps_dot_0_custom
        )

        assert len(times) > 0
        assert strains[-1] > 0.0


class TestIntegrationMonotonicity:
    """Physics monotonicity checks for integrations."""

    def test_temperature_monotonicity_min_rate(self, creep_engine):
        """Higher temperature should accelerate creep."""
        dt_s = 100.0
        total_time_s = 5000.0
        sigma_const = 100.0e6
        def sigma_func(t, eps):
            return sigma_const
        max_strain = 0.01

        times_low, strains_low, _ = creep_engine.integrate_creep_min_rate(
            sigma_func, T=823.15, dt_s=dt_s, total_time_s=total_time_s,
            max_strain=max_strain
        )
        times_high, strains_high, _ = creep_engine.integrate_creep_min_rate(
            sigma_func, T=923.15, dt_s=dt_s, total_time_s=total_time_s,
            max_strain=max_strain
        )

        # Higher temperature should accumulate more strain in same time
        assert strains_high[-1] > strains_low[-1], \
            "Higher T should produce more creep strain"

    def test_stress_monotonicity_min_rate(self, creep_engine):
        """Higher stress should accelerate creep."""
        dt_s = 100.0
        total_time_s = 10000.0
        T = 873.15
        max_strain = 0.01

        sigma_low = 80.0e6
        sigma_high = 150.0e6

        def sigma_func_low(t, eps):
            return sigma_low

        def sigma_func_high(t, eps):
            return sigma_high

        times_low, strains_low, _ = creep_engine.integrate_creep_min_rate(
            sigma_func_low, T, dt_s, total_time_s, max_strain=max_strain
        )
        times_high, strains_high, _ = creep_engine.integrate_creep_min_rate(
            sigma_func_high, T, dt_s, total_time_s, max_strain=max_strain
        )

        # Higher stress should accumulate more strain in same time
        assert strains_high[-1] > strains_low[-1], \
            "Higher stress should produce more creep strain"
