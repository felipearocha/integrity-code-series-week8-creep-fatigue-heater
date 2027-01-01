"""
Creep engine: NIMS Grade T91 rupture time and minimum creep rate, and MPC Omega.

Governing equations:
  Rupture: T * (C + log10(t_r)) = f(sigma)          (Larson-Miller, config.NIMS_RUPTURE)
  Rate:    T * (C + log10(rate)) = g(sigma)         (config.NIMS_RATE)
  Omega:   eps_dot = eps_dot_0 * exp(Omega * eps_cr)  [API 579-1 Part 10]
"""

import numpy as np
from . import config


def _nims(table: dict, sigma: float, T: float) -> dict:
    """log10(y) of each stress-regime branch of a NIMS regression (sigma [Pa], T [K])."""
    L = np.log10(sigma / 1.0e6)
    return {regime: sum(b * L**i for i, b in enumerate(coeff)) / T - C
            for regime, (C, coeff) in table.items()}


def rupture_time(sigma: float, T: float) -> float:
    """
    Mean rupture time [hours] of Grade T91 tube at stress sigma [Pa] and T [K].

    The source splits the two regimes at 50 % of the 0.2 % proof stress. Applied
    literally (its Table 4) that misses one Table 8(a) entry and jumps at the
    boundary. The shorter of the two branch times is used here: it returns every
    Table 8(a) entry and is continuous in stress.

    Returns inf for zero stress. Use is_extrapolated() to check the range.
    """
    if sigma <= 0.0 or T <= 0.0:
        return np.inf
    return float(10.0 ** min(_nims(config.NIMS_RUPTURE, sigma, T).values()))


def min_creep_rate(sigma: float, T: float) -> float:
    """
    Minimum (secondary) creep rate [1/s] of Grade T91 tube, sigma [Pa], T [K].

    The larger of the two branch rates, the counterpart of the shorter rupture time.
    """
    if sigma <= 0.0 or T <= 0.0:
        return 0.0
    pct_per_h = 10.0 ** max(_nims(config.NIMS_RATE, sigma, T).values())
    return float(pct_per_h / 100.0 / 3600.0)


def is_extrapolated(sigma: float, T: float) -> bool:
    """True outside the temperature, stress or rupture-time range of the source."""
    (T_lo, T_hi), (s_lo, s_hi) = config.CREEP_VALID_T_K, config.CREEP_VALID_STRESS_PA
    if not (T_lo <= T <= T_hi and s_lo <= sigma <= s_hi):
        return True
    t_lo, t_hi = config.CREEP_VALID_RUPTURE_H
    return not (t_lo <= rupture_time(sigma, T) <= t_hi)


def omega_creep_rate(eps_cr: float, T: float, sigma: float,
                     omega: float = None,
                     eps_dot_0: float = None) -> float:
    """
    MPC Omega method creep strain rate (API 579-1 Part 10).

    The Omega method captures tertiary creep acceleration:
      eps_dot = eps_dot_0 * exp(Omega * eps_cr)

    Parameters
    ----------
    eps_cr : float
        Accumulated creep strain (dimensionless).
    T : float
        Temperature [K]. Not used: Omega and eps_dot_0 are constants here.
    sigma : float
        Applied stress [Pa]. Not used: Omega and eps_dot_0 are constants here.
    omega : float, optional
        Omega parameter. Defaults to config value.
    eps_dot_0 : float, optional
        Initial strain rate [1/s]. Defaults to config value.

    Returns
    -------
    float
        Instantaneous creep strain rate [1/s].
    """
    if omega is None:
        omega = config.OMEGA_PARAM
    if eps_dot_0 is None:
        eps_dot_0 = config.OMEGA_EPS_DOT_0
    return eps_dot_0 * np.exp(omega * eps_cr)


def omega_characteristic_strain(omega: float = None) -> float:
    """
    Characteristic creep strain of the Omega law, 1 / Omega.

    Integrating eps_dot = eps_dot_0 * exp(Omega * eps) gives
      eps(t) = -ln(1 - t / t_r) / Omega,  t_r = 1 / (Omega * eps_dot_0)
    Strain diverges at t_r, so the law has no finite rupture strain.
    1 / Omega is reached at t = (1 - 1/e) * t_r = 0.632 * t_r, where the
    rate is e times the initial rate.

    Parameters
    ----------
    omega : float, optional
        Omega parameter.

    Returns
    -------
    float
        Characteristic strain (dimensionless).
    """
    if omega is None:
        omega = config.OMEGA_PARAM
    return 1.0 / omega


def omega_rupture_time(omega: float = None,
                       eps_dot_0: float = None) -> float:
    """
    Rupture time from Omega method.

    t_r = 1 / (Omega * eps_dot_0)

    Parameters
    ----------
    omega : float, optional
    eps_dot_0 : float, optional

    Returns
    -------
    float
        Rupture time [seconds].
    """
    if omega is None:
        omega = config.OMEGA_PARAM
    if eps_dot_0 is None:
        eps_dot_0 = config.OMEGA_EPS_DOT_0
    return 1.0 / (omega * eps_dot_0)


def integrate_creep_min_rate(sigma_func, T: float,
                           dt_s: float, total_time_s: float,
                           max_strain: float = 0.05):
    """
    Integrate the minimum creep rate over time with time-varying stress.

    Parameters
    ----------
    sigma_func : callable
        Function sigma(t, eps_cr) -> stress [Pa].
    T : float
        Temperature [K] (constant for this integration).
    dt_s : float
        Time step [seconds].
    total_time_s : float
        Total simulation time [seconds].
    max_strain : float
        Failure strain criterion.

    Returns
    -------
    times : ndarray
        Time array [s].
    strains : ndarray
        Creep strain array.
    rates : ndarray
        Strain rate array [1/s].
    """
    n_steps = int(total_time_s / dt_s)
    times = np.zeros(n_steps + 1)
    strains = np.zeros(n_steps + 1)
    rates = np.zeros(n_steps + 1)

    for i in range(n_steps):
        t = times[i]
        eps = strains[i]
        sigma = sigma_func(t, eps)
        rate = min_creep_rate(sigma, T)
        rates[i] = rate
        strains[i + 1] = eps + rate * dt_s
        times[i + 1] = t + dt_s
        if strains[i + 1] >= max_strain:
            # Truncate at failure
            times = times[:i + 2]
            strains = strains[:i + 2]
            rates = rates[:i + 2]
            rates[i + 1] = rate
            break
    else:
        rates[-1] = min_creep_rate(sigma_func(times[-1], strains[-1]), T)

    return times, strains, rates


def integrate_creep_omega(sigma_func, T: float,
                          dt_s: float, total_time_s: float,
                          omega: float = None,
                          eps_dot_0: float = None,
                          max_strain: float = None):
    """
    Integrate Omega creep model over time with time-varying stress.

    Parameters
    ----------
    sigma_func : callable
        Function sigma(t, eps_cr) -> stress [Pa].
    T : float
        Temperature [K].
    dt_s : float
        Time step [seconds].
    total_time_s : float
        Total simulation time [seconds].
    omega : float, optional
    eps_dot_0 : float, optional
    max_strain : float, optional
        Defaults to the characteristic strain 1/Omega, reached at 0.632 * t_r.
        Strain diverges at t_r, so a finite stop is always needed.

    Returns
    -------
    times, strains, rates : ndarrays
    """
    if omega is None:
        omega = config.OMEGA_PARAM
    if eps_dot_0 is None:
        eps_dot_0 = config.OMEGA_EPS_DOT_0
    if max_strain is None:
        max_strain = omega_characteristic_strain(omega)

    n_steps = int(total_time_s / dt_s)
    times = np.zeros(n_steps + 1)
    strains = np.zeros(n_steps + 1)
    rates = np.zeros(n_steps + 1)

    for i in range(n_steps):
        t = times[i]
        eps = strains[i]
        rate = omega_creep_rate(eps, T, sigma_func(t, eps), omega, eps_dot_0)
        rates[i] = rate
        strains[i + 1] = eps + rate * dt_s
        times[i + 1] = t + dt_s
        if strains[i + 1] >= max_strain:
            times = times[:i + 2]
            strains = strains[:i + 2]
            rates = rates[:i + 2]
            rates[i + 1] = rate
            break
    else:
        eps_final = strains[-1]
        rates[-1] = omega_creep_rate(eps_final, T,
                                      sigma_func(times[-1], eps_final),
                                      omega, eps_dot_0)

    return times, strains, rates


def hoop_stress_thin_wall(pressure: float, od: float,
                          wall_thickness: float) -> float:
    """
    Hoop stress for thin-walled cylinder (Barlow's formula per API 530).

    sigma = P * D_mean / (2 * t)

    Parameters
    ----------
    pressure : float
        Internal pressure [Pa].
    od : float
        Outside diameter [m].
    wall_thickness : float
        Effective wall thickness [m].

    Returns
    -------
    float
        Hoop stress [Pa].
    """
    if wall_thickness <= 0.0:
        return np.inf
    d_mean = od - wall_thickness
    return pressure * d_mean / (2.0 * wall_thickness)
