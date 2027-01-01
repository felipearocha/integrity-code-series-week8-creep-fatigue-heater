"""
Configuration: Material properties, operating conditions, and simulation parameters.

Material: 9Cr-1Mo-V-Nb (ASME Grade T91 / P91)
References: API 530, API 579-1/ASME FFS-1, Kimura et al. (2025) NIMS Grade 91 creep data sheet

All parameters are anchored to published data with [ASSUMED] flags
where engineering judgment was applied.
"""

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
R_GAS = 8.314  # J/(mol*K), universal gas constant

# ---------------------------------------------------------------------------
# Tube geometry (typical refinery radiant tube)
# ---------------------------------------------------------------------------
TUBE_OD = 0.1143  # m, 4.5 inch OD [ASSUMED]
TUBE_WT_NOMINAL = 0.00635  # m, 0.250 inch nominal wall [ASSUMED]
TUBE_ID = TUBE_OD - 2 * TUBE_WT_NOMINAL  # m
TUBE_LENGTH = 12.0  # m [ASSUMED] typical radiant tube length

# ---------------------------------------------------------------------------
# Operating conditions (design basis)
# ---------------------------------------------------------------------------
INTERNAL_PRESSURE = 5.0e6  # Pa, 725 psi [ASSUMED] catalytic reformer
DESIGN_TEMPERATURE = 853.15  # K (580 C) [ASSUMED] high-severity reformer
AMBIENT_TEMPERATURE = 298.15  # K

# Thermal cycling parameters
STARTUP_RATE = 50.0  # K/hr, controlled startup ramp [ASSUMED]
SHUTDOWN_RATE = 30.0  # K/hr [ASSUMED]
DELTA_T_CYCLE = 300.0  # K, thermal cycle amplitude (580C - 280C) [ASSUMED]
CYCLES_PER_YEAR = 8.0  # planned + unplanned shutdowns [ASSUMED]

# ---------------------------------------------------------------------------
# 9Cr-1Mo (T91) material properties
# ---------------------------------------------------------------------------
# Elastic properties
YOUNGS_MODULUS = 160.0e9  # Pa at 580 C [ASSUMED] typical for 9Cr-1Mo-V
POISSONS_RATIO = 0.30  # [ASSUMED] typical for ferritic steel
CTE = 12.5e-6  # 1/K, mean CTE 20-565C [ASSUMED] typical for 9Cr-1Mo-V

# ---------------------------------------------------------------------------
# Creep rupture time and minimum creep rate, Grade T91 tube [SOURCE]
# K. Kimura et al. (2025), Sci. Technol. Adv. Mater.: Methods 5(1):2588872,
# doi:10.1080/27660400.2025.2588872, CC BY 4.0. Coefficients as printed.
# Larson-Miller region-splitting regressions of NIMS tests on six tube heats:
#   log10(y) = (b0 + b1 L + b2 L^2 + b3 L^3) / (T_C + 273.15) - C, L = log10(stress in MPa)
# One branch for the high-stress and one for the low-stress regime.
# These are mean (average) curves, not minimum rupture strength curves.
# ---------------------------------------------------------------------------
NIMS_RUPTURE = {  # Table 7, y = rupture time [h]; SEE 0.158 (high), 0.150 (low)
    "high": (36.09361, (7.658599e4, -4.899833e4, 2.259875e4, -4.144382e3)),
    "low": (20.77372, (2.771036e4, -1.369250e3, -7.347882e2)),
}
NIMS_RATE = {  # Table 9, y = minimum creep rate [%/h]; SEE 0.229 (high), 0.141 (low)
    "high": (-43.25105, (-4.806372e4, -3.456799e3, 2.890537e3, 1.804780e2)),
    "low": (-26.51684, (-3.287088e4, 8.830962e2, 1.069077e3)),
}
# Validity range: temperatures, strengths and rupture times (100 to 1e5 h) of Table 8(a).
# A state outside it is flagged as extrapolated.
CREEP_VALID_T_K = (773.15, 973.15)  # 500 to 700 C
CREEP_VALID_STRESS_PA = (30.0e6, 335.0e6)
CREEP_VALID_RUPTURE_H = (1.0e2, 1.0e5)

# ---------------------------------------------------------------------------
# MPC Omega method (API 579-1 Part 10)
# eps_dot = eps_dot_0 * exp(Omega * eps_cr)
# Omega and eps_dot_0 are fixed here: they do not vary with stress or temperature
# ---------------------------------------------------------------------------
OMEGA_PARAM = 7.5  # dimensionless [ASSUMED]
OMEGA_EPS_DOT_0 = 3.2e-10  # 1/s, initial strain rate [ASSUMED]
# Scatter band factors (API 579-1)
OMEGA_DELTA_CD = 0.0  # creep ductility adjustment [default = 0]
OMEGA_DELTA_SR = 0.0  # scatter band adjustment [default = 0]

# ---------------------------------------------------------------------------
# Oxidation kinetics (parabolic law)
# x^2 = k_p * t   where x = oxide thickness (m), t = time (s)
# k_p = k_p0 * exp(-Q_ox / (R*T))
# Kinetics not traced to a published table [ASSUMED]
# ---------------------------------------------------------------------------
OXIDE_KP0 = 4.08e-4  # m^2/s, pre-exponential [ASSUMED]
OXIDE_Q = 250.0e3  # J/mol, activation energy [ASSUMED]
OXIDE_PILLING_BEDWORTH = 2.07  # PBR for Fe2O3/Cr2O3 on Fe-9Cr [ASSUMED]
# Effective wall loss factor: not all oxide is structural loss
# Typically ~50-70% of oxide thickness is effective metal loss
OXIDE_METAL_LOSS_FRACTION = 0.60  # [ASSUMED]

# ---------------------------------------------------------------------------
# Coffin-Manson fatigue parameters at 565 C for T91
# Delta_eps_total = C1 * Nf^(-beta1) + C2 * Nf^(-beta2)
# Elastic term (Basquin) + Plastic term (Coffin-Manson)
# From Fournier et al. 2008, Int. J. Fatigue
# ---------------------------------------------------------------------------
FATIGUE_C1 = 0.0045  # elastic coefficient [Fournier 2008]
FATIGUE_BETA1 = 0.085  # Basquin exponent [Fournier 2008]
FATIGUE_C2 = 0.48  # plastic coefficient [Fournier 2008]
FATIGUE_BETA2 = 0.58  # Coffin-Manson exponent [Fournier 2008]

# ---------------------------------------------------------------------------
# Creep-fatigue interaction envelope (ASME Section III Div 5)
# Bilinear envelope for 9Cr-1Mo:
#   Intersection point: (D_f, D_c) = (0.1, 0.01), as commonly cited for ASME III-5
#   Corner points: (1,0), (0.1, 0.01), (0,1)
# Time fraction rule: sum(n/Nf) + sum(dt/tr) <= D_envelope
# ---------------------------------------------------------------------------
CF_INTERSECTION = (0.1, 0.01)  # (fatigue fraction, creep fraction)
# This is the most restrictive intersection in ASME III-5 for Gr91

# ---------------------------------------------------------------------------
# Monte Carlo / LHS parameters
# ---------------------------------------------------------------------------
MC_N_SAMPLES = 2000  # Latin Hypercube samples
MC_RANDOM_SEED = 42

# Parameter ranges for LHS sweep (min, max)
MC_RANGES = {
    "temperature_K": (833.15, 903.15),  # 560-630 C
    "pressure_Pa": (3.0e6, 7.0e6),  # 435-1015 psi
    "wall_thickness_m": (0.004, 0.007),  # degraded to nominal range
    "cycles_per_year": (4.0, 15.0),  # conservative to aggressive
    "delta_T_K": (200.0, 380.0),  # thermal cycle range
}

# ---------------------------------------------------------------------------
# Simulation control
# ---------------------------------------------------------------------------
SIM_TOTAL_HOURS = 100_000  # design life target (API 530)
SIM_DT_HOURS = 100  # time step for creep integration
SIM_MAX_CREEP_STRAIN = 0.05  # 5% failure criterion [ASSUMED]
SIM_MAX_WALL_LOSS_FRACTION = 0.40  # retire at 40% wall loss [ASSUMED]
