"""
feasibility.py
==============
Detection feasibility analysis for atmospheric Doppler spin-state
measurements on HWO target planets.

The core question:
  Given a planet with predicted Doppler asymmetry Dv_total (km/s),
  how many transits does HWO (or another telescope) need to detect
  the spin state at 5-sigma significance?

Physics
-------
The Doppler centroid precision for a high-resolution spectrograph:

    sigma_v = (c / R) / (sqrt(N_lines) * SNR_per_reselem)

where:
    c          = speed of light (km/s)
    R          = spectral resolving power
    N_lines    = number of useful molecular lines in the bandpass
    SNR_per_reselem = sqrt(N_photons per resolution element)

For detection: Dv_total / sigma_v > 5  (5-sigma threshold)

Required SNR:
    SNR_req = 5 * (c/R) / (sqrt(N_lines) * Dv_total)

Photon budget:
    N_photons proportional to  telescope_area * transit_duration * stellar_flux

Stellar flux in K-band (2.2 um, where CO lines are for warm planets):
    F_K ~ L_K(Teff) / (4*pi*d^2)
    approximated via blackbody peak + bolometric correction

References:
    Rodler & Lopez-Morales (2014) ApJ 781, 54
    Snellen et al. (2015) A&A 576, A59
    Marconi et al. (2022) SPIE 12184, ELT-HIRES specs
"""

import numpy as np
import math

# ─────────────────────────────────────────────────────────────────────────────
# Instrument presets
# ─────────────────────────────────────────────────────────────────────────────
INSTRUMENTS = {
    "HWO_6m": {
        "diameter_m":      6.0,
        "resolving_power": 100_000,
        "throughput":      0.12,      # end-to-end incl. atmosphere
        "n_lines_rocky":   15,        # H2O + CO lines, rocky/warm planet
        "n_lines_giant":   60,        # more lines for gas giant
        "wavelength_um":   1.6,       # H-band (H2O)
        "label":           "HWO 6m",
    },
    "ELT_HIRES": {
        "diameter_m":      39.0,
        "resolving_power": 100_000,
        "throughput":      0.10,
        "n_lines_rocky":   20,
        "n_lines_giant":   80,
        "wavelength_um":   1.6,
        "label":           "ELT-HIRES 39m",
    },
    "VLT_CRIRES": {
        "diameter_m":      8.2,
        "resolving_power": 100_000,
        "throughput":      0.08,
        "n_lines_rocky":   12,
        "n_lines_giant":   50,
        "wavelength_um":   2.3,       # K-band CO
        "label":           "VLT/CRIRES+ 8.2m",
    },
}

C_KMS     = 2.998e5     # km/s
H_PLANCK  = 6.626e-34   # J s
K_BOLTZ   = 1.381e-23   # J/K
AU_PC     = 206265.0    # AU per parsec
M_PROTON  = 1.673e-27   # kg
G_GRAV    = 6.674e-11   # m^3 / (kg s^2)
M_EARTH_KG = 5.972e24   # kg
R_EARTH_M  = 6.371e6    # m
R_SUN_M    = 6.957e8    # m
AU_M       = 1.496e11   # m


# ─────────────────────────────────────────────────────────────────────────────
def stellar_flux_photons(Teff_K, distance_pc, diameter_m, wavelength_um,
                          throughput, transit_duration_hr,
                          resolving_power=100_000):
    """
    Estimate photon count per resolution element during one transit.

    Uses a blackbody approximation at wavelength_um.  Real spectrographs
    would use a stellar model, but this is sufficient for an order-of-magnitude
    feasibility calculation.

    Parameters
    ----------
    Teff_K             : float   Stellar effective temperature (K)
    distance_pc        : float   Distance to the star (parsec)
    diameter_m         : float   Telescope primary diameter (m)
    wavelength_um      : float   Observing wavelength (micron)
    throughput         : float   System throughput (0-1)
    transit_duration_hr: float   Transit duration (hours)
    resolving_power    : float   Spectral resolving power R = lam / d_lam

    Returns
    -------
    float  Number of photons collected per resolution element during transit
    """
    c_ms      = C_KMS * 1e3              # speed of light in m/s
    lam_m     = wavelength_um * 1e-6     # wavelength in metres
    lam_hz    = c_ms / lam_m             # frequency (Hz)
    delta_lam = lam_m / resolving_power  # width of one resolution element
    delta_hz  = c_ms * delta_lam / lam_m**2

    # Planck function  B_nu (W / m^2 / Hz / sr) = (2 h nu^3 / c^2) / (e^(h nu / kT) - 1)
    x       = np.clip(H_PLANCK * lam_hz / (K_BOLTZ * max(Teff_K, 100.0)), 1e-6, 700.0)
    B_nu    = (2.0 * H_PLANCK * lam_hz**3 / c_ms**2) / np.expm1(x)
    # Solid angle of stellar disk (approximate using main-sequence R-M relation)
    R_star_Rsun = (Teff_K / 5778.0) ** 1.5
    R_star_m    = R_star_Rsun * 6.957e8
    d_m         = distance_pc * 3.086e16
    omega_star  = np.pi * (R_star_m / d_m)**2   # sr (already includes pi for Lambertian disk flux)

    # Flux density at telescope (W / m^2 / Hz): F_nu = pi * B_nu * (R_*/d)^2 = B_nu * omega_star
    F_nu = B_nu * omega_star

    # Photons per res-element during transit
    A_tel       = np.pi * (diameter_m / 2.0)**2
    t_obs_s     = transit_duration_hr * 3600.0
    E_photon    = H_PLANCK * lam_hz
    N_photons   = (F_nu * delta_hz * A_tel * t_obs_s * throughput) / E_photon

    return max(float(N_photons), 1.0)


def atmospheric_transit_depth(R_planet_Rearth, M_planet_Mearth, M_star_Msun,
                              T_eq_K, n_scale_heights=5.0):
    """
    Estimate the atmospheric transmission signal contrast delta_atm:

        delta_atm = 2 * R_p * (N_H * H) / R_*^2

    where H = k_B * T_eq / (mu * g) is the atmospheric scale height,
    g = G * M_p / R_p^2, and mu is the mean molecular weight (28 m_p for
    rocky secondary atmospheres, 2.3 m_p for H2/He-dominated atmospheres).
    """
    R_p = R_planet_Rearth * R_EARTH_M
    M_p = max(M_planet_Mearth, 0.05) * M_EARTH_KG
    R_s = (M_star_Msun ** 0.80) * R_SUN_M
    g   = G_GRAV * M_p / (R_p ** 2)
    mu  = (28.0 if R_planet_Rearth < 2.0 else 2.3) * M_PROTON
    H   = K_BOLTZ * max(T_eq_K, 50.0) / (mu * g)
    delta_atm = (2.0 * R_p * n_scale_heights * H) / (R_s ** 2)
    return float(max(delta_atm, 1e-8))


def sigma_v(instrument_key, n_photons, R_planet_Rearth, delta_atm=1e-4):
    """
    Doppler velocity precision for one transit in transmission spectroscopy.

    sigma_v = (c/R) / (sqrt(N_lines) * SNR_atm)

    where SNR_atm = delta_atm * sqrt(N_photons_per_reselem) accounts for the
    planetary atmospheric annulus contrast relative to the stellar continuum.
    """
    inst    = INSTRUMENTS[instrument_key]
    R       = inst["resolving_power"]
    n_lines = inst["n_lines_rocky"] if R_planet_Rearth < 5.0 else inst["n_lines_giant"]
    snr_atm = max(delta_atm * np.sqrt(max(n_photons, 1.0)), 1e-12)
    return float(C_KMS / (R * np.sqrt(n_lines) * snr_atm))


def transits_needed(dv_total_kms, sigma_v_per_transit, detection_sigma=5.0):
    """
    Number of transits required for detection at given sigma level.

    sigma_v improves as 1/sqrt(N_transits), so:
        N_transits = (detection_sigma * sigma_v_per_transit / dv_total)^2

    Capped at 999 to flag "impractical".
    """
    if dv_total_kms <= 0.0:
        return 999
    n = (detection_sigma * sigma_v_per_transit / dv_total_kms) ** 2
    return int(min(math.ceil(n), 999))


# ─────────────────────────────────────────────────────────────────────────────
class DetectionFeasibilityAnalyser:
    """
    Compute and rank HWO/ELT detection feasibility for all planets in
    the batch results DataFrame.

    Usage
    -----
    dfa = DetectionFeasibilityAnalyser(df_batch_with_doppler)
    df_feas = dfa.run(instrument="HWO_6m")
    dfa.print_priority_table(df_feas)
    """

    # Typical transit durations by planet type (rough scaling with a^0.5)
    T_TRANSIT_FRAC = 0.01   # transit duration / orbital period (geometric mean)

    def __init__(self, df):
        """
        Parameters
        ----------
        df : pd.DataFrame  Must contain columns from batch_processor output
                           including dv_total_kms, a_AU, P_orb_days,
                           R_planet_Rearth, M_star_Msun, Teff_K, distance_pc
        """
        self.df = df.copy()

    @staticmethod
    def estimate_distance_pc(M_star_Msun, Teff_K, apparent_mag_V=6.0):
        """
        Very rough distance estimate from stellar luminosity and apparent mag.
        For most HWO targets the distance is known; this is a fallback.

        L ~ M^4 (mass-luminosity), absolute_V from solar calibration.
        """
        L_solar = M_star_Msun ** 3.5
        M_V     = 4.83 - 2.5 * np.log10(max(L_solar, 0.001))
        dist_pc = 10 ** ((apparent_mag_V - M_V + 5) / 5.0)
        return float(np.clip(dist_pc, 0.5, 1000.0))

    @staticmethod
    def transit_duration_hr(a_AU, P_orb_days, M_star_Msun, R_planet_Rearth,
                             b=0.3):
        """
        Geometric transit duration (Winn 2010):
            T_14 = (P/pi) * arcsin( R_* / a * sqrt((1+Rp/R*)^2 - b^2) )

        Uses Demircan & Kahraman (1991) stellar radius from mass.
        """
        R_SUN_IN_REARTH = 109.076
        R_star_Rsun     = M_star_Msun ** 0.80
        R_star_Rearth   = R_star_Rsun * R_SUN_IN_REARTH
        p_ratio         = R_planet_Rearth / R_star_Rearth
        AU_IN_REARTH    = 1.496e11 / 6.371e6

        a_Rearth = a_AU * AU_IN_REARTH
        arg      = (R_star_Rearth / a_Rearth) * np.sqrt(
            max((1 + p_ratio)**2 - b**2, 0.0)
        )
        arg      = float(np.clip(arg, 0.0, 1.0))
        T_days   = (P_orb_days / np.pi) * np.arcsin(arg)
        return float(T_days * 24.0)    # hours

    def run(self, instrument="HWO_6m", detection_sigma=5.0):
        """
        Compute feasibility for every planet.

        Adds columns:
            T_transit_hr       Transit duration (hours)
            N_photons_transit  Photon count per transit per res-elem
            sigma_v_kms        Doppler velocity precision per transit (km/s)
            N_transits_HWO     Transits needed for 5-sigma detection
            feasible_10        True if detectable in <= 10 transits
            priority_score     1/N_transits (higher = easier target)
            instrument         Instrument label used

        Returns
        -------
        pd.DataFrame  Sorted by priority_score descending
        """
        inst    = INSTRUMENTS[instrument]
        records = []

        for _, row in self.df.iterrows():
            pname   = str(row.get("planet_name", "?"))
            a       = float(row.get("a_AU", 1.0))
            P_days  = float(row.get("P_orb_days", 365.0))
            R_p     = float(row.get("R_planet_Rearth", 1.0))
            M_s     = float(row.get("M_star_Msun", 1.0))
            Teff_raw = row.get("Teff_K", 5778.0)
            Teff     = 5778.0 if (Teff_raw is None or not np.isfinite(float(Teff_raw))) else float(Teff_raw)
            dv       = float(row.get("dv_total_kms", 0.0))
            dist_raw = row.get("distance_pc", None)
            d_pc     = (
                float(dist_raw)
                if (dist_raw is not None and np.isfinite(float(dist_raw)))
                else self.estimate_distance_pc(M_s, Teff)
            )

            T_tr_hr = self.transit_duration_hr(a, P_days, M_s, R_p)

            N_ph = stellar_flux_photons(
                Teff, d_pc,
                inst["diameter_m"],
                inst["wavelength_um"],
                inst["throughput"],
                T_tr_hr,
                resolving_power=inst["resolving_power"],
            )

            teq_raw = row.get("T_eq_K", None)
            if teq_raw is not None and np.isfinite(float(teq_raw)):
                T_eq = float(teq_raw)
            else:
                R_s_m = (M_s ** 0.80) * R_SUN_M
                T_eq = Teff * np.sqrt(R_s_m / (2.0 * a * AU_M)) * (0.7 ** 0.25)

            mp_raw = row.get("M_planet_Mearth", None)
            M_p_e  = float(mp_raw) if (mp_raw is not None and np.isfinite(float(mp_raw))) else (R_p ** 2.0)

            d_atm    = atmospheric_transit_depth(R_p, M_p_e, M_s, T_eq)
            sv       = sigma_v(instrument, N_ph, R_p, delta_atm=d_atm)
            N_tr     = transits_needed(dv, sv, detection_sigma)
            snr_1tr  = dv / max(sv, 1e-12) if dv > 0.0 else 0.0
            n_exact  = (detection_sigma / snr_1tr) ** 2 if snr_1tr > 0.0 else float("inf")
            score    = 1.0 / max(n_exact, 1e-6) if np.isfinite(n_exact) else 0.0
            R_s_m    = (M_s ** 0.80) * R_SUN_M
            p_tr_pct = float(min(100.0 * R_s_m / max(a * AU_M, 1.0), 100.0))

            records.append({
                "planet_name":        pname,
                "dv_total_kms":       round(dv, 4),
                "T_transit_hr":       round(T_tr_hr, 3),
                "transit_prob_pct":   round(p_tr_pct, 3),
                "N_photons_transit":  int(N_ph),
                "delta_atm":          round(d_atm, 7),
                "sigma_v_kms":        round(sv, 5),
                "snr_per_transit":    round(float(snr_1tr), 3),
                "N_transits_exact":   round(float(n_exact), 4) if np.isfinite(n_exact) else 999.0,
                "N_transits_needed":  N_tr,
                "feasible_10":        N_tr <= 10,
                "priority_score":     round(score, 5),
                "instrument":         inst["label"],
                "distance_pc":        round(d_pc, 2),
            })

        import pandas as pd
        df_out = pd.DataFrame(records).sort_values(
            "priority_score", ascending=False
        ).reset_index(drop=True)
        df_out["priority_rank"] = range(1, len(df_out) + 1)
        return df_out

    @staticmethod
    def print_priority_table(df_feas, top_n=20):
        """Print the top-N planets as a formatted priority table."""
        print("\n" + "="*94)
        print("  DETECTION FEASIBILITY RANKING  (top {})".format(top_n))
        print("="*94)
        print(f"  {'Rank':<5} {'Planet':<18} {'Dv (km/s)':<10} "
              f"{'sigma_v':<10} {'SNR/tr':<9} {'P_tr%':<8} {'N_tr':<7} {'Feasible?'}")
        print("-"*94)
        for _, row in df_feas.head(top_n).iterrows():
            feas = "YES" if row["feasible_10"] else "no"
            print(f"  {int(row['priority_rank']):<5} "
                  f"{str(row['planet_name']):<18} "
                  f"{row['dv_total_kms']:<10.3f} "
                  f"{row['sigma_v_kms']:<10.4f} "
                  f"{row.get('snr_per_transit', 0.0):<9.2f} "
                  f"{row.get('transit_prob_pct', 0.0):<8.3f} "
                  f"{int(row['N_transits_needed']):<7} "
                  f"{feas}")
        print("="*94)
