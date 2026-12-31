"""
TDD test suite for ExoTide-main.
Tests physical correctness, numerical invariants, edge cases, and module imports.
"""

import math
import os
import sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_direct_module_imports():
    """All modules must import cleanly from the repository root without module_2_tidal_rotation."""
    import rotation_analyser
    import rm_solver
    import lightcurve_tidal
    import synthetic_data
    import batch_processor
    import correlation_analysis
    import feasibility
    import plots

    assert hasattr(rotation_analyser, "RotationAnalyser")
    assert hasattr(rm_solver, "RMSolverMCMC")
    assert hasattr(rm_solver, "RMSolverMCMCExtended")
    assert hasattr(lightcurve_tidal, "LightcurveTidalAnalyser")
    assert hasattr(synthetic_data, "SyntheticTidalDataset")
    assert hasattr(batch_processor, "BatchTidalProcessor")
    assert hasattr(correlation_analysis, "CorrelationAnalyser")
    assert hasattr(feasibility, "DetectionFeasibilityAnalyser")
    assert callable(plots.plot_batch_locking_map)


def test_gladman_sync_timescale_prefactor_and_sensitivity_forwarding():
    """
    Verify Gladman (1996) / Peale (1977) prefactor 4*xi/9 and ensure
    sensitivity_grid forwards planet_type and M_planet_Mearth.
    """
    from rotation_analyser import (
        RotationAnalyser, G, M_SUN, M_EARTH, R_EARTH, AU, YEAR_S, OMEGA_EARTH
    )

    ra = RotationAnalyser()
    a_AU, M_star, R_p, M_p = 0.1, 1.0, 11.2, 317.83
    res = ra.sync_timescale(
        a_AU, M_star, R_p, planet_type="gas_giant", M_planet_Mearth=M_p
    )
    expected_s = (
        (4.0 * 0.25 / 9.0)
        * OMEGA_EARTH
        * (M_p * M_EARTH)
        * 1e5
        * (a_AU * AU) ** 6
        / (G * 0.37 * (M_star * M_SUN) ** 2 * (R_p * R_EARTH) ** 3)
    )
    assert math.isclose(res["tau_sync_Gyr"], expected_s / YEAR_S / 1e9, rel_tol=1e-6)

    # Full analysis for a gas giant must pass planet_type & M_planet_Mearth to sensitivity_grid
    full = ra.full_analysis(
        a_AU=a_AU,
        M_star_Msun=M_star,
        R_planet_Rearth=R_p,
        system_age_gyr=5.0,
        planet_type="gas_giant",
        M_planet_Mearth=M_p,
    )
    grid_direct = ra.sensitivity_grid(
        a_AU, M_star, R_p, system_age_gyr=5.0,
        planet_type="gas_giant", M_planet_Mearth=M_p
    )
    assert np.allclose(full["sensitivity"]["age_to_tau_grid"], grid_direct["age_to_tau_grid"])


def test_chen_kipping_mass_radius_continuity_and_bounds():
    """
    Chen & Kipping (2017) broken power-law must be continuous at 2.04 M_E and 131.6 M_E,
    and bounded in the Jovian regime rather than growing linearly with mass.
    """
    from rotation_analyser import RotationAnalyser, M_EARTH

    ra = RotationAnalyser()
    # Forward M -> R (used in batch_processor or helper)
    r_1 = ra.radius_from_mass(1.0)
    assert math.isclose(r_1, 1.008, rel_tol=1e-3)

    # Continuity at 2.04 M_earth
    r_lo = ra.radius_from_mass(2.039)
    r_hi = ra.radius_from_mass(2.041)
    assert math.isclose(r_lo, r_hi, rel_tol=0.01)

    # Massive gas giant (12.6 M_J ~ 4005 M_E) must stay ~ 10-14 R_E, NOT 80 R_E
    r_giant = ra.radius_from_mass(4005.0)
    assert 9.0 < r_giant < 15.0

    # Inverse R -> M must be monotonic and bounded for large radii (>= 14.26 R_E)
    m_1 = ra._mass_from_radius(1.0) / M_EARTH
    m_5 = ra._mass_from_radius(5.0) / M_EARTH
    m_18 = ra._mass_from_radius(18.0) / M_EARTH
    assert 0.8 < m_1 < 1.2
    assert m_5 > m_1
    assert m_18 >= 300.0  # never drops back to < 1 M_E


def test_check_resonances_zero_or_nan_period():
    """check_resonances must safely return [] for zero, negative, or NaN rotation periods."""
    from rotation_analyser import RotationAnalyser

    assert RotationAnalyser.check_resonances(10.0, 0.0) == []
    assert RotationAnalyser.check_resonances(10.0, np.nan) == []
    assert RotationAnalyser.check_resonances(10.0, np.inf) == []


def test_ohta_rm_sign_convention():
    """
    Ohta, Taruya & Suto (2005): For a prograde aligned orbit (lambda = 0),
    blocking the approaching (blueshifted) limb during ingress (t < t0)
    produces a POSITIVE RV anomaly (redshift), and egress (t > t0) produces
    a NEGATIVE RV anomaly (blueshift).
    """
    from rm_solver import RMSolverMCMC

    t_in = np.array([-0.02])   # before mid-transit (ingress side)
    t_eg = np.array([+0.02])   # after mid-transit (egress side)
    rv_in = RMSolverMCMC.ohta_rm_profile(
        t_in, t0=0.0, period=2.0, v_sin_i=5.0, lam=0.0, p_ratio=0.1, a_ratio=10.0, b=0.2
    )
    rv_eg = RMSolverMCMC.ohta_rm_profile(
        t_eg, t0=0.0, period=2.0, v_sin_i=5.0, lam=0.0, p_ratio=0.1, a_ratio=10.0, b=0.2
    )
    assert rv_in[0] > 0.0, f"Expected positive RV anomaly at ingress, got {rv_in[0]}"
    assert rv_eg[0] < 0.0, f"Expected negative RV anomaly at egress, got {rv_eg[0]}"


def test_rm_mcmc_walker_clipping_and_schema_consistency():
    """Walkers near bounds must stay inside priors; extended MCMC dict must include 'samples'."""
    from rm_solver import RMSolverMCMC, RMSolverMCMCExtended

    t = np.linspace(-0.08, 0.08, 40)
    rv_true = RMSolverMCMC.ohta_rm_profile(t, 0.0, 2.0, 3.0, 0.1, 0.1, 10.0, 0.2)
    rng = np.random.default_rng(7)
    rv_err = np.full_like(t, 0.005)
    rv_obs = rv_true + rng.normal(0, rv_err)

    rm = RMSolverMCMC(nwalkers=16, nsteps=120, nburn=40, nthin=5)
    res, flat = rm.run_mcmc(t, rv_obs, rv_err, 0.1, 10.0, 0.2, 0.0, 2.0)
    assert "samples" in res["v_sin_i"]
    assert 0.0 < res["v_sin_i"]["median"] < 200.0

    rm_ext = RMSolverMCMCExtended(nwalkers=16, nsteps=120, nburn=40, nthin=5)
    res_ext, flat_ext = rm_ext.run_mcmc_extended(t, rv_obs, rv_err, 0.1, 10.0, 0.2, 0.0, 2.0)
    assert "samples" in res_ext["v_sin_i"]
    assert 0.0 <= res_ext["b"]["median"] < 0.99


def test_feasibility_planck_photon_budget():
    """
    Planck photon count for a Sun-like star at 10 pc observed for 3 hr with a 6m telescope
    (H-band, R=100,000, throughput=0.12) must be ~2.3e8 photons/res-elem, NOT ~2.4 photons.
    And sigma_v must account for planetary atmospheric transmission depth delta_atm:
    - Hot Jupiter (delta_atm ~ 5e-4): detectable in 1-5 transits
    - Temperate Earth-sized rocky planet (delta_atm ~ 3e-6): impractical (> 100 transits) on 6m HWO
    """
    from feasibility import (
        stellar_flux_photons, atmospheric_transit_depth, sigma_v, transits_needed
    )

    n_ph = stellar_flux_photons(
        Teff_K=5778.0,
        distance_pc=10.0,
        diameter_m=6.0,
        wavelength_um=1.6,
        throughput=0.12,
        transit_duration_hr=3.0,
    )
    assert 1e7 < n_ph < 1e10, f"Unphysical photon count: {n_ph:.3e}"

    # Hot Jupiter (1 M_J, 13.8 R_E, 1400 K around 1 M_sun)
    d_hj = atmospheric_transit_depth(
        R_planet_Rearth=13.8, M_planet_Mearth=317.83, M_star_Msun=1.0, T_eq_K=1400.0
    )
    assert 1e-4 < d_hj < 5e-3
    sv_hj = sigma_v("HWO_6m", n_ph, R_planet_Rearth=13.8, delta_atm=d_hj)
    assert 0.01 < sv_hj < 0.5
    assert transits_needed(1.5, sv_hj) <= 5

    # Temperate Earth-sized planet (1 M_E, 1 R_E, 288 K around 1 M_sun)
    d_earth = atmospheric_transit_depth(
        R_planet_Rearth=1.0, M_planet_Mearth=1.0, M_star_Msun=1.0, T_eq_K=288.0
    )
    assert 1e-7 < d_earth < 2e-5
    sv_earth = sigma_v("HWO_6m", n_ph, R_planet_Rearth=1.0, delta_atm=d_earth)
    assert sv_earth > 5.0
    assert transits_needed(1.0, sv_earth) >= 200


def test_doppler_decomposition_consistency_and_free_rotator_spin():
    """
    dv_total_kms must equal dv_rot_excess_kms + dv_super_kms, and free-rotating
    batch planets must use primordial spin periods (not pseudo-sync ~ P_orb).
    """
    from rotation_analyser import RotationAnalyser
    from batch_processor import BatchTidalProcessor

    ra = RotationAnalyser()
    # Eccentric locked planet: dv_total must equal dv_rot_excess + dv_super
    dc = ra.decompose_doppler_signal(
        a_AU=0.295, M_star_Msun=0.8, R_planet_Rearth=10.0,
        P_rot_days=12.0, P_orb_days=60.0, Teff_K=5221.0, is_locked=True
    )
    assert math.isclose(dc["dv_total_kms"], dc["dv_rot_excess_kms"] + dc["dv_super_kms"], abs_tol=1e-3)

    # Free rotator in batch must be rotation-dominated when at large orbital distance
    bp = BatchTidalProcessor("hwo_targets.xlsx")
    res_free = bp.analyse_one({
        "planet_name": "Test Free Jupiter",
        "M_star_Msun": 1.0,
        "Teff_K": 5778.0,
        "M_planet_Mearth": 317.83,
        "a_AU": 2.0,
        "eccentricity": 0.05,
        "system_age_gyr": 5.0,
        "planet_type": "gas_giant",
    })
    assert res_free["is_locked"] is False
    assert res_free["dv_rot_excess_kms"] > 5.0
    assert res_free["rot_dominates"] is True


def test_lightcurve_print_report_undetermined_no_crash(capsys):
    """print_report must not raise ValueError when P_rot is undetermined."""
    from lightcurve_tidal import LightcurveTidalAnalyser

    lta = LightcurveTidalAnalyser()
    state = lta.assess_locking(np.nan, 5.0)
    lta.print_report(state)
    captured = capsys.readouterr()
    assert "N/A" in captured.out


def test_batch_processor_save_bare_filename(tmp_path, monkeypatch):
    """BatchTidalProcessor.save must handle a bare filename without directory prefix."""
    from batch_processor import BatchTidalProcessor

    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame([{"planet_name": "Test b", "is_locked": True}])
    BatchTidalProcessor.save(df, "bare_results.csv")
    assert (tmp_path / "bare_results.csv").exists()


def test_correlation_latex_table_handles_none_and_underscores(capsys):
    """print_latex_table must not crash on None values and must escape '_' in planet names."""
    from correlation_analysis import CorrelationAnalyser

    df = pd.DataFrame([
        {
            "planet_name": "Test_1 b",
            "planet_type": "rocky",
            "a_AU": 0.05,
            "R_planet_Rearth": 1.2,
            "tau_sync_Gyr": 0.01,
            "age_to_tau": 500.0,
            "is_locked": True,
            "locked_fraction_Qk2": None,
            "predicted_delta_v_kms": 0.0,
        }
    ])
    CorrelationAnalyser.print_latex_table(df, rocky_only=True)
    out = capsys.readouterr().out
    assert r"Test\_1 b" in out


def test_plots_batch_locking_map_does_not_clip_gas_giants(tmp_path):
    """plot_batch_locking_map y-axis upper limit must accommodate gas giants (> 5.5 R_Earth)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import plots

    df = pd.DataFrame([
        {"planet_name": "Rocky b", "planet_type": "rocky", "a_AU": 0.05, "R_planet_Rearth": 1.2, "log10_age_to_tau": 2.0},
        {"planet_name": "Jupiter b", "planet_type": "gas_giant", "a_AU": 1.5, "R_planet_Rearth": 13.5, "log10_age_to_tau": -3.0},
    ])
    fig = plots.plot_batch_locking_map(df, save_path=str(tmp_path / "map.png"))
    ymin, ymax = fig.axes[0].get_ylim()
    plt.close(fig)
    assert ymax >= 14.0, f"Gas giant clipped at ymax={ymax}"


def test_synthetic_unlocked_vs_locked_physical_contrast():
    """
    Compare locked and unlocked synthetic datasets:
    - RM stellar anomaly has positive ingress, negative egress for prograde aligned orbit
    - Atmospheric wind Delta_v is much larger for unlocked than locked
    """
    from synthetic_data import compare_locked_unlocked

    comp = compare_locked_unlocked()
    assert comp["unlocked"]["spec_data"]["delta_v_km_s"] > 2.0
    assert abs(comp["locked"]["spec_data"]["delta_v_km_s"]) < 0.5
    # Locked RM true signal (before small residual wind) should be positive on ingress, negative on egress
    lk_rv = comp["locked"]["rv_data"]
    in_mask = np.array([l == "ingress" for l in lk_rv["labels"]])
    eg_mask = np.array([l == "egress" for l in lk_rv["labels"]])
    assert np.mean(lk_rv["rv_true_km_s"][in_mask]) > 0
    assert np.mean(lk_rv["rv_true_km_s"][eg_mask]) < 0


def test_sensitivity_heatmap_not_clamped_and_has_annotations(tmp_path):
    """
    Heatmap must NOT clip deep-locked grids (+4.6 to +9.6) to a monochrome [-3, 3] block:
    it must use the actual dynamic range when uniformly locked/free, annotate every cell,
    and draw the Age/tau=1 contour when the grid crosses 0.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rotation_analyser import RotationAnalyser
    import plots

    ra = RotationAnalyser()
    # 1. Deeply locked case (GJ-486b)
    s_locked = ra.full_analysis(0.01734, 0.323, 1.305, 0.05, 6.6, "rocky", 1.467)
    fig1 = plots.plot_sensitivity_heatmap(
        s_locked["sensitivity"], save_path=str(tmp_path / "hm_locked.png")
    )
    ax1 = fig1.axes[0]
    im1 = ax1.images[0]
    clim_lo, clim_hi = im1.get_clim()
    # Color limits must reflect the actual ~4.6..9.6 range, not saturated (-3, 3)
    assert clim_hi > 8.0 and clim_lo > 3.0, f"Heatmap still saturated at clim=({clim_lo}, {clim_hi})"
    # Every cell (7x6 = 42) must be annotated with text
    assert len(ax1.texts) >= 42, f"Expected >= 42 cell annotations, got {len(ax1.texts)}"
    plt.close(fig1)

    # 2. Mixed / borderline case (HD 20794 e: crosses Age/tau = 1)
    s_mix = ra.full_analysis(0.509, 0.813, 2.027, 0.29, 7.1, "rocky")
    fig2 = plots.plot_sensitivity_heatmap(
        s_mix["sensitivity"], save_path=str(tmp_path / "hm_mix.png")
    )
    ax2 = fig2.axes[0]
    im2 = ax2.images[0]
    lo2, hi2 = im2.get_clim()
    assert lo2 < 0.0 < hi2
    assert len(ax2.texts) >= 42
    plt.close(fig2)


def test_batch_precision_no_zero_tau_or_floor_bias():
    """
    HD 75732 e and HD 219134 b must NOT have tau_sync_Gyr rounded to 0.0,
    and wide gas giants like HD 95128 d must NOT be floored at log10(age/tau) = -9.0.
    """
    from batch_processor import BatchTidalProcessor

    bp = BatchTidalProcessor("hwo_targets.xlsx")
    r_55cnc = bp.analyse_one({
        "planet_name": "HD 75732 e", "M_star_Msun": 0.905, "Teff_K": 5172,
        "M_planet_Mearth": 7.9775, "a_AU": 0.01544, "eccentricity": 0.05,
        "system_age_gyr": 10.2, "planet_type": "rocky",
    })
    assert r_55cnc["tau_sync_Gyr"] > 0.0

    r_wide = bp.analyse_one({
        "planet_name": "HD 95128 d", "M_star_Msun": 1.06, "Teff_K": 5872,
        "M_planet_Mearth": 521.241, "a_AU": 11.6, "eccentricity": 0.16,
        "system_age_gyr": 6.0, "planet_type": "gas_giant",
    })
    assert r_wide["age_to_tau"] > 0.0
    assert r_wide["log10_age_to_tau"] < -9.5


def test_plot_synthetic_rv_has_axis_labels_and_spectrum_snr(tmp_path):
    """plot_synthetic_rv must restore x/y axis labels, and transmission spectra must resolve the shift."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from synthetic_data import SyntheticTidalDataset
    import plots

    ds = SyntheticTidalDataset()
    rv = ds.generate_rv_timeseries()
    spec = ds.generate_transmission_spectra()

    fig = plots.plot_synthetic_rv(rv, save_path=str(tmp_path / "syn_rv.png"))
    ax = fig.axes[0]
    assert "hours" in ax.get_xlabel().lower()
    assert "velocity" in ax.get_ylabel().lower()
    plt.close(fig)

    # Difference spectrum signal must clearly exceed pixel noise (peak |diff| > 5 * continuum std)
    diff = spec["flux_egress"] - spec["flux_ingress"]
    wl = spec["wavelength_nm"]
    cont = np.abs(wl - spec["line_center_nm"]) > 0.08
    noise_std = float(np.std(diff[cont]))
    assert float(np.max(np.abs(diff))) > 5.0 * noise_std


def test_feasibility_continuous_priority_breaks_ties_and_includes_transit_prob():
    """Two N=1 planets with different SNR must NOT tie at priority_score=1.0."""
    from feasibility import DetectionFeasibilityAnalyser

    df = pd.DataFrame([
        {"planet_name": "Weak N1", "a_AU": 1.0, "P_orb_days": 365.0, "R_planet_Rearth": 13.0,
         "M_planet_Mearth": 300.0, "M_star_Msun": 1.0, "Teff_K": 5778.0, "dv_total_kms": 5.0},
        {"planet_name": "Strong N1", "a_AU": 0.05, "P_orb_days": 4.0, "R_planet_Rearth": 13.0,
         "M_planet_Mearth": 300.0, "M_star_Msun": 1.0, "Teff_K": 5778.0, "dv_total_kms": 5.0},
    ])
    dfa = DetectionFeasibilityAnalyser(df)
    out = dfa.run("HWO_6m")
    assert out["priority_score"].iloc[0] > out["priority_score"].iloc[1]
    assert "transit_prob_pct" in out.columns
    assert "snr_per_transit" in out.columns


def test_pseudo_sync_rejects_unbound_eccentricity():
    """pseudo_sync_rate must raise ValueError for e < 0 or e >= 1."""
    from rotation_analyser import RotationAnalyser

    ra = RotationAnalyser()
    with pytest.raises(ValueError):
        ra.pseudo_sync_rate(1e-5, 1.0)
    with pytest.raises(ValueError):
        ra.pseudo_sync_rate(1e-5, -0.1)


def test_large_plots_reasonable_resolution(tmp_path):
    """sensitivity_dashboard and doppler_decomposition must stay well below 100 MP decoded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.image import imread
    from rotation_analyser import RotationAnalyser
    import plots

    ra = RotationAnalyser()
    s = ra.full_analysis(0.01734, 0.323, 1.305, 0.05, 6.6, "rocky", 1.467)
    a_r = np.logspace(-2, 0, 20)
    sens = {
        "a_range": a_r,
        "tau_by_type": {"rocky": a_r**6, "ice_giant": 10 * a_r**6, "gas_giant": 100 * a_r**6},
        "ecc_range": np.linspace(0, 0.8, 20),
        "ps_ratios": np.linspace(1, 10, 20),
        "R_range": np.linspace(0.5, 4.0, 20),
        "tau_vs_R": np.linspace(1, 0.1, 20),
        "Mstar_range": np.linspace(0.1, 2.0, 20),
        "tau_vs_Mstar": np.linspace(10, 0.1, 20),
        "Q_range": np.logspace(1, 5, 20),
        "tau_vs_Q": {0.1: np.logspace(-4, 0, 20), 0.299: np.logspace(-5, -1, 20), 0.5: np.logspace(-5, -1, 20)},
        "k2_vals_sens": [0.1, 0.299, 0.5],
        "sens_grid": s["sensitivity"],
        "system_age_gyr": 6.6,
        "planet_a_AU": 0.01734,
        "planet_ecc": 0.05,
        "planet_R": 1.305,
        "planet_Mstar": 0.323,
    }
    p = tmp_path / "dash.png"
    fig = plots.plot_sensitivity_dashboard(sens, save_path=str(p))
    plt.close(fig)
    h, w = imread(str(p)).shape[:2]
    assert h * w * 4 < 60_000_000, f"Dashboard PNG decoded size too large: {w}x{h}"
