#!/usr/bin/env python3
"""
make_figures.py
===============
Generate all publication-quality figures and JSON benchmark summaries for
the Hilbert-Polya Lab (`/home/marcelo-group/Desktop/hilbert-polya-lab/results/`).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpmath as mp
import numpy as np

LAB_ROOT = Path(__file__).resolve().parents[2]
for _sub in ("core", "supplement"):
    _p = str(LAB_ROOT / "src" / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from canonical_hamiltonian import (
    berry_keating_asymptotic_xp,
    compute_lagarias_phase_profile,
    compute_prime_orbit_trace_spectrum,
    compute_suzuki_profile_and_potentials,
    evaluate_suzuki_canonical_point,
    integrate_suzuki_canonical_to_unit_boundary,
    lagarias_E_mp,
    reconstruct_riemann_zeros_from_euler_halfplane,
    suzuki_A_B_omega_mp,
    suzuki_h_omega,
)
from dirichlet_gue_operator import (
    chiral_E_mp,
    compute_chiral_weil_trace_spectrum,
    diagnose_omitted_b0_pollution,
    make_chi5_odd,
    make_chi7_even,
    reconstruct_chiral_zeros_from_euler_halfplane,
    verify_functional_equation_and_reality,
)
from omega_zero_limit import (
    build_ibp_hankel_galerkin,
    compute_continuum_m_omega_stieltjes,
    compute_first_order_prime_comb_kernel,
    evaluate_cayley_bridge,
    evaluate_defect_profile,
    extract_parity_schur_lagarias_limit,
    extract_renormalized_lagarias_pair,
    verify_von_mangoldt_scaling_law,
)
from asymptotic_cancellation_explorer import (
    compute_suzuki_l2_energy_profile,
    probe_omega_zero_l2_divergence,
    run_two_scale_sweep,
)
from prime_free_emergence import (
    audit_prime_free_ast,
    build_ring_resolvent_spectrum,
    compute_ring_orbit_trace_pure_integer,
    diagnose_nbb_vs_mobius_and_suzuki_gap,
    extract_ring_critical_zeros_pure_integer,
    verify_conrey_li_obstruction,
)
from unconditional_reverse_positivity import (
    measure_cancellation_ratio_profile,
    run_critical_strip_certificates,
)
from local_origin_and_nogo import (
    audit_phase4_prime_free_ast,
    build_multichannel_seesaw_toy,
    compute_smooth_gaussian_trace_spectrum,
    get_riemann_zeros_oracle,
    reconstruct_wu_sprung_oscillatory_potential_oracle,
    solve_smooth_wu_sprung_schrodinger,
    summarize_minimal_emergence_triad,
    verify_bellissard_diagnostics_suite,
    verify_bellissard_hurwitz_divergence_oracle,
    verify_bohr_sommerfeld_smooth,
)
from multichannel_seesaw_reduction import (
    analyze_coupled_omega_a_trajectory,
    certify_suzuki_contraction_multichannel_seesaw_iv,
    compute_channel_growth_staircase,
    quantify_alpoge_seesaw_multiplicity_barrier,
)
from post_grh_infinite_horizon import (
    summarize_three_regimes_architecture,
    trace_post_grh_infinite_horizon_trajectory,
    verify_post_grh_suzuki_innerness_mp,
    verify_pythagorean_tail_leakage,
)


FIG_DIR = LAB_ROOT / "results" / "figures"
SUMMARY_JSON = LAB_ROOT / "results" / "benchmark_summary.json"
PAPER_MAIN_FIG_DIR = LAB_ROOT / "paper" / "figures" / "main"
PAPER_SUPP_FIG_DIR = LAB_ROOT / "paper" / "figures" / "supplement"


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.6,
    })


def generate_fig1_resolvent_spectrum() -> dict:
    print("[Fig 1] Computing Euler-half-plane Hermite-Biehler map & resolvent spectrum...")
    # 1. Hermite-Biehler positivity heatmap on s = sigma - i E (sigma in [0.54, 2.58], E in [0, 38])
    sigma_grid = np.linspace(0.54, 2.58, 42)
    e_grid = np.linspace(0.0, 38.0, 65)
    hb_log_ratio = np.zeros((len(e_grid), len(sigma_grid)), dtype=float)
    with mp.workdps(25):
        for i_e, ev in enumerate(e_grid):
            for i_s, sig in enumerate(sigma_grid):
                # s = 1/2 - i z = sig - i ev  ==>  z = ev + i*(sig - 0.5)
                z_mp = mp.mpc(float(ev), float(sig - 0.5))
                e_pos, e_sharp = lagarias_E_mp(z_mp)
                hb_log_ratio[i_e, i_s] = float(mp.log(abs(e_pos) / abs(e_sharp)))

    # 2. Resolvent convergence across subspace dimensions 2 * n_pos = 16, 24, 32, 44
    n_pos_list = [8, 12, 16, 22]
    conv_records = {}
    final_res = None
    for n_pos in n_pos_list:
        res = reconstruct_riemann_zeros_from_euler_halfplane(
            u_max=48.0,
            n_positive_grid=n_pos,
            eta_imag=1.0,  # Re(s) = 1.5 > 1 (strictly in prime Euler-product region!)
            dps=105,
            num_zeros_to_compare=10,
        )
        conv_records[str(2 * n_pos)] = {
            "gram_min_eig": res.gram_min_eig,
            "recovered_zeros": res.recovered_positive_zeros,
            "relative_errors": [max(err, 1e-17) for err in res.relative_errors],
        }
        final_res = res

    assert final_res is not None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # Left panel: s-plane Hermite-Biehler positivity + Euler-product sample points
    pcm = ax1.contourf(
        sigma_grid,
        e_grid,
        hb_log_ratio,
        levels=20,
        cmap="YlGnBu",
    )
    cbar = fig.colorbar(pcm, ax=ax1, pad=0.02)
    cbar.set_label(r"Hermite–Biehler margin $\ln|E_{\mathrm{Lag}}(z)/E_{\mathrm{Lag}}^{\#}(z)| > 0$")

    ax1.axvline(0.5, color="#dc2626", linestyle="-", linewidth=2.0, label="Critical line\n" + r"$\mathrm{Re}(s)=1/2$")
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=1.3, label="Euler abscissa\n" + r"$\mathrm{Re}(s)=1$")

    # Plot positive-u sample points s_j = 1.5 - i u_j (so Im(-s_j) = u_j > 0)
    sample_u = [-s.imag for s in final_res.sample_points_s if 0.0 <= -s.imag <= 37.8]
    sample_re = [s.real for s in final_res.sample_points_s if 0.0 <= -s.imag <= 37.8]
    ax1.scatter(
        sample_re,
        sample_u,
        color="#d97706",
        edgecolors="black",
        s=34,
        zorder=5,
        label="Resolvent nodes\n" + r"$s_j = 1.5 - i u_j$",
    )
    # Plot exact Riemann zeros on Re(s) = 0.5
    exact_z = final_res.exact_riemann_zeros[:6]
    ax1.scatter(
        [0.5] * len(exact_z),
        exact_z,
        marker="*",
        color="#ef4444",
        edgecolors="#7f1d1d",
        s=115,
        zorder=6,
        label="Riemann zeros\n" + r"$1/2 + i\gamma_n$" + "\n(unqueried)",
    )
    ax1.set_xlim(0.45, 2.58)
    ax1.set_ylim(0.0, 38.0)
    ax1.set_xlabel(r"$\mathrm{Re}(s) = \frac{1}{2} + \mathrm{Im}(z)$")
    ax1.set_ylabel(r"Spectral height $E = \mathrm{Re}(z)$")
    ax1.set_title("(a) Euler-Product Sampling vs Critical-Line Zeros")
    ax1.legend(loc="upper right", framealpha=0.94, fontsize=7.4)

    # Right panel: Convergence of relative error |1/lambda_n - gamma_n| / gamma_n
    markers = ["o", "s", "^", "D"]
    colors = ["#64748b", "#0284c7", "#7c3aed", "#059669"]
    zero_indices = np.arange(1, 11)
    for (dim_str, rec_dict), mk, col in zip(conv_records.items(), markers, colors):
        errs = rec_dict["relative_errors"]
        ax2.semilogy(
            zero_indices[: len(errs)],
            errs,
            marker=mk,
            color=col,
            linewidth=1.6,
            markersize=5.5,
            label=rf"Subspace dim $N = {dim_str}$ ($\mathrm{{Re}}\,s_j = 1.5$)",
        )
    ax2.axhline(2.2e-16, color="#94a3b8", linestyle=":", linewidth=1.2, label="IEEE-754 float64 epsilon")
    ax2.set_xticks(zero_indices)
    ax2.set_xticklabels([rf"$\gamma_{{{k}}}$" for k in zero_indices])
    ax2.set_ylim(5e-18, 2e5)
    ax2.set_xlabel(r"Riemann zero index $n$ ($\gamma_1 \approx 14.135 \dots \gamma_{10} \approx 49.774$)")
    ax2.set_ylabel(r"Relative eigenvalue error $|\lambda_n^{-1} - \gamma_n| / \gamma_n$")
    ax2.set_title(r"(b) Spectral Recovery of Self-Adjoint $R_0 = M_{\pi/2}^{-1}$ on $\mathcal{B}(E_{\mathrm{Lag}})$")
    ax2.legend(loc="upper left", framealpha=0.94, fontsize=8.3)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_euler_halfplane_resolvent_spectrum.{ext}")
    plt.close(fig)

    return {
        "final_subspace_dim": 2 * n_pos_list[-1],
        "sample_re_s": 1.5,
        "exact_riemann_zeros": final_res.exact_riemann_zeros,
        "recovered_zeros_dim44": final_res.recovered_positive_zeros,
        "relative_errors_dim44": final_res.relative_errors,
        "convergence_by_dim": conv_records,
    }


def generate_fig2_phase_and_berry_keating() -> dict:
    print("[Fig 2] Computing Lagarias-de Branges boundary phase & Berry-Keating xp Weyl curve...")
    E_grid = np.linspace(0.2, 54.0, 550)
    prof = compute_lagarias_phase_profile(E_grid, dps=30)

    with mp.workdps(30):
        gammas = [float(mp.im(mp.zetazero(k))) for k in range(1, 12)]
        # Check quantization phi_Lag(gamma_n) / pi = n - 1/2
        quant_errors = []
        for gm in gammas:
            e_pos, _ = lagarias_E_mp(mp.mpf(gm))
            # E_Lag(gm) = -i B(gm) with sign (-1)^{n-1} (-i), unwrapped phase = (n - 0.5)*pi
            # Direct phase mod 1:
            a_g = float(mp.re(e_pos))
            b_g = float(-mp.im(e_pos))
            raw_mod = (math.atan2(b_g, a_g) / math.pi) % 1.0
            quant_errors.append(abs(raw_mod - 0.5))

    # Build symmetric staircase N_sym(E)
    n_sym = np.zeros_like(E_grid)
    for gm in gammas:
        n_sym += np.where(E_grid > gm, 1.0, np.where(E_grid == gm, 0.5, 0.0))

    # Smooth xp Weyl density (1/2pi) ln(E / 2pi) for E > 2*pi
    e_weyl = E_grid[E_grid > 6.5]
    rho_weyl = np.log(e_weyl / (2.0 * np.pi)) / (2.0 * np.pi)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 7.2), sharex=True)

    ax1.step(E_grid, n_sym, where="post", color="#94a3b8", linewidth=1.3, label=r"Exact zero staircase $N(E)$")
    ax1.plot(
        E_grid,
        prof["phi_over_pi"],
        color="#1d4ed8",
        linewidth=1.9,
        label=r"de Branges phase $\varphi_{\mathrm{Lag}}(E)/\pi$ ($\equiv n - \frac{1}{2}$ at $\gamma_n$)",
    )
    ax1.plot(
        E_grid[E_grid > 6.5],
        berry_keating_asymptotic_xp(E_grid[E_grid > 6.5]),
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=r"Berry–Keating $H=xp$ Weyl term $\frac{E}{2\pi}\ln\frac{E}{2\pi e} + \frac{7}{8}$",
    )
    valid_gammas = [g for g in gammas if g <= 54.0]
    ax1.scatter(
        valid_gammas,
        [k + 0.5 for k in range(len(valid_gammas))],
        color="#059669",
        zorder=5,
        s=32,
        label=r"Exact quantization points $(\gamma_n,\, n - \frac{1}{2})$",
    )
    ax1.set_ylabel("Cumulative state count")
    ax1.set_title("(a) de Branges Boundary Phase Interpolation vs Berry–Keating $xp$ Weyl Counting")
    ax1.legend(loc="upper left", framealpha=0.93)

    ax2.plot(
        E_grid,
        prof["density_over_pi"],
        color="#7c3aed",
        linewidth=1.6,
        label=r"de Branges boundary density $\frac{1}{\pi}\varphi'_{\mathrm{Lag}}(E) > 0$ (Laguerre positivity)",
    )
    ax2.plot(
        e_weyl,
        rho_weyl,
        color="#dc2626",
        linestyle="--",
        linewidth=1.5,
        label=r"Mean semiclassical $xp$ density $\frac{1}{2\pi}\ln\frac{E}{2\pi}$",
    )
    for gm in valid_gammas:
        ax2.axvline(gm, color="#cbd5e1", linestyle=":", linewidth=0.9, zorder=1)
    ax2.set_xlim(0.2, 54.0)
    ax2.set_xlabel(r"Spectral parameter $E = \mathrm{Re}(z)$")
    ax2.set_ylabel(r"Spectral density $dN/dE$")
    ax2.set_title(r"(b) Strict Boundary Positivity $\varphi'_{\mathrm{Lag}}(E) > 0$ & Resonance Peaks at $\gamma_n$")
    ax2.legend(loc="upper left", framealpha=0.93)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_debranges_phase_and_berry_keating.{ext}")
    plt.close(fig)

    return {
        "min_boundary_density": float(np.min(prof["density_over_pi"])),
        "max_quantization_half_integer_error": float(max(quant_errors)),
    }


def generate_fig3_prime_periodic_orbits() -> dict:
    print("[Fig 3] Computing Weil / Gutzwiller prime periodic orbit spectrum...")
    tau_grid = np.linspace(0.35, 3.65, 1600)
    res = compute_prime_orbit_trace_spectrum(
        tau_grid=tau_grid, num_zeros=300, gaussian_sigma_tau=0.032, dps=28
    )

    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.plot(
        tau_grid,
        res["prime_theory"],
        color="#94a3b8",
        linewidth=2.8,
        alpha=0.75,
        label=r"Exact Weil prime-power sum $\sum_{p,m} \frac{\ln p}{p^{m/2}} G_\sigma(\tau - m\ln p)$",
    )
    ax.plot(
        tau_grid,
        res["arithmetic_signal"],
        color="#0f172a",
        linewidth=1.25,
        label=r"Spectral trace transform from first $300$ Riemann zeros $\{\gamma_n\}$",
    )

    # Annotate prominent prime & prime-power periodic orbits
    featured = [
        ("ln 2", math.log(2)),
        ("ln 3", math.log(3)),
        ("2 ln 2", 2 * math.log(2)),
        ("ln 5", math.log(5)),
        ("ln 7", math.log(7)),
        ("3 ln 2", 3 * math.log(2)),
        ("2 ln 3", 2 * math.log(3)),
        ("ln 11", math.log(11)),
        ("ln 13", math.log(13)),
        ("4 ln 2", 4 * math.log(2)),
        ("ln 17", math.log(17)),
        ("ln 19", math.log(19)),
        ("ln 23", math.log(23)),
        ("ln 29", math.log(29)),
        ("ln 31", math.log(31)),
    ]
    stagger_offsets = {
        "4 ln 2": (-0.080, 0.105),
        "ln 29": (-0.075, 0.065),
        "ln 31": (0.060, 0.055),
    }
    for label, pos in featured:
        idx = int(np.argmin(np.abs(tau_grid - pos)))
        y_val = float(res["arithmetic_signal"][idx])
        is_power = not label.startswith("ln")
        col = "#d97706" if is_power else "#dc2626"
        tex_label = "$" + label.replace("ln", r"\ln") + "$"
        ax.axvline(pos, color=col, linestyle=":", linewidth=0.9, alpha=0.65)
        dx, dy = stagger_offsets.get(label, (0.0, 0.045))
        arrow_cfg = (
            dict(arrowstyle="-", color=col, lw=0.75, alpha=0.7)
            if label in stagger_offsets
            else None
        )
        ax.annotate(
            tex_label,
            xy=(pos, y_val),
            xytext=(pos + dx, y_val + dy),
            ha="center",
            va="bottom",
            fontsize=8.2,
            color=col,
            rotation=45,
            arrowprops=arrow_cfg,
        )

    l2_diff = float(np.sqrt(np.mean((res["arithmetic_signal"] - res["prime_theory"]) ** 2)))
    ax.set_xlim(0.35, 3.65)
    ax.set_ylim(-0.05, 1.18)
    ax.set_xlabel(r"Logarithmic periodic-orbit period $\tau$ (prime-power lengths $m \ln p$)")
    ax.set_ylabel(r"Normalized trace amplitude $(\ln p)/p^{m/2}$")
    ax.set_title("Weil / Gutzwiller Prime-Orbit Trace Duality: Spectral Zeros vs Prime Periodic Orbits")
    ax.legend(loc="upper right", framealpha=0.95)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_prime_periodic_orbits_trace.{ext}")
    plt.close(fig)

    return {
        "num_zeros_used": 300,
        "gaussian_sigma_tau": 0.032,
        "rms_trace_agreement_error": l2_diff,
    }


def generate_fig4_suzuki_canonical_system() -> dict:
    print("[Fig 4] Computing Suzuki-Burnol prime-built canonical Hamiltonian, potentials & ODE check...")
    # Panel (a): h_omega(x) on x in [1.001, 5.5]
    x_grid = np.linspace(1.002, 5.5, 900)
    omegas_h = [0.35, 0.75, 1.5, 2.2]
    h_curves = {w: suzuki_h_omega(x_grid, w) for w in omegas_h}

    # Panel (b): ||H_{omega,a}|| and ln m_omega(a) for omega in [0.35, 0.75, 1.5, 2.0] on a in [1.0, 1.82]
    # For omega <= 0.5 (not Hilbert-Schmidt), use zero-cancellation IBP Carleman det_2 m_carl
    a_coarse = np.linspace(1.0, 1.82, 42)
    m_curves = {}
    norm_curves = {}
    for w in [0.35, 0.75, 1.5, 2.0]:
        if w <= 0.5:
            m_vals_w = []
            norm_vals_w = []
            for av in a_coarse:
                if float(av) <= 1.0:
                    m_vals_w.append(1.0)
                    norm_vals_w.append(0.0)
                else:
                    ibp_pt = build_ibp_hankel_galerkin(float(av), w, n_basis=28, dps=36)
                    m_vals_w.append(float(ibp_pt["m_carl"]))
                    norm_vals_w.append(float(ibp_pt["op_norm"]))
            m_curves[w] = np.array([math.log(mv) for mv in m_vals_w])
            norm_curves[w] = np.array(norm_vals_w)
        else:
            pts = [evaluate_suzuki_canonical_point(float(av), w, n_panels=28) for av in a_coarse]
            m_curves[w] = np.array([math.log(p.m_val) for p in pts])
            norm_curves[w] = np.array([p.op_norm for p in pts])

    # Panel (c): Fine grid for mu_omega(a) and V_omega^{+/-}(a) at omega = 2.0 on a in [1.01, 1.85]
    # Note: for omega = 2.0, h_omega(x) ~ (x - n)^1 at integer thresholds x = n, so mu_omega(a) has
    # explicit piecewise-smooth C^0 kinks (step jumps in V^{+-}(a)!) right at prime roots a = sqrt(2), sqrt(3)!
    a_fine = np.linspace(1.01, 1.85, 180)
    prof_w2 = compute_suzuki_profile_and_potentials(a_fine, omega=2.0, n_panels=42)

    # Panel (d): Backward canonical ODE from a = 1.78 (above sqrt(2) and sqrt(3)) down to a = 1.00
    z_ode = np.linspace(0.0, 16.0, 65)
    A_rec, B_rec = integrate_suzuki_canonical_to_unit_boundary(
        a_start=1.78, z_vals=z_ode, omega=2.0, num_steps=84, n_panels=36, quad_order=130
    )
    A_ex = np.zeros_like(z_ode)
    B_ex = np.zeros_like(z_ode)
    for idx, zv in enumerate(z_ode):
        a_c, b_c = suzuki_A_B_omega_mp(float(zv), omega=2.0)
        A_ex[idx] = a_c.real
        B_ex[idx] = b_c.real

    max_err_A = float(np.max(np.abs(A_rec - A_ex)))
    max_err_B = float(np.max(np.abs(B_rec - B_ex)))

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Arithmetic kernel h_omega(x)
    cols_a = ["#dc2626", "#d97706", "#2563eb", "#059669"]
    labels_a = [
        r"$\omega=0.35 < \frac{1}{2}$ (unconditional via RH!)",
        r"$\omega=0.75$ ($L^2$ singular)",
        r"$\omega=1.50$ ($C^{0,1/2}$ cusp)",
        r"$\omega=2.20$ ($C^1$ smooth)",
    ]
    for w, col, lab in zip(omegas_h, cols_a, labels_a):
        ax_a.plot(x_grid, np.clip(h_curves[w], -5.0, 23.0), color=col, label=lab)
    for n_mark in [2, 3, 4, 5]:
        is_p = n_mark in (2, 3, 5)
        ax_a.axvline(n_mark, color="#ef4444" if is_p else "#94a3b8", linestyle=":", linewidth=1.0)
    ax_a.set_ylim(-1.5, 22.8)
    ax_a.set_xlabel(r"Scale $x$ (thresholds at integers $n=1,2,3,4,5\dots$)")
    ax_a.set_ylabel(r"Arithmetic Hankel kernel $h_\omega(x)$")
    ax_a.set_title(r"(a) Prime-Constructed Kernel $h_\omega(x) = \frac{1}{x}\sum_{n\leq x} c_\omega(n)g_\omega(n/x)$")
    ax_a.legend(loc="upper right", fontsize=8.3)

    # (b) Fredholm / Carleman det_2 log-determinant ln m_omega(a)
    for w, col in zip([0.35, 0.75, 1.5, 2.0], cols_a):
        max_n = float(np.max(norm_curves[w]))
        gap = 1.0 - max_n
        if gap >= 1e-5:
            norm_lbl = f"{max_n:.6f}"
        else:
            exp_g = int(math.floor(math.log10(gap)))
            mant_g = gap / (10.0 ** exp_g)
            norm_lbl = rf"1 - {mant_g:.1f}\times 10^{{{exp_g}}}"
        if w <= 0.5:
            lbl_b = rf"$\omega = {w:.2f}$ (Carleman $\det_2$, $\max \|H_{{\omega,a}}\| = {norm_lbl} < 1$)"
        else:
            lbl_b = rf"$\omega = {w:.2f}$ ($\max \|H_{{\omega,a}}\| = {norm_lbl} < 1$)"
        ax_b.plot(
            a_coarse,
            m_curves[w],
            color=col,
            label=lbl_b,
        )
    for sq_val, sq_lab in [(math.sqrt(2), r"$\sqrt{2}$"), (math.sqrt(3), r"$\sqrt{3}$")]:
        ax_b.axvline(sq_val, color="#ef4444", linestyle=":", linewidth=1.1)
        ax_b.text(sq_val + 0.012, 0.6, sq_lab, color="#b91c1c", fontsize=9.0)
    ax_b.set_ylim(-0.4, 14.8)
    ax_b.set_xlabel(r"Canonical coordinate $a$")
    ax_b.set_ylabel(r"$\ln m_\omega(a)$ (Fredholm / Carleman $\det_2$)")
    ax_b.set_title(r"(b) Canonical Hamiltonian Scale $\ln m_\omega(a)$ ($H_\omega = \mathrm{diag}(m^{-2}, m^2)$)")
    ax_b.legend(loc="upper left", fontsize=7.8)

    # (c) Potentials V^{+/-}(a) and mu(a) showing arithmetic singularities at sqrt(n)
    ax_c.plot(
        a_fine,
        prof_w2["V_plus"],
        color="#1d4ed8",
        label=r"Schrödinger potential $V^+_{\omega=2}(a) = \mu^2 - a\mu'$",
    )
    ax_c.plot(
        a_fine,
        prof_w2["V_minus"],
        color="#7c3aed",
        label=r"Partner potential $V^-_{\omega=2}(a) = \mu^2 + a\mu'$",
    )
    ax_c.plot(
        a_fine,
        prof_w2["mu"] * 12.0,
        color="#059669",
        linestyle="--",
        label=r"Scaled Dirac mass $12\,\mu_{\omega=2}(a)$",
    )
    for n_val, lab_s, frac_y in [(2, r"$a=\sqrt{2}$", 0.56), (3, r"$a=\sqrt{3}$", 0.42)]:
        sq = math.sqrt(n_val)
        ax_c.axvline(sq, color="#dc2626", linestyle=":", linewidth=1.3)
        ax_c.text(sq + 0.012, np.max(prof_w2["V_minus"]) * frac_y, lab_s, color="#b91c1c", fontsize=9.2)
    ax_c.set_xlabel(r"Canonical coordinate $a$ (prime thresholds $a = \sqrt{2}, \sqrt{3}$)")
    ax_c.set_ylabel(r"Potential amplitude $V^\pm_\omega(a)$")
    ax_c.set_title(r"(c) Prime Singularities in Canonical Potentials ($\omega = 2.0$)")
    ax_c.legend(loc="upper left", fontsize=8.2)

    # (d) Canonical ODE recovery of (A_omega(z), B_omega(z)) across prime thresholds
    # Rescale by exp((pi/4)*z) so oscillations across z in [0, 16] are visually clear!
    env_scale = np.exp(0.22 * z_ode)
    ax_d.plot(z_ode, A_ex * env_scale, color="#0f172a", linewidth=2.0, label=r"Exact $e^{0.22 z} A_{\omega=2}(z)$")
    ax_d.plot(
        z_ode,
        A_rec * env_scale,
        color="#38bdf8",
        linestyle="--",
        linewidth=1.5,
        label=r"Canonical ODE $e^{0.22 z} X_{a=1}(z)$",
    )
    ax_d.plot(z_ode, B_ex * env_scale, color="#dc2626", linewidth=2.0, label=r"Exact $e^{0.22 z} B_{\omega=2}(z)$")
    ax_d.plot(
        z_ode,
        B_rec * env_scale,
        color="#fbbf24",
        linestyle="--",
        linewidth=1.5,
        label=r"Canonical ODE $e^{0.22 z} Y_{a=1}(z)$",
    )
    ax_d.set_xlabel(r"Spectral parameter $z$")
    ax_d.set_ylabel(r"Envelope-rescaled boundary functions")
    ax_d.set_title(
        rf"(d) Canonical ODE Transport $a=1.78 \to 1$ ($\max|\Delta A|={max_err_A:.1e}$)"
    )
    ax_d.legend(loc="lower left", fontsize=8.1, ncol=2)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_suzuki_canonical_hamiltonian.{ext}")
    plt.close(fig)

    return {
        "backward_ode_a_start": 1.78,
        "backward_ode_omega": 2.0,
        "max_abs_err_A": max_err_A,
        "max_abs_err_B": max_err_B,
        "critical_strip_omega035_max_norm": float(np.max(norm_curves[0.35])),
    }


def generate_fig5_omega_zero_prime_comb() -> dict:
    print("[Fig 5] Computing omega -> 0+ von Mangoldt prime comb, Cayley bridge & parity Schur limit...")
    # Panel (a): c_omega(n)/(2*omega) -> Lambda(n) convergence across prime, prime-power, composite
    omega_sweep = np.geomspace(1e-4, 1.2e-1, 24)
    n_demo = [2, 3, 4, 9, 6, 12, 30]
    vm_data = verify_von_mangoldt_scaling_law(n_demo, omega_sweep)

    # Panel (b): Suzuki Appendix A defect D_omega(x) -> D_0(x) on x in [1.15, 7.4]
    # Sample densely excluding exact integer points so step jumps are sharp and clean
    segs = []
    for k in range(1, 8):
        lo = 1.15 if k == 1 else k + 0.008
        hi = 7.45 if k == 7 else (k + 1) - 0.008
        segs.append(np.linspace(lo, hi, 48))
    x_def = np.concatenate(segs)
    def_omegas = [0.08, 0.02, 0.004]
    def_prof = evaluate_defect_profile(x_def, def_omegas, dps=36)

    # Panel (c): Cayley bridge + parity reflection H_{omega,a} -> R_L + K_1 convergence
    omega_bridge = [0.16, 0.08, 0.04, 0.02, 0.01, 0.004]
    cb_pts = evaluate_cayley_bridge(z=2.0 + 0.35j, omegas=omega_bridge, dps=55)
    raw_errs = [pt.raw_ratio_err for pt in cb_pts]
    cayley_errs = [pt.cayley_ratio_err for pt in cb_pts]

    a_ref = 1.55
    n_b_ref = 12
    k1_res = compute_first_order_prime_comb_kernel(a=a_ref, n_basis=n_b_ref, dps=36)
    h_r_errs = []
    k1_errs = []
    for w in omega_bridge:
        ibp = build_ibp_hankel_galerkin(a=a_ref, omega=w, n_basis=n_b_ref, dps=36)
        diff_hr = np.asarray(ibp["H"]) - np.asarray(ibp["R_L"])
        h_r_errs.append(float(np.max(np.abs(diff_hr))))
        k1_errs.append(float(np.max(np.abs(diff_hr / (2.0 * w) - k1_res["K1"]))))

    # Panel (d): Continuum scaling sqrt(omega)*m_omega(a) via power-coordinate Stieltjes solver
    #            and pure omega -> 0+ parity Schur-complement canonical pair (A_Lag, m^2 B_Lag)
    w_carl_grid = [0.50, 0.35, 0.25, 0.16, 0.10, 0.06, 0.03, 0.015]
    z_prof = np.linspace(0.0, 12.0, 32)
    sqrt_w_m_105 = []
    sqrt_w_m_120 = []
    sqrt_w_m_120_m32 = []
    for w in w_carl_grid:
        m_105 = compute_continuum_m_omega_stieltjes(a=1.05, omega=w, M_eta=90, M_mid=36, dps=40)
        m_120 = compute_continuum_m_omega_stieltjes(a=1.20, omega=w, M_eta=90, M_mid=36, dps=40)
        sqrt_w_m_105.append(math.sqrt(w) * m_105)
        sqrt_w_m_120.append(math.sqrt(w) * m_120)
        if w >= 0.06:
            ibp_120_m32 = build_ibp_hankel_galerkin(a=1.20, omega=w, n_basis=32, dps=36)
            sqrt_w_m_120_m32.append(math.sqrt(w) * float(ibp_120_m32["m_carl"]))

    pair_w050 = extract_renormalized_lagarias_pair(a=1.18, omega=0.50, z_vals=z_prof, n_basis=28, dps=36)
    pair_w012 = extract_renormalized_lagarias_pair(a=1.18, omega=0.12, z_vals=z_prof, n_basis=28, dps=36)
    schur0 = extract_parity_schur_lagarias_limit(a=1.18, z_vals=z_prof, n_basis=28, dps=36)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Arithmetic scaling convergence
    styles_a = {
        2: ("#2563eb", "-", r"$n=2$ (prime, $O(\omega^2)$)"),
        3: ("#1d4ed8", "--", r"$n=3$ (prime, $O(\omega^2)$)"),
        4: ("#059669", "-", r"$n=4=2^2$ (prime power, $O(\omega)$)"),
        9: ("#10b981", "--", r"$n=9=3^2$ (prime power, $O(\omega)$)"),
        6: ("#dc2626", "-", r"$n=6=2\cdot 3$ ($\nu=2 \Rightarrow O(\omega)$)"),
        12: ("#ef4444", "--", r"$n=12=2^2\cdot 3$ ($\nu=2 \Rightarrow O(\omega)$)"),
        30: ("#d97706", "-.", r"$n=30=2\cdot 3\cdot 5$ ($\nu=3 \Rightarrow O(\omega^2)$)"),
    }
    for n in n_demo:
        col, ls, lab = styles_a[n]
        ax_a.loglog(omega_sweep, vm_data[n]["abs_errors"], color=col, linestyle=ls, linewidth=1.7, label=lab)
    ax_a.set_xlabel(r"Deformation parameter $\omega$")
    ax_a.set_ylabel(r"$|c_\omega(n)/(2\omega) - \Lambda(n)|$")
    ax_a.set_title(r"(a) Exact Scaling $\lim_{\omega \to 0^+} \frac{c_\omega(n)}{2\omega} = \Lambda(n)$ ($n \geq 2$)")
    ax_a.legend(loc="lower right", fontsize=8.0, framealpha=0.93)

    # (b) Suzuki Appendix A defect convergence D_omega(x) -> D_0(x)
    cols_b = ["#93c5fd", "#2563eb", "#0f766e"]
    for w, col in zip(def_omegas, cols_b):
        ax_b.plot(
            def_prof["x"],
            def_prof["D_omega"][w],
            color=col,
            linewidth=1.35,
            label=rf"$\mathcal{{D}}_{{\omega={w}}}(x)$",
        )
    ax_b.plot(
        def_prof["x"],
        def_prof["D_0"],
        color="#0f172a",
        linestyle="--",
        linewidth=1.6,
        label=(
            r"Exact limit $\mathcal{D}_0(x) = \mathcal{A}_\infty(x)"
            r" - x^{-1/2}\sum_{2\leq n<x}\frac{\Lambda(n)}{\sqrt{n}}$"
        ),
    )
    for n_jump in [2, 3, 4, 5, 7]:
        ax_b.axvline(n_jump, color="#dc2626", linestyle=":", linewidth=0.95, alpha=0.7)
    ax_b.axvline(6, color="#94a3b8", linestyle="-.", linewidth=1.0, alpha=0.8)
    ax_b.text(6.05, 0.27, r"$n=6$: zero jump!", color="#475569", fontsize=8.2)
    ax_b.set_xlim(1.15, 7.45)
    ax_b.set_ylim(-0.35, 0.36)
    ax_b.set_xlabel(r"Scale $x$ (prime-power jumps $n=2,3,4,5,7$ vs composite $n=6$)")
    ax_b.set_ylabel(r"Renormalized defect $\mathcal{D}_\omega(x)$")
    ax_b.set_title(r"(b) Suzuki Appendix A Kernel $\mathcal{D}_\omega(x) \to \mathcal{D}_0(x)$")
    ax_b.legend(loc="lower left", fontsize=7.9, framealpha=0.93)

    # (c) Cayley bridge & Parity reflection convergence
    ax_c.loglog(
        omega_bridge,
        raw_errs,
        "o-",
        color="#2563eb",
        label=r"Raw $\left|\frac{1-\Theta_\omega(z)}{2\omega} - \frac{\xi'}{\xi}\right| \sim O(\omega)$",
    )
    ax_c.loglog(
        omega_bridge,
        cayley_errs,
        "s-",
        color="#059669",
        label=(
            r"Cayley $\left|\frac{1}{\omega}\frac{1-\Theta_\omega(z)}{1+\Theta_\omega(z)}"
            r" - \frac{\xi'}{\xi}\right| \sim O(\omega^2)$"
        ),
    )
    ax_c.loglog(
        omega_bridge,
        h_r_errs,
        "^--",
        color="#dc2626",
        label=r"$\max|H_{\omega,a} - R_L| \sim O(\omega)$ ($a=1.55$)",
    )
    ax_c.loglog(
        omega_bridge,
        k1_errs,
        "D--",
        color="#7c3aed",
        label=r"$\max\left|\frac{H_{\omega,a}-R_L}{2\omega} - K_1\right| \sim O(\omega)$",
    )
    ax_c.set_xlabel(r"Deformation parameter $\omega$")
    ax_c.set_ylabel("Operator / Cayley discrepancy")
    ax_c.set_title(r"(c) Cayley Bridge to $\mathcal{B}(E_{\mathrm{Lag}})$ & Parity Reflection $H_{\omega,a} \to R_L$")
    ax_c.legend(loc="lower right", fontsize=8.0, framealpha=0.93)

    # (d) Invariant Dirac canonical functions + pure omega=0+ Schur-complement limit + continuum inset
    ax_d.axhline(0.0, color="#cbd5e1", linewidth=0.9, zorder=1)
    ax_d.plot(z_prof, pair_w050["A_norm"], color="#93c5fd", linewidth=2.3, label=r"$A_{\mathrm{norm}}$ ($\omega=0.50$)")
    ax_d.plot(z_prof, pair_w012["A_norm"], color="#1d4ed8", linewidth=1.6, label=r"$A_{\mathrm{norm}}$ ($\omega=0.12$)")
    ax_d.plot(
        z_prof,
        schur0["A_schur0"],
        color="#0f172a",
        linestyle=":",
        linewidth=1.7,
        label=r"$A_{\mathrm{Schur},0}$ ($\omega=0^+$)",
    )
    ax_d.plot(
        z_prof,
        4.0 * pair_w050["m2_B"],
        color="#fca5a5",
        linewidth=2.3,
        label=r"$4m^2 B_{\mathrm{norm}}$ ($\omega=0.50$)",
    )
    ax_d.plot(
        z_prof,
        4.0 * pair_w012["m2_B"],
        color="#dc2626",
        linewidth=1.6,
        label=r"$4m^2 B_{\mathrm{norm}}$ ($\omega=0.12$)",
    )
    ax_d.plot(
        z_prof,
        4.0 * schur0["m2_B_schur0"],
        color="#b45309",
        linestyle="--",
        linewidth=1.6,
        label=r"$4m^2 B_{\mathrm{Schur},0}$ ($\omega=0^+$)",
    )
    ax_d.set_xlim(0.0, 12.0)
    ax_d.set_ylim(-0.22, 0.70)
    ax_d.set_xlabel(r"Spectral parameter $z$")
    ax_d.set_ylabel("Invariant canonical amplitudes")
    ax_d.set_title(r"(d) $\omega \to 0^+$ Parity Schur-Complement Pair & Scale Law ($a=1.18$)")
    ax_d.legend(loc="lower left", fontsize=7.4, ncol=2, framealpha=0.94)

    ax_ins = ax_d.inset_axes([0.55, 0.60, 0.42, 0.32])
    ax_ins.semilogx(
        w_carl_grid,
        sqrt_w_m_105,
        "o-",
        color="#0f766e",
        markersize=3.8,
        linewidth=1.5,
        label=r"$a=1.05$ (Stieltjes)",
    )
    ax_ins.semilogx(
        w_carl_grid,
        sqrt_w_m_120,
        "s-",
        color="#7c3aed",
        markersize=3.8,
        linewidth=1.5,
        label=r"$a=1.20$ (Stieltjes)",
    )
    ax_ins.semilogx(
        w_carl_grid[: len(sqrt_w_m_120_m32)],
        sqrt_w_m_120_m32,
        "^:",
        color="#a78bfa",
        markersize=3.2,
        linewidth=1.1,
        label=r"$a=1.20$ ($M=32$ Carl.)",
    )
    ax_ins.invert_xaxis()
    ax_ins.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.2, 0.06, 0.015]))
    ax_ins.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.5", "0.2", "0.06", "0.015"]))
    ax_ins.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_ins.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    ax_ins.set_ylim(0.5, 9.4)
    ax_ins.set_xlabel(r"$\omega$ (log scale $\to 0^+$)", fontsize=7.5, labelpad=1.5)
    ax_ins.set_ylabel(r"$\sqrt{\omega}\,m_\omega(a)$", fontsize=7.6)
    ax_ins.tick_params(axis="both", which="major", labelsize=7.1, pad=1.5)
    ax_ins.legend(fontsize=6.1, loc="center left", bbox_to_anchor=(0.02, 0.38), framealpha=0.92)
    ax_ins.set_title(r"$m_\omega(a) \sim \tilde{m}_0(a)\omega^{-1/2}$", fontsize=7.8, pad=3.0)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig5_omega_zero_von_mangoldt_emergence.{ext}")
    plt.close(fig)

    return {
        "n6_err_at_1e4": float(vm_data[6]["abs_errors"][0]),
        "n30_err_at_1e4": float(vm_data[30]["abs_errors"][0]),
        "cayley_err_at_0004": float(cayley_errs[-1]),
        "raw_err_at_0004": float(raw_errs[-1]),
        "parity_H_minus_R_at_0004": float(h_r_errs[-1]),
        "K1_pp_max_eig": float(k1_res["K_pp_max_eig"]),
        "K1_mm_min_eig": float(k1_res["K_mm_min_eig"]),
        "schur0_max_diff_A_vs_w012": float(np.max(np.abs(schur0["A_schur0"] - pair_w012["A_norm"]))),
        "schur0_max_diff_m2B_vs_w012": float(np.max(np.abs(schur0["m2_B_schur0"] - pair_w012["m2_B"]))),
        "sqrt_omega_m_stieltjes_a105_w0015": float(sqrt_w_m_105[-1]),
        "sqrt_omega_m_stieltjes_a120_w0015": float(sqrt_w_m_120[-1]),
    }


def generate_fig6_chiral_dirichlet_gue() -> dict:
    print("[Fig 6] Computing chiral complex Dirichlet L(s, chi) GUE resolvent & Aharonov-Bohm traces...")
    chi5 = make_chi5_odd()
    chi7 = make_chi7_even()

    fe5 = verify_functional_equation_and_reality(chi5, dps=55)
    fe7 = verify_functional_equation_and_reality(chi7, dps=55)

    res5 = reconstruct_chiral_zeros_from_euler_halfplane(
        chi5, u_max=26.0, n_positive_grid=18, eta_imag=1.0, dps=100, num_pos_compare=8, num_neg_compare=8
    )
    res7 = reconstruct_chiral_zeros_from_euler_halfplane(
        chi7, u_max=26.0, n_positive_grid=18, eta_imag=1.0, dps=100, num_pos_compare=8, num_neg_compare=8
    )
    poll5 = diagnose_omitted_b0_pollution(chi5, u_max=22.0, n_positive_grid=12, eta_imag=1.0, dps=70)
    poll7 = diagnose_omitted_b0_pollution(chi7, u_max=22.0, n_positive_grid=12, eta_imag=1.0, dps=70)

    # Panel (a): Hermite-Biehler margin ln|E_{chi_5}(z)/E_{chi_5}^#(z)| on Re(s) in [0.54, 2.50], E in [-18.5, 22.5]
    sigma_grid = np.linspace(0.54, 2.50, 40)
    e_grid = np.linspace(-18.5, 22.5, 83)
    hb_margin = np.zeros((len(e_grid), len(sigma_grid)), dtype=float)
    with mp.workdps(25):
        for ie, ev in enumerate(e_grid):
            for isig, sig in enumerate(sigma_grid):
                z_mp = mp.mpc(float(ev), float(sig - 0.5))
                e_p, e_s = chiral_E_mp(z_mp, chi5)
                hb_margin[ie, isig] = float(mp.log(abs(e_p) / abs(e_s)))

    # Panels (c) & (d): Chiral Weil Aharonov-Bohm trace transforms
    tau_grid = np.linspace(0.35, 2.55, 750)
    tr5 = compute_chiral_weil_trace_spectrum(
        chi5, tau_grid=tau_grid, height_bound=170.0, gaussian_sigma_tau=0.032, dps=28
    )
    tr7 = compute_chiral_weil_trace_spectrum(
        chi7, tau_grid=tau_grid, height_bound=170.0, gaussian_sigma_tau=0.032, dps=28
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Chiral Hermite-Biehler positivity & broken +/- symmetry for chi_5
    pcm = ax_a.contourf(sigma_grid, e_grid, hb_margin, levels=20, cmap="PuBuGn")
    cbar = fig.colorbar(pcm, ax=ax_a, pad=0.02)
    cbar.set_label(r"$\ln|E_{\chi_5}(z)/E_{\chi_5}^{\#}(z)| > 0$")
    ax_a.axvline(0.5, color="#dc2626", linewidth=2.0, label="Critical line\n" + r"$\mathrm{Re}(s)=1/2$")
    ax_a.axvline(1.0, color="#475569", linestyle="--", linewidth=1.2, label="Euler abscissa\n" + r"$\mathrm{Re}(s)=1$")

    sample_u = [-s.imag for s in res5.sample_points_s if -18.5 <= -s.imag <= 22.0]
    sample_re = [s.real for s in res5.sample_points_s if -18.5 <= -s.imag <= 22.0]
    ax_a.scatter(
        sample_re,
        sample_u,
        color="#d97706",
        edgecolors="black",
        s=26,
        zorder=5,
        label="Euler nodes\n" + r"$s_j = 1.5 - i u_j$",
    )

    zeros5_all = res5.reference_pos_zeros[:4] + res5.reference_neg_zeros[:4]
    ax_a.scatter(
        [0.5] * len(zeros5_all),
        zeros5_all,
        marker="*",
        color="#ef4444",
        edgecolors="#7f1d1d",
        s=110,
        zorder=6,
        label="Asymmetric zeros\n" + r"$\gamma_n^+ \neq -\gamma_n^-$",
    )
    ax_a.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax_a.set_xlim(0.45, 2.50)
    ax_a.set_ylim(-18.5, 22.5)
    ax_a.set_xlabel(r"$\mathrm{Re}(s) = \frac{1}{2} + \mathrm{Im}(z)$")
    ax_a.set_ylabel(r"Spectral height $E = \mathrm{Re}(z)$ (broken $E \leftrightarrow -E$)")
    ax_a.set_title(r"(a) Chiral $\chi_5\ (\mathrm{mod}\ 5)$ ($T$-Broken Hermite–Biehler Map)")
    ax_a.legend(loc="upper right", fontsize=7.3, framealpha=0.94)

    # (b) Asymmetric spectral recovery error from Re(s) = 1.5 (full mpmath dps=100 errors)
    idx_modes = np.arange(1, 9)
    ax_b.semilogy(
        idx_modes,
        [max(e, 1e-35) for e in res5.rel_errors_pos],
        "o-",
        color="#2563eb",
        label=r"$\chi_5$ (odd): $\gamma_n^+ > 0$",
    )
    ax_b.semilogy(
        idx_modes,
        [max(e, 1e-35) for e in res5.rel_errors_neg],
        "s--",
        color="#60a5fa",
        label=r"$\chi_5$ (odd): $\gamma_n^- < 0$",
    )
    ax_b.semilogy(
        idx_modes,
        [max(e, 1e-35) for e in res7.rel_errors_pos],
        "^-",
        color="#059669",
        label=r"$\chi_7$ (even): $\gamma_n^+ > 0$",
    )
    ax_b.semilogy(
        idx_modes,
        [max(e, 1e-35) for e in res7.rel_errors_neg],
        "D--",
        color="#34d399",
        label=r"$\chi_7$ (even): $\gamma_n^- < 0$",
    )
    ax_b.axhline(2.2e-16, color="#94a3b8", linestyle=":", linewidth=1.3, label="IEEE-754 float64 epsilon")
    ax_b.set_xticks(idx_modes)
    ax_b.set_xticklabels([rf"$n={k}$" for k in idx_modes])
    ax_b.set_ylim(1e-34, 1e-9)
    ax_b.set_xlabel(r"Ordered critical-line zero branch index ($n=1,\dots,8$)")
    ax_b.set_ylabel(r"Relative error $|\lambda_n^{-1} - \gamma_n^\pm|/|\gamma_n^\pm|$")
    ax_b.set_title(r"(b) Chiral Resolvent $R_0(\chi)$ Recovery ($\mathrm{Re}\,s_j = 1.5 > 1$, $B_0 \neq 0$)")
    ax_b.legend(loc="upper left", fontsize=7.9, ncol=2, framealpha=0.93)

    # (c) Chiral Weil trace for chi_5 (odd)
    sig5 = np.asarray(tr5["arithmetic_signal"])
    theo5 = np.asarray(tr5["prime_theory"])
    ax_c.plot(
        tau_grid,
        theo5.real,
        color="#cbd5e1",
        linewidth=2.8,
        label=r"Exact $\mathrm{Re}[\overline{\chi_5(p^m)}]\frac{\ln p}{p^{m/2}}$",
    )
    ax_c.plot(tau_grid, sig5.real, color="#1d4ed8", linewidth=1.25, label=r"Spectral $\mathrm{Re}\,T_{\chi_5}(\tau)$")
    ax_c.plot(
        tau_grid,
        theo5.imag,
        color="#fde68a",
        linewidth=2.8,
        label=r"Exact $\mathrm{Im}[\overline{\chi_5(p^m)}]\frac{\ln p}{p^{m/2}}$",
    )
    ax_c.plot(
        tau_grid,
        sig5.imag,
        color="#dc2626",
        linewidth=1.25,
        label=r"Spectral $\mathrm{Im}\,T_{\chi_5}(\tau)$ ($T$-broken!)",
    )
    for lab, pos, y_t, ha in [
        (r"$\ln 2$", math.log(2), 0.77, "center"),
        (r"$\ln 3$", math.log(3), 0.77, "center"),
        (r"$2\ln 2$", 2 * math.log(2), 0.77, "center"),
        (r"$\ln 5=0$", math.log(5), 0.35, "left"),
        (r"$\ln 11$", math.log(11), 0.77, "right"),
    ]:
        ax_c.axvline(pos, color="#64748b", linestyle=":", linewidth=0.9)
        x_off = -0.02 if ha == "right" else (0.015 if ha == "left" else 0.0)
        ax_c.text(pos + x_off, y_t, lab, fontsize=8.0, color="#334155", ha=ha)
    ax_c.set_xlim(0.35, 2.55)
    ax_c.set_ylim(-1.05, 0.90)
    ax_c.set_xlabel(r"Orbit period $\tau = m\ln p$ (note vanishing conductor peak $p=5$)")
    ax_c.set_ylabel(r"Complex Aharonov–Bohm trace amplitude")
    ax_c.set_title(r"(c) Chiral Weil Trace ($\chi_5\ \mathrm{mod}\ 5$: $\chi_5(2)=i$ Flux)")
    ax_c.legend(loc="lower right", fontsize=7.5, ncol=2, framealpha=0.94)

    # (d) Chiral Weil trace for chi_7 (even)
    sig7 = np.asarray(tr7["arithmetic_signal"])
    theo7 = np.asarray(tr7["prime_theory"])
    ax_d.plot(
        tau_grid,
        theo7.real,
        color="#cbd5e1",
        linewidth=2.8,
        label=r"Exact $\mathrm{Re}[\overline{\chi_7(p^m)}]\frac{\ln p}{p^{m/2}}$",
    )
    ax_d.plot(tau_grid, sig7.real, color="#059669", linewidth=1.25, label=r"Spectral $\mathrm{Re}\,T_{\chi_7}(\tau)$")
    ax_d.plot(
        tau_grid,
        theo7.imag,
        color="#fed7aa",
        linewidth=2.8,
        label=r"Exact $\mathrm{Im}[\overline{\chi_7(p^m)}]\frac{\ln p}{p^{m/2}}$",
    )
    ax_d.plot(
        tau_grid,
        sig7.imag,
        color="#7c3aed",
        linewidth=1.25,
        label=r"Spectral $\mathrm{Im}\,T_{\chi_7}(\tau)$ ($\mathbb{Z}/3\mathbb{Z}$ flux)",
    )
    for lab, pos, y_t, ha in [
        (r"$\ln 2$", math.log(2), 0.77, "center"),
        (r"$\ln 3$", math.log(3), 0.77, "center"),
        (r"$2\ln 2$", 2 * math.log(2), 0.77, "center"),
        (r"$\ln 5$", math.log(5), 0.77, "center"),
        (r"$\ln 7=0$", math.log(7), 0.38, "left"),
        (r"$\ln 11$", math.log(11), 0.77, "right"),
    ]:
        ax_d.axvline(pos, color="#64748b", linestyle=":", linewidth=0.9)
        x_off = -0.02 if ha == "right" else (0.015 if ha == "left" else 0.0)
        ax_d.text(pos + x_off, y_t, lab, fontsize=8.0, color="#334155", ha=ha)
    ax_d.set_xlim(0.35, 2.55)
    ax_d.set_ylim(-1.05, 0.90)
    ax_d.set_xlabel(r"Orbit period $\tau = m\ln p$ (note vanishing conductor peak $p=7$)")
    ax_d.set_ylabel(r"Complex Aharonov–Bohm trace amplitude")
    ax_d.set_title(r"(d) Chiral Weil Trace ($\chi_7\ \mathrm{mod}\ 7$: $\chi_7(3)=e^{2\pi i/3}$ Flux)")
    ax_d.legend(loc="lower right", fontsize=7.5, ncol=2, framealpha=0.94)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig6_chiral_dirichlet_gue_spectrum.{ext}")
    plt.close(fig)

    return {
        "chi5_odd": {
            "A0": fe5["A0"],
            "B0": fe5["B0"],
            "functional_eq_rel_err": fe5["max_functional_eq_rel_err"],
            "gram_min_eig": res5.gram_min_eig,
            "hermiticity_error": res5.hermiticity_error,
            "reference_pos_zeros_top5": res5.reference_pos_zeros[:5],
            "reference_neg_zeros_top5": res5.reference_neg_zeros[:5],
            "rel_errors_pos_top8": res5.rel_errors_pos,
            "rel_errors_neg_top8": res5.rel_errors_neg,
            "max_rel_err_pos_top5": float(max(res5.rel_errors_pos[:5])),
            "max_rel_err_neg_top5": float(max(res5.rel_errors_neg[:5])),
            "max_rel_err_pos_top8": float(max(res5.rel_errors_pos)),
            "max_rel_err_neg_top8": float(max(res5.rel_errors_neg)),
            "omitted_b0_hermiticity_err": poll5["uncorrected_hermiticity_error"],
            "omitted_b0_pollution_max_eig": poll5["uncorrected_max_abs_eig"],
            "trace_rms_complex_err": float(np.sqrt(np.mean(np.abs(sig5 - theo5) ** 2))),
        },
        "chi7_even": {
            "A0": fe7["A0"],
            "B0": fe7["B0"],
            "functional_eq_rel_err": fe7["max_functional_eq_rel_err"],
            "gram_min_eig": res7.gram_min_eig,
            "hermiticity_error": res7.hermiticity_error,
            "reference_pos_zeros_top5": res7.reference_pos_zeros[:5],
            "reference_neg_zeros_top5": res7.reference_neg_zeros[:5],
            "rel_errors_pos_top8": res7.rel_errors_pos,
            "rel_errors_neg_top8": res7.rel_errors_neg,
            "max_rel_err_pos_top5": float(max(res7.rel_errors_pos[:5])),
            "max_rel_err_neg_top5": float(max(res7.rel_errors_neg[:5])),
            "max_rel_err_pos_top8": float(max(res7.rel_errors_pos)),
            "max_rel_err_neg_top8": float(max(res7.rel_errors_neg)),
            "omitted_b0_hermiticity_err": poll7["uncorrected_hermiticity_error"],
            "omitted_b0_pollution_max_eig": poll7["uncorrected_max_abs_eig"],
            "trace_rms_complex_err": float(np.sqrt(np.mean(np.abs(sig7 - theo7) ** 2))),
        },
    }


def _legendre_mobius_ref(n: int) -> int:
    if n == 1:
        return 1
    m, cnt, d = n, 0, 2
    while d * d <= m:
        if m % d == 0:
            m //= d
            if m % d == 0:
                return 0
            cnt += 1
        d += 1
    if m > 1:
        cnt += 1
    return -1 if (cnt % 2) else 1


def generate_fig7_unconditional_reverse_positivity() -> tuple[dict, dict]:
    print("[Fig 7] Running Battle 1 mpmath.iv contraction certificates & Battle 3 open frontier...")
    certs = run_critical_strip_certificates(dps=35)
    canc = measure_cancellation_ratio_profile(
        x_grid=(4.5, 10.5, 25.5, 60.5, 150.5, 400.5, 1000.5, 2400.5),
        omegas=(0.25, 0.35, 0.75, 1.20),
        dps=35,
    )

    l2_profiles = {
        w: compute_suzuki_l2_energy_profile(w, a_checkpoints=(2, 5, 10, 20, 40, 80), dps=24)
        for w in (1.20, 0.75, 0.35, 0.25)
    }
    div_records = probe_omega_zero_l2_divergence(
        omegas=(0.75, 0.35, 0.25, 0.12, 0.06, 0.03), A_ref=40, dps=24
    )
    two_scale_records = run_two_scale_sweep(
        omega=0.35, a_small=1.25, a_large_values=(1.35, 1.50, 1.75, 2.05, 2.30), n_basis=32
    )

    all_certs = list(certs["certified"]) + list(certs["frontier"])
    p4_certs = list(certs.get("phase4_a135_certified", []))

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Unconditional mp.iv 3-term split upper bound vs Block-Schur CAP vs empirical ||H_{w,a}||_2
    ax_a.axvspan(1.02, 1.25, color="#dcfce7", alpha=0.45, zorder=0, label=r"Uniform 3-term CAP ($\mathrm{UB}_{iv} < 1$, zero RH)")
    if p4_certs:
        ax_a.axvspan(
            1.25,
            1.35,
            facecolor="#bbf7d0",
            alpha=0.42,
            hatch="//",
            edgecolor="#16a34a",
            linewidth=0.4,
            zorder=0,
            label=r"Block-Schur + Row-Sum CAP ($a=1.35 < 1$)",
        )
    ax_a.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.6, label=r"Contraction boundary $\|H_{\omega,a}\|=1$")
    ax_a.axvline(math.sqrt(2.0), color="#64748b", linestyle=":", linewidth=1.3, label=r"$a=\sqrt{2}$ ($n=2$ cusp entry)")

    palette_w = {0.35: "#2563eb", 0.25: "#059669"}
    for w_val, col in palette_w.items():
        recs = sorted([c for c in all_certs if abs(c.omega - w_val) < 1e-9], key=lambda c: c.a)
        a_arr = [c.a for c in recs]
        ub_arr = [c.op_norm_upper_iv for c in recs]
        emp_arr = [c.empirical_galerkin_norm for c in recs]
        ax_a.plot(
            a_arr,
            ub_arr,
            "o-",
            color=col,
            linewidth=2.0,
            markersize=6.0,
            label=rf"$\omega={w_val:.2f}$: $mp.\mathrm{{iv}}$ 3-term UB",
        )
        ax_a.plot(
            a_arr,
            emp_arr,
            "s--",
            color=col,
            alpha=0.75,
            linewidth=1.4,
            markersize=5.0,
            markerfacecolor="white",
            label=rf"$\omega={w_val:.2f}$: empirical $\|Q_M H Q_M\|_2$",
        )
        p4_match = [c for c in p4_certs if abs(c.omega - w_val) < 1e-9]
        if p4_match:
            ax_a.plot(
                [c.a for c in p4_match],
                [c.op_norm_upper_iv for c in p4_match],
                "*",
                color=col,
                markersize=12.5,
                markeredgecolor="#111827",
                markeredgewidth=0.8,
                zorder=7,
                label=rf"$\omega={w_val:.2f}$ Block-Schur CAP ({p4_match[0].op_norm_upper_iv:.6f})",
            )

    annot_txt = (
        r"Uniform $a \leq 1.25$ and Block-Schur $a = 1.35$"
        + "\n"
        + r"certified ($\|H\|_2 \leq \mathrm{UB}_{iv} < 1$)"
    )
    ax_a.annotate(
        annot_txt,
        xy=(1.35, 0.999),
        xytext=(1.04, 1.24),
        arrowprops={"arrowstyle": "->", "color": "#1e3a8a", "lw": 1.1},
        fontsize=8.2,
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
    )
    ax_a.set_xlim(1.02, 1.58)
    ax_a.set_ylim(0.58, 1.46)
    ax_a.set_xlabel(r"Interval endpoint $a$ ($s_{\max} = 2\ln a$)")
    ax_a.set_ylabel(r"Operator norm / rigorous $mp.\mathrm{iv}$ bound")
    ax_a.set_title(r"(a) Battle 1: Unconditional $mp.\mathrm{iv}$ Contraction Bounds (Zero RH)")
    ax_a.legend(loc="lower right", fontsize=6.9, ncol=1, framealpha=0.94)

    # (b) Positive-head vs negative-tail cancellation ratio C_omega^{<1>}(x)
    x_c = np.asarray(canc["x"], dtype=float)
    w_colors = {"0.25": "#059669", "0.35": "#2563eb", "0.75": "#d97706", "1.2": "#7c3aed"}
    w_markers = {"0.25": "o", "0.35": "s", "0.75": "^", "1.2": "D"}
    for w_key, w_label in [("0.25", "0.25"), ("0.35", "0.35"), ("0.75", "0.75"), ("1.2", "1.20")]:
        d = canc["by_omega"][w_key]
        c_sm = np.asarray(d["C_smoothed"], dtype=float)
        sl_emp = d["empirical_slope_C_smoothed"]
        sl_th = d["theoretical_slope_C_smoothed"]
        ax_b.loglog(
            x_c,
            c_sm,
            marker=w_markers[w_key],
            linestyle="-",
            color=w_colors[w_key],
            markersize=5.0,
            label=rf"$\omega={w_label}$ (fit {sl_emp:.2f}, theory {sl_th:.2f})",
        )
    # Reference slope lines for omega=0.25 (slope -0.75) and omega=1.20 (slope -1.70)
    x_ref = np.array([25.5, 2400.5])
    c_sm_025 = canc["by_omega"]["0.25"]["C_smoothed"]
    c_sm_120 = canc["by_omega"]["1.2"]["C_smoothed"]
    ax_b.loglog(
        x_ref,
        c_sm_025[2] * (x_ref / x_c[2]) ** (-0.75),
        ":",
        color="#059669",
        alpha=0.65,
        linewidth=1.2,
    )
    ax_b.loglog(
        x_ref,
        c_sm_120[2] * (x_ref / x_c[2]) ** (-1.70),
        ":",
        color="#7c3aed",
        alpha=0.65,
        linewidth=1.2,
    )
    ax_b.set_xlabel(r"Scale $x$ (log scale)")
    ax_b.set_ylabel(r"Cancellation ratio $\mathcal{C}_\omega^{\langle 1\rangle}(x) = |h_\omega^{\langle 1\rangle}| / h_\omega^{\langle 1\rangle,\mathrm{abs}}$")
    ax_b.set_title(r"(b) Arithmetic Cancellation Law $\mathcal{C}_\omega^{\langle 1\rangle}(x) \sim x^{-(\omega+1/2)}$")
    ax_b.legend(loc="lower left", fontsize=7.8, framealpha=0.94)

    # (c) Battle 3: Suzuki Thm A.1(2) L^2(1,A) energy I_omega(A) vs Plancherel limit + omega->0+ divergence inset
    pl_cols = {1.20: "#7c3aed", 0.75: "#d97706", 0.35: "#2563eb", 0.25: "#059669"}
    for w_val in (1.20, 0.75, 0.35, 0.25):
        prof = l2_profiles[w_val]
        a_pts = prof["A_values"]
        i_pts = prof["I_omega_A"]
        pl_lim = prof["plancherel_total_est"]
        col = pl_cols[w_val]
        ax_c.semilogx(
            a_pts,
            i_pts,
            "o-",
            color=col,
            markersize=5.0,
            label=rf"$\omega={w_val:.2f}$ ($I_\omega(\infty) \approx {pl_lim:.4f}$)",
        )
        ax_c.axhline(pl_lim, color=col, linestyle="--", alpha=0.55, linewidth=1.1)

    ax_c.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 40, 80]))
    ax_c.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["2", "5", "10", "20", "40", "80"]))
    ax_c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_c.set_ylim(-0.005, 0.255)
    ax_c.set_xlabel(r"Cutoff $A$ in $I_\omega(A) = \int_1^A |x^{-1/2} - h_\omega^{\langle 1\rangle}(x)|^2\,dx$")
    ax_c.set_ylabel(r"Cumulative $L^2(1, A)$ defect energy $I_\omega(A)$")
    ax_c.set_title(r"(c) Battle 3: $L^2(1, A)$ Convergence to Plancherel Thm A.1(2)")
    ax_c.legend(loc="upper left", fontsize=7.4, framealpha=0.94)

    ax_ins = ax_c.inset_axes([0.50, 0.56, 0.48, 0.39])
    w_div = [r["omega"] for r in div_records]
    renorm_pl = [r["renorm_plancherel"] for r in div_records]
    renorm_a40 = [r["renorm_Aref"] for r in div_records]
    ax_ins.loglog(w_div, renorm_pl, "o-", color="#dc2626", markersize=4.0, label=r"$I_\omega(\infty)/(4\omega^2)$")
    ax_ins.loglog(w_div, renorm_a40, "s--", color="#2563eb", markersize=3.8, label=r"$I_\omega(40)/(4\omega^2)$")
    ax_ins.invert_xaxis()
    ax_ins.set_xlim(1.05, 0.022)
    ax_ins.set_ylim(0.022, 1.05)
    ax_ins.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.75, 0.35, 0.12, 0.03]))
    ax_ins.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.75", "0.35", "0.12", "0.03"]))
    ax_ins.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_ins.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    ax_ins.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.03, 0.1, 0.3, 0.7]))
    ax_ins.yaxis.set_major_formatter(
        matplotlib.ticker.FixedFormatter([r"$3\times 10^{-2}$", r"$10^{-1}$", r"$3\times 10^{-1}$", r"$7\times 10^{-1}$"])
    )
    ax_ins.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_ins.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_ins.tick_params(axis="y", which="minor", left=False, labelleft=False)
    ax_ins.set_xlabel(r"$\omega \to 0^+$", fontsize=7.3, labelpad=2.0)
    ax_ins.set_ylabel(r"$I_\omega / (4\omega^2)$", fontsize=7.3, labelpad=1.5)
    ax_ins.tick_params(axis="both", labelsize=6.8, pad=1.5)
    ax_ins.set_title(r"Renormalized $L^2$ Blowup ($\xi'/\xi$)", fontsize=7.5, pad=2.5)
    ax_ins.legend(loc="upper left", fontsize=6.2, framealpha=0.92)

    # (d) Battle 3: Two-scale rescaled Hankel difference operator ||Delta H||_2 / ||H||_2
    a_l_arr = [r.a_large for r in two_scale_records]
    r_resc = [r.suppression_ratio_resc for r in two_scale_records]
    r_restr = [r.suppression_ratio_restr for r in two_scale_records]
    ax_d.plot(
        a_l_arr,
        r_resc,
        "o-",
        color="#2563eb",
        linewidth=1.9,
        markersize=6.0,
        label=r"Unitary dilation $H_{\omega,a} - \alpha^* U_\lambda H_{\omega,a_1} U_\lambda^*$",
    )
    ax_d.plot(
        a_l_arr,
        r_restr,
        "s--",
        color="#d97706",
        linewidth=1.8,
        markersize=5.5,
        label=r"Support restriction $H_{\omega,a} - \alpha^* P_{a_1} H_{\omega,a_1} P_{a_1}$",
    )
    cusp_y_pos = {2: 0.36, 3: 0.47, 4: 0.60, 5: 0.60}
    for n_cusp in (2, 3, 4, 5):
        xc = math.sqrt(float(n_cusp))
        ax_d.axvline(xc, color="#64748b", linestyle=":", linewidth=1.1)
        ax_d.text(
            xc + 0.012,
            cusp_y_pos[n_cusp],
            rf"$n={n_cusp}$ ($\sqrt{{{n_cusp}}}$)",
            fontsize=7.6,
            color="#334155",
            rotation=90,
            va="bottom",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
    ax_d.set_xlim(1.30, 2.38)
    ax_d.set_ylim(0.0, 1.24)
    ax_d.set_xlabel(r"Large scale $a$ ($a_1 = 1.25$, $\omega = 0.35$)")
    ax_d.set_ylabel(r"Residual norm ratio $\|\Delta H_{\omega;a,a_1}\|_2 / \|H_{\omega,a}\|_2$")
    ax_d.set_title(r"(d) Battle 3: Two-Scale $\Delta H_{\omega;a,a_1}$ Across Integer Thresholds")
    ax_d.legend(loc="upper left", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig7_unconditional_reverse_positivity.{ext}")
    plt.close(fig)

    battle1_summary = {
        "certified": [
            {
                "omega": c.omega,
                "a": c.a,
                "eps": c.eps,
                "matrix_dim": c.matrix_dim,
                "schur_cusp_upper": c.schur_cusp_iv[1],
                "galerkin_op_norm_upper": c.galerkin_op_norm_iv[1],
                "hs_tail_upper": c.hs_tail_iv[1],
                "op_norm_upper_iv": c.op_norm_upper_iv,
                "margin_below_one_iv": c.margin_below_one_iv,
                "is_certified_lt_one": c.is_certified_lt_one,
                "empirical_galerkin_norm": c.empirical_galerkin_norm,
                "empirical_consistent": c.empirical_consistent,
            }
            for c in certs["certified"]
        ],
        "frontier": [
            {
                "omega": c.omega,
                "a": c.a,
                "eps": c.eps,
                "matrix_dim": c.matrix_dim,
                "op_norm_upper_iv": c.op_norm_upper_iv,
                "is_certified_lt_one": c.is_certified_lt_one,
                "empirical_galerkin_norm": c.empirical_galerkin_norm,
                "empirical_consistent": c.empirical_consistent,
            }
            for c in certs["frontier"]
        ],
        "cancellation_ratio": {
            w_k: {
                "empirical_slope_C_smoothed": float(v["empirical_slope_C_smoothed"]),
                "theoretical_slope_C_smoothed": float(v["theoretical_slope_C_smoothed"]),
                "C_smoothed_at_max_x": float(v["C_smoothed"][-1]),
                "C_pointwise_at_max_x": float(v["C_pointwise"][-1]),
            }
            for w_k, v in canc["by_omega"].items()
        },
        "phase4_a135_certified": [
            {
                "omega": c.omega,
                "a": c.a,
                "eps": c.eps,
                "n_cells": c.n_cells,
                "poly_deg": c.poly_deg,
                "matrix_dim": c.matrix_dim,
                "schur_cusp_upper": c.schur_cusp_iv[1],
                "galerkin_op_norm_upper": c.galerkin_op_norm_iv[1],
                "b_row_upper": c.b_row_upper_iv,
                "d_row_upper": c.d_row_upper_iv,
                "smooth_2x2_op_norm_upper": c.smooth_2x2_op_norm_upper_iv,
                "discretization_overhead": c.discretization_overhead_iv,
                "op_norm_upper_iv": c.op_norm_upper_iv,
                "margin_below_one_iv": c.margin_below_one_iv,
                "is_certified_lt_one": c.is_certified_lt_one,
                "empirical_galerkin_norm": c.empirical_galerkin_norm,
                "empirical_consistent": c.empirical_consistent,
            }
            for c in certs.get("phase4_a135_certified", [])
        ],
    }
    battle3_summary = {
        "l2_energy_profiles": {
            f"w_{w:.2f}": {
                "I_omega_at_80": float(p["I_omega_A"][-1]),
                "plancherel_total_est": float(p["plancherel_total_est"]),
                "rel_gap_at_80": float(p["rel_gaps_to_plancherel"][-1]),
            }
            for w, p in l2_profiles.items()
        },
        "omega_zero_renormalized_divergence": div_records,
        "two_scale_difference_w035_a1_125": [
            {
                "a_large": r.a_large,
                "norm_H_large": r.norm_H_large,
                "norm_diff_resc": r.norm_diff_resc,
                "suppression_ratio_resc": r.suppression_ratio_resc,
                "norm_diff_restr": r.norm_diff_restr,
                "suppression_ratio_restr": r.suppression_ratio_restr,
                "new_integers_activated": r.new_integers_activated,
            }
            for r in two_scale_records
        ],
    }
    return battle1_summary, battle3_summary


def generate_fig8_prime_free_emergence_and_conrey_li() -> dict:
    print("[Fig 8] Running Battle 2 AST-audited prime-free emergence & Conrey-Li counterexamples...")
    ast_audit = audit_prime_free_ast()
    ring_spec = build_ring_resolvent_spectrum(u_max=36.0, n_positive_grid=20, eta_imag=1.0, dps=85, num_zeros=10)
    ring_zeros = extract_ring_critical_zeros_pure_integer(e_max=160.0, dps=95)
    tau_grid = np.linspace(0.45, 2.55, 650)
    ring_tr = compute_ring_orbit_trace_pure_integer(tau_grid, ring_zeros, gaussian_sigma_tau=0.048)

    # External prime-power comparison envelope ONLY for plot dashed guide
    prime_powers = [
        (2, 1, 2), (3, 1, 3), (2, 2, 4), (5, 1, 5), (7, 1, 7), (2, 3, 8), (3, 2, 9), (11, 1, 11), (13, 1, 13)
    ]
    prime_guide = np.zeros_like(tau_grid)
    sigma_t = 0.048
    for p, m, pm in prime_powers:
        amp = math.log(p) / math.sqrt(float(pm))
        prime_guide += amp * np.exp(-0.5 * ((tau_grid - m * math.log(p)) / sigma_t) ** 2)

    nbb = diagnose_nbb_vs_mobius_and_suzuki_gap(n_values=(10, 20, 40, 60, 80, 100), dps=65)
    cl = verify_conrey_li_obstruction(dps=115)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) System I: S^1 ring prime-free periodic-orbit emergence
    sig_ring = np.asarray(ring_tr["orbit_signal"], dtype=float)
    ax_a.plot(tau_grid, prime_guide, color="#cbd5e1", linewidth=2.8, label=r"External guide $\sum \frac{\ln p}{p^{m/2}} e^{-\Delta\tau^2/(2\sigma^2)}$")
    ax_a.plot(tau_grid, sig_ring, color="#2563eb", linewidth=1.55, label=rf"Pure $S^1$ ring trace ($E_n=\pi n^2$, {len(ring_zeros)} zeros)")

    markers_a = [
        (r"$\ln 2$", math.log(2), 0.56, "center"),
        (r"$\ln 3$", math.log(3), 0.70, "center"),
        (r"$2\ln 2$", 2 * math.log(2), 0.44, "center"),
        (r"$\ln 5$", math.log(5), 0.84, "center"),
        (r"$\ln 6 \approx 0$", math.log(6), 0.14, "center"),
        (r"$\ln 7$", math.log(7), 0.86, "center"),
        (r"$2\ln 3$", 2 * math.log(3), 0.51, "center"),
        (r"$\ln 11$", math.log(11), 0.82, "center"),
    ]
    for lab, pos, y_t, ha in markers_a:
        ax_a.axvline(pos, color="#64748b", linestyle=":", linewidth=0.9)
        ax_a.text(pos, y_t, lab, fontsize=7.8, color="#1e293b", ha=ha)

    ax_a.set_xlim(0.45, 2.55)
    ax_a.set_ylim(-0.08, 0.98)
    ax_a.set_xlabel(r"Conjugate orbit period $\tau = m\ln p$ (AST prime-free builder)")
    ax_a.set_ylabel(r"Emergent periodic-orbit trace $T_{\mathrm{ring}}(\tau)$")
    ax_a.set_title(r"(a) System I: $S^1$ Ring ($E_n = \pi n^2$) Spontaneously Resolves Primes")
    ax_a.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    # (b) System II: NBB Vasyunin gcd-cotangent projection weights vs external mu(k)
    k_show = 28
    ks = np.arange(1, k_show + 1)
    # weights_neg1 already approximates +mu(k) directly (since b = -1 projection yields +mu(k))
    w_neg1 = np.asarray(nbb["final_weights_neg1"][:k_show], dtype=float)
    mu_ref = [_legendre_mobius_ref(int(k)) for k in ks]
    bar_colors = ["#2563eb" if m == 1 else ("#dc2626" if m == -1 else "#94a3b8") for m in mu_ref]
    ax_b.axhline(1.0, color="#2563eb", linestyle=":", linewidth=0.9, alpha=0.6)
    ax_b.axhline(-1.0, color="#dc2626", linestyle=":", linewidth=0.9, alpha=0.6)
    ax_b.axhline(0.0, color="#334155", linewidth=0.8)
    ax_b.bar(ks, w_neg1, color=bar_colors, edgecolor="#0f172a", linewidth=0.45, alpha=0.88)
    ax_b.set_xlim(0.2, k_show + 0.8)
    ax_b.set_ylim(-1.18, 2.85)
    ax_b.set_xlabel(rf"Sawtooth harmonic $k$ ($N={nbb['final_N']}$; blue $\mu=+1$, red $\mu=-1$, gray $\mu=0$)")
    ax_b.set_ylabel(r"Optimal Vasyunin weight $c_k^{(N)} \approx \mu(k)$")
    ax_b.set_title(r"(b) System II: Pure-$\gcd$ NBB Projection Emerges $\mu(k)$ Weights")

    ax_b_ins = ax_b.inset_axes([0.45, 0.625, 0.52, 0.305])
    n_pts = [r["N"] for r in nbb["nbb_records"]]
    d2_log = [r["d_sq_log_N"] for r in nbb["nbb_records"]]
    ax_b_ins.plot(n_pts, d2_log, "o-", color="#0f766e", markersize=3.8, label=r"$d_N^2 \ln N$")
    ax_b_ins.axhline(nbb["baez_duarte_const"], color="#2563eb", linestyle="--", linewidth=1.1, label=r"BD $2+\gamma-\ln 4\pi$")
    ax_b_ins.axhline(nbb["suzuki_sum_rule"], color="#dc2626", linestyle=":", linewidth=1.1, label=r"$\xi''(1/2)/\xi(1/2)$")
    ax_b_ins.set_ylim(0.045, 0.056)
    ax_b_ins.set_xlabel(r"$N$", fontsize=7.2, labelpad=1.0)
    ax_b_ins.set_ylabel(r"$d_N^2 \ln N$", fontsize=7.2)
    ax_b_ins.tick_params(axis="both", labelsize=6.8, pad=1.0)
    ax_b_ins.set_title(r"Shift gap $\approx 1.857\times 10^{-5}$", fontsize=7.3, pad=2.0)
    ax_b_ins.legend(loc="upper right", fontsize=5.8, framealpha=0.92)

    # (c) System IIIa: Conrey-Li Eq. (3.2) sign flip at 34th zeta zero
    prof32 = cl["eq32_zero_profile"]
    ns_32 = [r["n"] for r in prof32]
    vals_32 = [r["eq32_exp_rescaled"] for r in prof32]
    ax_c.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1)
    pos_mask = [i for i, r in enumerate(prof32) if not r["is_negative"]]
    neg_mask = [i for i, r in enumerate(prof32) if r["is_negative"]]
    ax_c.plot(ns_32, vals_32, color="#64748b", linewidth=1.0, alpha=0.65, zorder=2)
    ax_c.scatter([ns_32[i] for i in pos_mask], [vals_32[i] for i in pos_mask], color="#2563eb", s=34, zorder=4, label=r"Zeros $n \neq 34$ ($> 0$ for $n \leq 36$)")
    ax_c.scatter([ns_32[i] for i in neg_mask], [vals_32[i] for i in neg_mask], color="#dc2626", marker="X", s=65, zorder=5, label=r"34th zero counterexample ($< 0$)")
    n34_idx = 33
    ax_c.scatter([34], [vals_32[n34_idx]], color="#dc2626", marker="*", s=160, edgecolors="black", zorder=6)
    ax_c.annotate(
        rf"34th zero ($\gamma_{{34}}\approx 111.03$)" + "\n" + rf"Eq.(3.2)$={cl['eq32_at_34th_zero']:.3e} < 0$",
        xy=(34, vals_32[n34_idx]),
        xytext=(5.5, 3.6e8),
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.2},
        fontsize=8.0,
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
    )
    ax_c.set_xlim(0, 37)
    ax_c.set_xlabel(r"Upper-half-plane zeta zero index $n$")
    ax_c.set_ylabel(r"$-e^{\pi\gamma_n/2}\,\mathrm{Re}\{\xi'_{\mathrm{CL}}(\rho_n)\xi_{\mathrm{CL}}(1+\rho_n)\}$")
    ax_c.set_title(r"(c) System IIIa: Conrey–Li (1998) Eq. (3.2) Breaks at $n=34$")
    ax_c.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

    # (d) System IIIb: Conrey-Li Eq. (3.4) vs Alpoge multi-channel seesaw
    prof34 = cl["eq34_scan_profile"]
    t_vals = [r["t"] for r in prof34]
    r_vals = [r["re_ratio"] for r in prof34]
    ax_d.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.2)
    ax_d.plot(t_vals, r_vals, color="#0f766e", linewidth=1.9, label=r"$\mathrm{Re}\{\xi_{\mathrm{CL}}(1+it)/\xi_{\mathrm{CL}}(2+it)\}$")
    ax_d.scatter([282], [cl["eq34_at_w_minus_282"]], color="#dc2626", marker="*", s=160, edgecolors="black", zorder=6, label=rf"$w=-282$ ($t=282$): ${cl['eq34_at_w_minus_282']:.6f} < 0$")
    ax_d.annotate(
        "Rank-1 single-cavity $H(E)$ fails,\n"
        "whereas Alpöge (grh-compact Ed. 34)\n"
        r"uses $m\asymp\sqrt{x},\,r\asymp x^5$ seesaw:" + "\n"
        r"794 modules, sorry=0, Branges=0",
        xy=(282, cl["eq34_at_w_minus_282"]),
        xytext=(100, 0.34),
        arrowprops={"arrowstyle": "->", "color": "#1e293b", "lw": 1.1},
        fontsize=8.0,
        color="#0f172a",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#94a3b8"},
    )
    ax_d.set_xlim(15, 308)
    ax_d.set_ylim(-0.04, 0.58)
    ax_d.set_xlabel(r"Horizontal frequency $t = -w$ ($\mathrm{Im}(w)=0$)")
    ax_d.set_ylabel(r"Conrey–Li Eq. (3.4) $\mathrm{Re}\{W(w)/W(w+i)\}$")
    ax_d.set_title(r"(d) System IIIb: Conrey–Li Eq. (3.4) vs Alpöge Multi-Channel Seesaw")
    ax_d.legend(loc="upper right", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig8_prime_free_emergence_and_conrey_li.{ext}")
    plt.close(fig)

    with mp.workdps(30):
        ex10 = [float(mp.im(mp.zetazero(k))) for k in range(1, 11)]
    rel_err10 = [abs(r - e) / e for r, e in zip(ring_spec.recovered_zeros, ex10)]

    return {
        "ast_prime_free_audit": {
            "passed": bool(ast_audit["passed"]),
            "num_audited_functions": len(ast_audit["audited_functions"]),
            "violations": ast_audit["violations"],
        },
        "system_i_quantum_ring": {
            "xi_half": ring_spec.xi_half,
            "gram_min_eig": ring_spec.gram_min_eig,
            "hermiticity_error": ring_spec.hermiticity_error,
            "max_rel_err_top10_zeros": float(max(rel_err10)),
            "critical_zeros_extracted": len(ring_zeros),
        },
        "system_ii_nbb_vasyunin": {
            "final_N": nbb["final_N"],
            "d_sq_at_final_N": nbb["nbb_records"][-1]["d_sq"],
            "d_sq_log_N_at_final_N": nbb["nbb_records"][-1]["d_sq_log_N"],
            "low_sqfree_sign_matches": nbb["nbb_records"][-1]["low_sqfree_sign_matches"],
            "low_sqfree_total": nbb["nbb_records"][-1]["low_sqfree_total"],
            "low_nonsqfree_rms": nbb["nbb_records"][-1]["low_nonsqfree_rms"],
            "baez_duarte_const": nbb["baez_duarte_const"],
            "suzuki_sum_rule": nbb["suzuki_sum_rule"],
            "critical_shift_gap": nbb["critical_shift_gap"],
        },
        "system_iii_conrey_li_vs_alpoge": {
            "rho34_imag_str": cl["rho34_imag_str"],
            "eq32_at_34th_zero": cl["eq32_at_34th_zero"],
            "eq32_at_34th_zero_str": cl["eq32_at_34th_zero_str"],
            "zeros_1_to_33_all_nonneg": cl["zeros_1_to_33_all_nonneg"],
            "eq34_at_w_minus_282": cl["eq34_at_w_minus_282"],
            "eq34_at_w_minus_282_str": cl["eq34_at_w_minus_282_str"],
            "alpoge_grh_compact_stats": cl["alpoge_grh_compact_stats"],
        },
    }


def generate_fig9_local_nogo_and_emergence_triad() -> dict:
    print("[Fig 9] Generating Phase 4 Origin Mystery, Local No-Go & Minimal Emergence Triad...")
    ast_p4 = audit_phase4_prime_free_ast()
    bs = verify_bohr_sommerfeld_smooth([15.0, 40.0, 100.0, 200.0])
    sch = solve_smooth_wu_sprung_schrodinger()
    zeros_80 = get_riemann_zeros_oracle(80, dps=25)
    tau_pts = np.linspace(0.45, 2.35, 381)
    tr_sm = compute_smooth_gaussian_trace_spectrum(sch["eigenvalues"], tau_pts)
    tr_zr = compute_smooth_gaussian_trace_spectrum(
        zeros_80, tau_pts, E_center=tr_sm["E_center"], sigma_E=tr_sm["sigma_E"]
    )
    ws = reconstruct_wu_sprung_oscillatory_potential_oracle(
        n_zeros_match=64, n_basis_half=220, half_width=16.0, n_iters=36
    )
    bell = verify_bellissard_diagnostics_suite(n_list=(12, 18, 24, 32, 42, 54))
    hur = verify_bellissard_hurwitz_divergence_oracle(
        R_grid=(5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0, 800.0), dps=30
    )
    seesaw = build_multichannel_seesaw_toy(n_modes=18, n_channels=4)
    triad = summarize_minimal_emergence_triad()

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) System A: Smooth Wu-Sprung Abel potential vs fractal d~1.43-1.50 fit + box-counting inset
    xg = ws["x_grid"]
    mask_x = np.abs(xg) <= 3.8
    ax_a.plot(
        xg[mask_x],
        ws["V_smooth"][mask_x],
        color="#1d4ed8",
        linewidth=2.0,
        label=r"Smooth Abel $V_{\mathrm{WS}}^{\mathrm{smooth}}(x)$ (zero primes)",
    )
    ax_a.plot(
        xg[mask_x],
        ws["V_fractal"][mask_x],
        color="#dc2626",
        linewidth=1.15,
        alpha=0.88,
        label=rf"Fractal Wu--Sprung ($K=64$, $\mathrm{{RMS}}={ws['final_eigenvalue_rms']:.1e}$)",
    )
    ax_a.set_xlim(-3.8, 3.8)
    ax_a.set_ylim(0.0, 112.0)
    ax_a.set_xlabel(r"Position $x$")
    ax_a.set_ylabel(r"Confining potential $V(x)$")
    ax_a.set_title(r"(a) System A: Smooth Abel vs Wu--Sprung Fractal Potential ($d \approx 1.5$)")
    ax_a.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    fa = ws["fractal_analysis"]
    ax_ins_a = ax_a.inset_axes([0.23, 0.54, 0.54, 0.39])
    inv_s = 1.0 / np.asarray(fa["scales"], dtype=float)
    b_cnt = np.asarray(fa["box_counts"], dtype=float)
    ax_ins_a.loglog(inv_s, b_cnt, "o-", color="#b91c1c", markersize=4.0, label=rf"$d_{{\mathrm{{box}}}} = {fa['box_dim']:.2f}$")
    ax_ins_a.loglog(
        inv_s,
        b_cnt[0] * (inv_s / inv_s[0]) ** 1.5,
        "--",
        color="#334155",
        linewidth=1.2,
        label=r"Ref slope $1.5$",
    )
    ax_ins_a.minorticks_off()
    ax_ins_a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_ins_a.set_xticks([30.0, 100.0, 300.0])
    ax_ins_a.set_xticklabels([r"$30$", r"$100$", r"$300$"])
    ax_ins_a.set_ylim(float(np.min(b_cnt)) * 0.65, float(np.max(b_cnt)) * 1.45)
    ax_ins_a.set_xlabel(r"$1/\varepsilon$", fontsize=7.2, labelpad=1.0)
    ax_ins_a.set_ylabel(r"$N_{\mathrm{box}}(\varepsilon)$", fontsize=7.2)
    ax_ins_a.tick_params(axis="both", labelsize=6.8, pad=1.5)
    ax_ins_a.set_title(rf"$\Delta V$ Box Scaling ($2-H={fa['variation_dim_2_minus_H']:.2f}$)", fontsize=7.4, pad=2.5)
    ax_ins_a.legend(loc="upper left", fontsize=6.4, framealpha=0.92)

    # (b) Gaussian-windowed Fourier periodic-orbit trace: smooth local Schrodinger vs Riemann zeros
    ax_b.semilogy(
        tr_zr["tau"],
        np.maximum(tr_zr["trace_abs"], 1e-6),
        color="#dc2626",
        linewidth=1.5,
        label=r"Exact Riemann zeros $\gamma_1\dots\gamma_{80}$",
    )
    ax_b.semilogy(
        tr_sm["tau"],
        np.maximum(tr_sm["trace_abs"], 1e-6),
        color="#2563eb",
        linewidth=1.8,
        label=r"Smooth $V_{\mathrm{WS}}^{\mathrm{smooth}}$ Schrödinger levels",
    )
    prime_labels = [
        (math.log(2.0), r"$\ln 2$"),
        (math.log(3.0), r"$\ln 3$"),
        (math.log(4.0), r"$\ln 4$"),
        (math.log(5.0), r"$\ln 5$"),
        (math.log(7.0), r"$\ln 7$"),
        (math.log(9.0), r"$\ln 9$"),
    ]
    for pt, plab in prime_labels:
        ax_b.axvline(pt, color="#64748b", linestyle=":", linewidth=1.0)
        ax_b.text(pt + 0.015, 0.36, plab, fontsize=7.6, color="#334155", rotation=90, va="bottom")
    ax_b.set_xlim(0.45, 2.35)
    ax_b.set_ylim(2e-6, 0.9)
    ax_b.set_xlabel(r"Periodic-orbit period $\tau$")
    ax_b.set_ylabel(r"Gaussian-windowed trace $|T(\tau)|$")
    ax_b.set_title(r"(b) Smooth Local No-Go: Zero Prime Orbits at $\ln(p^m)$")
    ax_b.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    # (c) System B: BBM Laguerre conditioning & Bellissard Hurwitz divergence inset
    n_arr = [r["N"] for r in bell["scaling"]]
    ax_c.semilogy(
        n_arr,
        [r["cond_S"] for r in bell["scaling"]],
        "o-",
        color="#2563eb",
        linewidth=1.9,
        markersize=5.5,
        label=r"Shift condition number $\kappa(S_N)$",
    )
    ax_c.semilogy(
        n_arr,
        [r["cond_Delta"] for r in bell["scaling"]],
        "s-",
        color="#d97706",
        linewidth=1.8,
        markersize=5.0,
        label=r"Difference $\kappa(\Delta_N)$ ($\Delta = I - S$)",
    )
    ax_c.semilogy(
        n_arr,
        [r["non_normality_ratio"] for r in bell["scaling"]],
        "^-",
        color="#7c3aed",
        linewidth=1.6,
        markersize=5.0,
        label=r"Non-normality $\|[H_N, H_N^*]\|_F / \|H_N\|_F$",
    )
    ax_c.text(
        0.54,
        0.04,
        rf"$\|I - S_N S_N^*\|_2 \to {bell['scaling'][-1]['coisometry_defect_norm']:.4f}$"
        + "\n"
        + rf"$(n_+, n_-)=(1,0)$ res: ${bell['deficiency_adjoint_residual']:.1e}$",
        transform=ax_c.transAxes,
        fontsize=7.6,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_c.set_ylim(2.0, 2.0e6)
    ax_c.set_xlabel(r"Laguerre truncation dimension $N$")
    ax_c.set_ylabel(r"Conditioning / non-normality magnitude")
    ax_c.set_title(r"(c) System B: BBM Shift--Dilation & Bellissard Obstructions")
    ax_c.legend(loc="lower left", fontsize=7.3, framealpha=0.94)

    ax_ins_c = ax_c.inset_axes([0.12, 0.59, 0.39, 0.36])
    r_pts = np.asarray(hur["R"], dtype=float)
    ax_ins_c.loglog(
        r_pts,
        hur["l2_sq_crit"],
        "o-",
        color="#dc2626",
        markersize=3.8,
        label=rf"$\mathrm{{Re}}\,z=1/2$ ($\sim R^{{{hur['crit_growth_slope_R']:.2f}}}$)",
    )
    ax_ins_c.loglog(
        r_pts,
        hur["l2_sq_conv"],
        "s--",
        color="#059669",
        markersize=3.6,
        label=r"$\mathrm{Re}\,z=1.8 > 3/2$",
    )
    ax_ins_c.minorticks_off()
    ax_ins_c.set_xlabel(r"$R$", fontsize=7.2, labelpad=1.0)
    ax_ins_c.set_ylabel(r"$\int_0^R |\psi_z|^2 dx$", fontsize=7.2)
    ax_ins_c.tick_params(axis="both", labelsize=6.8, pad=1.0)
    ax_ins_c.set_title(r"Hurwitz $\psi_z(x) \notin L^2(0,\infty)$", fontsize=7.4, pad=2.0)
    ax_ins_c.legend(loc="upper left", fontsize=6.2, framealpha=0.92)

    # (d) System C: Positive multi-channel seesaw Gram spectrum + Minimal Emergence Triad table
    evals_g = np.sort(np.linalg.eigvalsh(seesaw["G"]))
    modes = np.arange(1, len(evals_g) + 1)
    ax_d.bar(modes, evals_g, color="#0d9488", edgecolor="#134e4a", linewidth=0.7, width=0.68, label=r"Eigenvalues of $G = \sum_{k=1}^4 \Theta_k^* \Theta_k \geq 0$")
    ax_d.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3)

    card = matplotlib.patches.FancyBboxPatch(
        (0.025, 0.655),
        0.95,
        0.315,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax_d.transAxes,
        facecolor="#f8fafc",
        edgecolor="#94a3b8",
        linewidth=0.9,
        alpha=0.96,
        zorder=4,
    )
    ax_d.add_patch(card)
    ax_d.text(
        0.04,
        0.945,
        r"Minimal Triad: (1) $xp$ dilation + (2) $\mathbb{Z}$ lattice + (3) Seesaw $\Theta^*\Theta\geq 0$",
        transform=ax_d.transAxes,
        fontsize=7.3,
        fontweight="bold",
        color="#0f172a",
        va="top",
        zorder=5,
    )
    col_x = (0.04, 0.45, 0.56, 0.70, 0.85)
    for cx, hdr in zip(col_x, [r"Architecture", r"$xp$", r"$\mathbb{Z}$", r"Seesaw", r"Zeros"]):
        ax_d.text(
            cx,
            0.895,
            hdr,
            transform=ax_d.transAxes,
            fontsize=7.0,
            fontweight="bold",
            color="#334155",
            va="top",
            ha=("left" if cx < 0.2 else "center"),
            zorder=5,
        )
    table_rows = [
        (r"1. Smooth $V_{\mathrm{WS}}^{\mathrm{smooth}}$", "Y", "N", "Y", "N"),
        (r"2. Fractal Wu--Sprung ($d\approx 1.5$)", "Y", "Y*", "Y", "Y*"),
        (r"3. BBM $\Delta^{-1}H_{xp}\Delta$", "Y", "Y", "N", "N"),
        (r"4. Suzuki $H_{\omega,a}$ ($a\leq 1.35$)", "Y", "Y", "Y", "Y"),
        (r"5. Alpöge grh-lean ($r\asymp x^5$)", "Y", "Y", "Y", "Y"),
    ]
    row_ys = [0.848, 0.806, 0.764, 0.722, 0.680]
    for ry, (name, c1, c2, c3, c4) in zip(row_ys, table_rows):
        ax_d.text(col_x[0], ry, name, transform=ax_d.transAxes, fontsize=6.9, color="#0f172a", va="top", ha="left", zorder=5)
        for cx, val in zip(col_x[1:], (c1, c2, c3, c4)):
            vcol = "#15803d" if val == "Y" else ("#b45309" if val == "Y*" else "#b91c1c")
            ax_d.text(cx, ry, val, transform=ax_d.transAxes, fontsize=6.9, fontweight="bold", color=vcol, va="top", ha="center", zorder=5)

    ax_d.set_xlim(0.2, len(evals_g) + 0.8)
    ax_d.set_ylim(-0.08, max(float(np.max(evals_g)) * 1.68, 6.35))
    ax_d.set_xlabel(r"Gram mode index $k$ ($n_{\mathrm{modes}}=18$, $n_{\mathrm{channels}}=4$)")
    ax_d.set_ylabel(r"Eigenvalue $\lambda_k(G)$")
    ax_d.set_title(r"(d) System C: Minimal Emergence Triad & Seesaw $G = \sum \Theta_k^*\Theta_k \geq 0$")
    ax_d.legend(loc="lower right", fontsize=7.6, framealpha=0.94)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig9_local_nogo_and_emergence_triad.{ext}")
    plt.close(fig)

    idx_ln2 = int(np.argmin(np.abs(tau_pts - math.log(2.0))))
    return {
        "ast_phase4_passed": bool(ast_p4["passed"]),
        "ast_phase4_n_audited": int(ast_p4["n_audited_functions"]),
        "system_a_smooth_wu_sprung": {
            "E0": float(bs["E0"]),
            "bohr_sommerfeld_max_abs_err": float(bs["max_abs_err"]),
            "wkb_half_integer_rms": float(sch["wkb_half_integer_rms"]),
            "trace_at_ln2_smooth": float(tr_sm["trace_abs"][idx_ln2]),
            "trace_at_ln2_zeta": float(tr_zr["trace_abs"][idx_ln2]),
            "fractal_fit_K": 64,
            "fractal_eigenvalue_rms": float(ws["final_eigenvalue_rms"]),
            "fractal_box_dim": float(fa["box_dim"]),
            "fractal_2_minus_H": float(fa["variation_dim_2_minus_H"]),
        },
        "system_b_bbm_bellissard": {
            "deficiency_indices": list(bell["deficiency_indices"]),
            "deficiency_adjoint_residual": float(bell["deficiency_adjoint_residual"]),
            "scaling": bell["scaling"],
            "hurwitz_bc_abs_at_zero": float(hur["bc_abs_at_zero"]),
            "hurwitz_max_shift_err": float(hur["max_shift_identity_err"]),
            "hurwitz_crit_slope_R": float(hur["crit_growth_slope_R"]),
            "hurwitz_l2_sq_crit_R800": float(hur["l2_sq_crit"][-1]),
            "hurwitz_l2_sq_conv_R800": float(hur["l2_sq_conv"][-1]),
        },
        "system_c_seesaw_and_triad": {
            "toy_min_eig": float(seesaw["min_eig"]),
            "toy_max_eig": float(seesaw["max_eig"]),
            "toy_all_nonneg": bool(seesaw["all_nonneg"]),
            "triad_architectures": triad,
        },
    }


def generate_fig10_route2_multichannel_seesaw() -> dict:
    """
    Generate Figure 10: Route 2 Multi-Channel Seesaw Deflation CAP Beyond p=2 (a = 1.45 > sqrt(2))
    and Formal Resolution of the a -> +inf / omega -> 0+ "Last Mile".
    """
    cert_35 = certify_suzuki_contraction_multichannel_seesaw_iv(a=1.45, omega=0.35)
    cert_25 = certify_suzuki_contraction_multichannel_seesaw_iv(a=1.45, omega=0.25)
    stair = compute_channel_growth_staircase(
        a_grid=[1.15, 1.25, 1.35, 1.45, 1.60, 1.80, 2.00, 2.30, 2.70, 3.20],
        omega_values=[0.35, 0.25, 0.15, 0.08],
        k_values=(0, 1, 2, 3, 4, 5),
        s_cusp_ref=0.20,
        n_basis=32,
    )
    barrier = quantify_alpoge_seesaw_multiplicity_barrier(
        a_grid=[1.25, 1.35, 1.45, 1.65, 1.90, 2.25, 2.75, 3.40],
        omega_ref=0.25,
        s_cusp_ref=0.20,
        n_basis=32,
    )
    traj = analyze_coupled_omega_a_trajectory(
        a_grid=[1.15, 1.25, 1.35, 1.45, 1.65, 1.90],
        omega_grid=[0.06, 0.12, 0.20, 0.35],
        n_basis=24,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.4))
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel (a): Unconditional CAP crossing prime p=2 cusp (a = 1.45 > sqrt(2)) via K=3 C^1 Hermite seesaw
    labels_a = [
        r"$\omega = 0.35$" + "\n" + r"$a=1.45 > \sqrt{2}$",
        r"$\omega = 0.25$" + "\n" + r"$a=1.45 > \sqrt{2}$",
    ]
    x_pos = np.array([0.0, 0.74])
    w_bar = 0.18
    certs = [cert_35, cert_25]

    a_vals = [c.a_subspace_upper_iv for c in certs]
    dc_vals = [c.d_cusp_schur_upper_iv for c in certs]
    ds_vals = [c.d_smooth_upper_iv for c in certs]
    op_vals = [c.op_norm_upper_iv for c in certs]

    ax_a.bar(x_pos - w_bar, a_vals, width=w_bar, color="#2563eb", label=r"Unsplit $a_{\mathrm{ub}} = \|P_U H_{\omega,a} P_U\|_2$")
    ax_a.bar(x_pos, dc_vals, width=w_bar, color="#f59e0b", label=r"Complement cusp $\|H_{\mathrm{cusp}}\|_{\mathrm{Schur}}$")
    ax_a.bar(x_pos, ds_vals, width=w_bar, bottom=dc_vals, color="#10b981", alpha=0.88, label=r"Complement smooth $\|Q_U H_s Q_U\|_2$")
    ax_a.bar(x_pos + w_bar, op_vals, width=w_bar, color="#7c3aed", label=r"Seesaw closure $\|H_{\omega,a}\|_2 \leq \mathrm{op}_{\mathrm{ub}} < 1$")
    ax_a.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.4, label=r"Critical threshold $\|H\| = 1$")

    def _fmt_sci(val: float) -> str:
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10.0 ** exp)
        return rf"{mant:.2f}\times 10^{{{exp}}}"

    for xi, c in zip(x_pos, certs):
        ax_a.text(
            xi + w_bar * 0.4,
            1.028,
            rf"$\mathrm{{margin}} = +{_fmt_sci(c.margin_below_one_iv)}$" + "\n" + rf"$b/b_{{\mathrm{{crit}}}} = {c.b_coupling_upper_iv / c.b_crit_upper_iv:.2f}$",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#4c1d95",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": "#f5f3ff", "edgecolor": "#c4b5fd"},
        )
        ax_a.text(xi, c.d_compl_upper_iv + 0.015, rf"$d={c.d_compl_upper_iv:.3f}$", ha="center", va="bottom", fontsize=7.3, color="#065f46")

    # Zoom inset placed in empty right column (zero overlap with vertical bars or tick labels)
    ax_ins_a = ax_a.inset_axes([0.66, 0.14, 0.31, 0.45])
    mids_ins = [1.0 - c.op_norm_upper_iv for c in certs]
    ax_ins_a.barh([0, 1], mids_ins, height=0.50, color=["#2563eb", "#7c3aed"], alpha=0.88)
    ax_ins_a.set_xscale("log")
    ax_ins_a.set_xlim(4e-6, 6e-4)
    ax_ins_a.set_yticks([0, 1])
    yt_labels = ax_ins_a.set_yticklabels([r"$\omega=0.35$", r"$\omega=0.25$"], fontsize=6.9)
    for lbl in yt_labels:
        lbl.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.0})
    ax_ins_a.set_xlabel(r"Certified margin $1 - \mathrm{op}_{\mathrm{ub}}$", fontsize=7.2)
    ax_ins_a.set_title(r"Zero-RH Margin Below $1$", fontsize=7.5, pad=2.5)
    ax_ins_a.tick_params(axis="both", labelsize=7.0, pad=2.0)
    ax_ins_a.grid(True, which="both", alpha=0.25)

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(labels_a)
    ax_a.set_xlim(-0.32, 2.08)
    ax_a.set_ylim(0.0, 1.40)
    ax_a.set_ylabel("Operator norm upper bound (mpmath.iv)")
    ax_a.set_title(r"(a) Unconditional CAP Crossing $p=2$ ($a=1.45 > \sqrt{2}$, $K=3$)")
    ax_a.legend(loc="upper center", ncol=2, fontsize=6.8, framealpha=0.95)
    ax_a.grid(True, axis="y", alpha=0.25)

    # Panel (b): Courant-Fischer Fixed-K Ceiling & K_min(a) Staircase
    rows_w25 = stair["staircases_by_omega"]["0.25"]
    a_st = np.array([r["a"] for r in rows_w25], dtype=float)
    col_k = {0: "#dc2626", 1: "#d97706", 3: "#2563eb", 5: "#059669"}
    for kv in (0, 1, 3, 5):
        ys = [r["courant_fischer_ceilings"][str(kv)] for r in rows_w25]
        lbl = rf"$K={kv}$: $|\lambda_{{{kv+1}}}(H_{{0.25,a}})|$"
        ax_b.plot(a_st, ys, "o-", color=col_k[kv], linewidth=1.7, markersize=4.5, label=lbl)

    ax_b.axhline(0.80, color="#64748b", linestyle=":", linewidth=1.2, label=r"Complement ceiling $1 - s_{\mathrm{cusp}} = 0.80$")
    ax_b.axvline(math.sqrt(2.0), color="#7c3aed", linestyle="--", linewidth=1.2, label=r"First prime $a=\sqrt{2}\approx 1.414$")
    ax_b.axvline(math.sqrt(3.0), color="#475569", linestyle="-.", linewidth=1.0, label=r"$a=\sqrt{3}\approx 1.732$")
    ax_b.set_xlim(1.10, 3.25)
    ax_b.set_ylim(0.48, 1.03)
    ax_b.set_xlabel(r"Truncation radius $a$ ($L = \ln a$)")
    ax_b.set_ylabel(r"Fixed-$K$ lower bound $|\lambda_{K+1}(H_{\omega,a})|$")
    ax_b.set_title("(b) Courant\u2013Fischer Fixed-$K$ Obstruction & " + r"$K_{\min}(a) \to +\infty$")

    # Place inset strictly below y = 0.80 (top edge at ~0.46 < 0.58) so no line crosses y-label
    ax_b_ins = ax_b.inset_axes([0.58, 0.11, 0.39, 0.34])
    ax_b_ins.patch.set_facecolor("white")
    for om_s, col_o in [("0.35", "#2563eb"), ("0.25", "#7c3aed"), ("0.15", "#dc2626")]:
        rows_o = stair["staircases_by_omega"][om_s]
        ax_b_ins.step(
            [r["a"] for r in rows_o],
            [r["k_min_cusp"] for r in rows_o],
            where="post",
            color=col_o,
            linewidth=1.5,
            label=rf"$\omega={om_s}$",
        )
    ax_b_ins.set_xlabel(r"$a$", fontsize=7.0, labelpad=1.0)
    ax_b_ins.set_ylabel(r"$K_{\min}(a)$", fontsize=7.0, labelpad=1.5)
    ax_b_ins.set_title(r"Required Channels ($|\lambda_k| \geq 0.80$)", fontsize=7.3, pad=2.0)
    ax_b_ins.tick_params(axis="both", labelsize=6.8)
    ax_b_ins.legend(loc="upper left", fontsize=6.4, framealpha=0.94)
    ax_b_ins.grid(True, alpha=0.25)
    ax_b.legend(loc="lower left", fontsize=6.8, framealpha=0.95)
    ax_b.grid(True, alpha=0.25)

    # Panel (c): Alpoge grh-lean seesaw r asymp x^5 vs Route 2 K_min(a) (cropped to x <= 1200 to prevent y-crush)
    fin_b = barrier["finite_a_comparison"]
    asy_b = [r for r in barrier["asymptotic_scaling_curve"] if r["x"] <= 1200.0]
    x_asy = np.array([r["x"] for r in asy_b], dtype=float)
    r_x5 = np.array([r["alpoge_rank_x5"] for r in asy_b], dtype=float)
    m_x = np.array([r["alpoge_modulus_x_half_minus_8eps"] for r in asy_b], dtype=float)
    k_log = np.array([r["route2_approx_k_asymptotic_log"] for r in asy_b], dtype=float)

    ax_c.loglog(x_asy, r_x5, "--", color="#dc2626", linewidth=1.8, label=r"Alpöge grh-lean covolume $r(x) = x^5$")
    ax_c.loglog(x_asy, m_x, "-.", color="#d97706", linewidth=1.7, label=r"grh-lean modulus $m(x) = x^{1/2 - 8\varepsilon}$ ($\varepsilon=1/32$)")
    ax_c.loglog(x_asy, k_log, ":", color="#2563eb", linewidth=1.6, label=r"Route 2 logarithmic envelope $K_{\min} \sim \ln x$")
    ax_c.loglog(
        [r["x_prime_cutoff"] for r in fin_b],
        [max(1, r["route2_k_min"]) for r in fin_b],
        "o-",
        color="#1d4ed8",
        markersize=5.2,
        linewidth=1.8,
        label=r"Empirical Route 2 $K_{\min}(x=a^2, \omega=0.25)$",
    )
    ax_c.axhline(3.0, color="#059669", linestyle="--", linewidth=1.2)
    ax_c.annotate(
        r"Fixed $K=3$ ceiling (fails for $x \geq 3$)",
        xy=(70.0, 3.0),
        xytext=(120.0, 120.0),
        ha="center",
        va="center",
        fontsize=7.3,
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7"},
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.1},
    )
    ax_c.set_ylim(0.45, 5.0e15)
    ax_c.set_xlabel(r"Arithmetic cutoff $x = a^2 = e^{2L}$")
    ax_c.set_ylabel(r"Auxiliary rank / multiplicity")
    ax_c.set_title(r"(c) Seesaw Multiplicity Scaling vs. grh-lean ($r \asymp x^5$)")
    ax_c.legend(loc="upper left", fontsize=7.1, framealpha=0.95)
    ax_c.grid(True, which="both", alpha=0.25)

    # Panel (d): Coupled (omega -> 0+, a -> +inf) double limit & K_1 signature inset
    cols_om = {0.35: "#2563eb", 0.20: "#059669", 0.12: "#d97706", 0.06: "#dc2626"}
    for omv in traj["omega_grid"]:
        pts = [r for r in traj["grid_records"] if abs(r["omega"] - omv) < 1e-9]
        ax_d.semilogy(
            [p["a"] for p in pts],
            [max(1e-16, p["spectral_gap_1_minus_norm"]) for p in pts],
            "o-",
            color=cols_om[round(omv, 2)],
            linewidth=1.8,
            markersize=4.8,
            label=rf"$\omega = {omv:.2f}$",
        )
    ax_d.axvline(1.45, color="#7c3aed", linestyle="--", linewidth=1.2, label=r"Route 2 CAP benchmark $a = 1.45$")
    ax_d.set_xlim(1.12, 1.96)
    ax_d.set_ylim(2e-13, 0.25)
    ax_d.set_xlabel(r"Truncation radius $a$")
    ax_d.set_ylabel(r"Spectral contraction gap $1 - \|H_{\omega,a}\|_2$")
    ax_d.set_title(r"(d) Coupled $(\omega \to 0^+, a \to +\infty)$ Exponential Gap Closure")

    # Place inset high & right ([0.63, 0.60, 0.34, 0.34]) completely above all falling gap curves
    ax_d_ins = ax_d.inset_axes([0.63, 0.60, 0.34, 0.34])
    ax_d_ins.patch.set_facecolor("white")
    k1_rows = traj["k1_growth_by_a"]
    ax_d_ins.semilogy(
        [r["a"] for r in k1_rows],
        [abs(r["K_pp_max_eig"]) for r in k1_rows],
        "s-",
        color="#2563eb",
        markersize=3.6,
        label=r"$|\lambda_{\max}(K_{1,++})|$ ($<0$)",
    )
    ax_d_ins.semilogy(
        [r["a"] for r in k1_rows],
        [r["K_mm_min_eig"] for r in k1_rows],
        "^-",
        color="#dc2626",
        markersize=3.6,
        label=r"$\lambda_{\min}(K_{1,--})$ ($>0$)",
    )
    ax_d_ins.set_ylim(5e-12, 2.0)
    ax_d_ins.set_xlabel(r"$a$", fontsize=6.8, labelpad=1.0)
    ax_d_ins.set_ylabel(r"$K_1$ push", fontsize=6.8, labelpad=1.5)
    ax_d_ins.set_title(r"Comb Derivative Decay ($a\uparrow$)", fontsize=7.1, pad=2.0)
    ax_d_ins.tick_params(axis="both", labelsize=6.6)
    ax_d_ins.legend(loc="lower left", fontsize=6.0, framealpha=0.94)
    ax_d_ins.grid(True, which="both", alpha=0.25)

    ax_d.legend(loc="lower left", fontsize=7.4, framealpha=0.95)
    ax_d.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig10_route2_multichannel_seesaw.{ext}")
    plt.close(fig)

    return {
        "cert_a145_w035": {
            "a": cert_35.a,
            "omega": cert_35.omega,
            "k_channels": cert_35.k_channels,
            "a_subspace_upper_iv": cert_35.a_subspace_upper_iv,
            "b_coupling_upper_iv": cert_35.b_coupling_upper_iv,
            "b_crit_upper_iv": cert_35.b_crit_upper_iv,
            "d_cusp_schur_upper_iv": cert_35.d_cusp_schur_upper_iv,
            "d_galerkin_def_upper_iv": cert_35.d_galerkin_def_upper_iv,
            "d_smooth_upper_iv": cert_35.d_smooth_upper_iv,
            "d_compl_upper_iv": cert_35.d_compl_upper_iv,
            "op_norm_upper_iv": cert_35.op_norm_upper_iv,
            "margin_below_one_iv": cert_35.margin_below_one_iv,
            "is_certified_lt_one": cert_35.is_certified_lt_one,
            "sigma_proj_compl_iv": cert_35.sigma_proj_compl_iv,
            "gram_error_frob_iv": cert_35.gram_error_frob_iv,
        },
        "cert_a145_w025": {
            "a": cert_25.a,
            "omega": cert_25.omega,
            "k_channels": cert_25.k_channels,
            "a_subspace_upper_iv": cert_25.a_subspace_upper_iv,
            "b_coupling_upper_iv": cert_25.b_coupling_upper_iv,
            "b_crit_upper_iv": cert_25.b_crit_upper_iv,
            "d_cusp_schur_upper_iv": cert_25.d_cusp_schur_upper_iv,
            "d_galerkin_def_upper_iv": cert_25.d_galerkin_def_upper_iv,
            "d_smooth_upper_iv": cert_25.d_smooth_upper_iv,
            "d_compl_upper_iv": cert_25.d_compl_upper_iv,
            "op_norm_upper_iv": cert_25.op_norm_upper_iv,
            "margin_below_one_iv": cert_25.margin_below_one_iv,
            "is_certified_lt_one": cert_25.is_certified_lt_one,
            "sigma_proj_compl_iv": cert_25.sigma_proj_compl_iv,
            "gram_error_frob_iv": cert_25.gram_error_frob_iv,
        },
        "staircase_w025": rows_w25,
        "alpoge_comparison": barrier["finite_a_comparison"],
        "coupled_trajectory_k1": traj["k1_growth_by_a"],
        "coupled_trajectory_grid": traj["grid_records"],
    }


def generate_fig11_post_grh_infinite_horizon() -> dict:
    """
    Generate Figure 11 (paper main Fig. 7): Direction A post-GRH global infinite-horizon
    closure connecting Statements.RiemannZetaZerosOnLine to ||H_{omega,a}|| < 1 for all a > 0.
    """
    print("[Fig 11 / Main Fig 7] Verifying 50-digit innerness, Pythagorean tail leakage, and a -> 12 streaming ...")
    with mp.workdps(45):
        zeros_5_exact = [float(mp.im(mp.zetazero(k))) for k in range(1, 6)]
    u_plot = np.unique(np.concatenate([np.linspace(0.0, 35.0, 141), np.asarray(zeros_5_exact, dtype=float)])).tolist()
    inner_res = verify_post_grh_suzuki_innerness_mp(
        omega_list=(0.25,),
        u_grid=u_plot,
        v_levels=(0.0, 0.25, 0.60),
        n_zeros_check=5,
        dps=45,
    )
    tail_25 = verify_pythagorean_tail_leakage(
        a_list=(1.10, 1.15, 1.25, 1.35, 1.45, 1.55),
        omega=0.25,
        n_basis=24,
        u_tail_span=3.2,
    )
    tail_75 = verify_pythagorean_tail_leakage(
        a_list=(1.10, 1.15, 1.25, 1.35, 1.45, 1.55),
        omega=0.75,
        n_basis=24,
        u_tail_span=3.2,
    )
    traj = trace_post_grh_infinite_horizon_trajectory(
        a_resolved=(1.05, 1.15, 1.25, 1.35, 1.45, 1.65, 1.85, 2.0, 2.5, 3.0, 4.0, 5.0),
        a_asymptotic=(8.0, 12.0),
        omega_list=(0.25, 0.35, 0.75),
        n_basis=16,
        quad_s=160,
    )
    regimes = summarize_three_regimes_architecture()

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.2), constrained_layout=True)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel (a): Critical-strip Suzuki innerness |Theta_0.25(u + i v)|
    in25 = inner_res["by_omega"]["0.25"]
    u_arr = np.asarray(inner_res["u_grid"], dtype=float)
    ax_a.plot(u_arr, in25["uhp_curves"]["0.00"], "--", color="#334155", linewidth=1.6, label=r"$v = 0$ ($|\Theta_{0.25}(u)| = 1$)")
    ax_a.plot(u_arr, in25["uhp_curves"]["0.60"], "-", color="#2563eb", linewidth=1.8, label=r"$v = 0.60$ ($\max|\Theta| < 1$)")
    ax_a.plot(u_arr, in25["uhp_curves"]["0.25"], "-", color="#dc2626", linewidth=1.8, label=r"$v = 0.25$ ($\operatorname{Im} z = \omega$)")

    zeros_5 = inner_res["gamma_zeros"][:5]
    for idx_z, gam in enumerate(zeros_5):
        ax_a.axvline(gam, color="#7c3aed", linestyle=":", linewidth=1.0, alpha=0.65)
        ax_a.text(
            gam,
            1.04,
            rf"$\gamma_{idx_z + 1}$",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#5b21b6",
            bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        )
    bdry_err_a = float(in25["max_boundary_unimodular_err"])
    if bdry_err_a > 0.0:
        exp_a = int(math.floor(math.log10(bdry_err_a)))
        mant_a = bdry_err_a / (10.0 ** exp_a)
        err_tex = rf"\leq {mant_a:.1f}\times 10^{{{exp_a}}}"
    else:
        err_tex = r"= 0"
    ax_a.text(
        0.03,
        0.97,
        rf"Post-GRH $\omega=0.25 < 1/2$: unimodular err ${err_tex}$",
        transform=ax_a.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        color="#1e293b",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax_a.set_xlim(0.0, 35.0)
    ax_a.set_ylim(-0.04, 1.24)
    ax_a.set_xlabel(r"Spectral frequency $u = \operatorname{Re}(z)$")
    ax_a.set_ylabel(r"Inner ratio $|\Theta_{0.25}(u + i v)|$")
    ax_a.set_title(r"(a) Post-GRH Critical-Strip Innerness ($|\Theta_\omega(z)| < 1$)")
    ax_a.legend(loc="lower left", fontsize=7.2, framealpha=0.95)
    ax_a.grid(True, alpha=0.25)

    # Panel (b): Suzuki Lemmas 4.3-4.4 Pythagorean Tail Leakage
    a_tail_25 = np.array([r["a"] for r in tail_25], dtype=float)
    miss_25 = np.array([max(1e-12, r["theoretical_missing_energy"]) for r in tail_25], dtype=float)
    cap_25 = np.array([max(1e-12, r["tail_energy_captured"]) for r in tail_25], dtype=float)
    a_tail_75 = np.array([r["a"] for r in tail_75], dtype=float)
    miss_75 = np.array([max(1e-12, r["theoretical_missing_energy"]) for r in tail_75], dtype=float)
    cap_75 = np.array([max(1e-12, r["tail_energy_captured"]) for r in tail_75], dtype=float)

    ax_b.semilogy(a_tail_75, miss_75, "o-", color="#2563eb", linewidth=1.8, markersize=5.0, label=r"$\omega=0.75$ missing $1 - \|H_{\omega,a} f_1\|_2^2$")
    ax_b.semilogy(a_tail_75, cap_75, "s--", color="#60a5fa", linewidth=1.6, markersize=4.5, label=r"$\omega=0.75$ external tail $\int_a^{a e^{3.2}} |H_\omega f_1|^2$")
    ax_b.semilogy(a_tail_25, miss_25, "o-", color="#dc2626", linewidth=1.8, markersize=5.0, label=r"$\omega=0.25$ missing $1 - \|H_{\omega,a} f_1\|_2^2$")
    ax_b.semilogy(a_tail_25, cap_25, "^--", color="#f59e0b", linewidth=1.6, markersize=4.8, label=r"$\omega=0.25$ external tail $\int_a^{a e^{3.2}} |H_\omega f_1|^2$")

    ax_b.text(
        0.04,
        0.06,
        r"Pythagorean balance $\forall a > 0$:" + "\n" + r"$\|H_{\omega,a} f_1\|_2^2 + \|(I - P_a) H_\omega f_1\|_2^2 = 1$" + "\n" + r"Non-compact tail $> 0 \Rightarrow \|H_{\omega,a}\| < 1$",
        transform=ax_b.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.3,
        color="#7c2d12",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#fff7ed", "edgecolor": "#fdba74"},
    )
    ax_b.set_xlim(1.07, 1.58)
    ax_b.set_ylim(1e-7, 2.5)
    ax_b.set_xlabel(r"Truncation radius $a$ ($L = \ln a$)")
    ax_b.set_ylabel(r"Isometric tail leakage energy")
    ax_b.set_title(r"(b) Paley–Wiener Non-Compact Tail Leakage ($\omega=0.25, 0.75$)")
    ax_b.legend(loc="upper right", fontsize=7.1, framealpha=0.96)
    ax_b.grid(True, which="both", alpha=0.25)

    # Panel (c): Global Infinite-Horizon Contraction Gaps out to a = 5.0 (inset log10 m_omega)
    colors_c = {"0.25": "#dc2626", "0.35": "#d97706", "0.75": "#2563eb"}
    markers_c = {"0.25": "o", "0.35": "s", "0.75": "^"}
    for w_key in ("0.75", "0.35", "0.25"):
        rows_r = traj["trajectories"][w_key]["resolved_rows"]
        a_r = [r["a"] for r in rows_r]
        g_r = [max(1e-16, r["spectral_gap"]) for r in rows_r]
        ax_c.semilogy(
            a_r,
            g_r,
            f"{markers_c[w_key]}-",
            color=colors_c[w_key],
            linewidth=1.7,
            markersize=4.5,
            label=rf"$\omega = {w_key}$ ($1 - \|H_{{\omega,a}}^{{(16)}}\|_2 > 0$)",
        )

    for p_val, lbl_p in ((2, r"$\sqrt{2}$"), (5, r"$\sqrt{5}$"), (11, r"$\sqrt{11}$"), (23, r"$\sqrt{23}$")):
        xp = math.sqrt(p_val)
        ax_c.axvline(xp, color="#94a3b8", linestyle=":", linewidth=0.9, alpha=0.8)
        ax_c.text(xp, 0.70, lbl_p, ha="center", va="center", fontsize=6.9, color="#475569", bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    ax_c.axvline(math.sqrt(3.0), color="#94a3b8", linestyle=":", linewidth=0.9, alpha=0.8)

    ax_c.axhline(2.22e-16, color="#475569", linestyle="--", linewidth=1.2)
    ax_c.text(1.09, 6.0e-16, r"IEEE-754 float64 horizon ($2.22 \times 10^{-16}$); Lean 4 extends $\forall a \to +\infty$", fontsize=7.0, color="#334155", va="bottom", ha="left")

    # Inset: Fredholm ratio log10 m_omega(a) > 0 across resolved a in [1.05, 5.0]
    ax_c_ins = ax_c.inset_axes([0.55, 0.52, 0.42, 0.38])
    for w_key in ("0.75", "0.35", "0.25"):
        rows_r = traj["trajectories"][w_key]["resolved_rows"]
        ax_c_ins.plot(
            [r["a"] for r in rows_r],
            [r["log10_m_omega"] for r in rows_r],
            f"{markers_c[w_key]}-",
            color=colors_c[w_key],
            linewidth=1.3,
            markersize=3.2,
            label=rf"$\omega={w_key}$",
        )
    ax_c_ins.set_xlabel(r"$a$", fontsize=7.2, labelpad=1.0)
    ax_c_ins.set_ylabel(r"$\log_{10} m_\omega(a)$", fontsize=7.2, labelpad=1.0)
    ax_c_ins.set_title(r"Galerkin Ratio $\log_{10} m_\omega^{(16)}(a) > 0$", fontsize=7.2, pad=2.5)
    ax_c_ins.tick_params(axis="both", labelsize=6.8)
    ax_c_ins.grid(True, alpha=0.25)

    ax_c.set_xlim(1.0, 5.15)
    ax_c.set_ylim(1e-16, 1.5)
    ax_c.set_xlabel(r"Truncation radius $a$ (primes $p=2\dots 23$; streaming verified to $a=12$, $34$ primes)")
    ax_c.set_ylabel(r"Contraction gap $1 - \|H_{\omega,a}^{(16)}\|_2$")
    ax_c.set_title(r"(c) Global Infinite-Horizon Gaps & Canonical Ratio $m_\omega(a)$")
    ax_c.legend(loc="lower left", bbox_to_anchor=(0.01, 0.09), fontsize=7.1, framealpha=0.95)
    ax_c.grid(True, which="both", alpha=0.25)

    # Panel (d): Three-Regime Parameter-Plane Architectural Closure Map
    ax_d.axhspan(0.50, 1.00, xmin=0.0, xmax=1.0, facecolor="#dbeafe", alpha=0.55)
    ax_d.fill_between([1.0, 1.35], 0.0, 0.50, facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.2, alpha=0.75)
    ax_d.fill_between([1.35, 1.45], 0.0, 0.50, facecolor="#ddd6fe", edgecolor="#7c3aed", linewidth=1.2, alpha=0.82)
    ax_d.fill_between([1.45, 25.0], 0.0, 0.50, facecolor="#dcfce7", edgecolor="#059669", linewidth=1.2, alpha=0.60, hatch="//")

    ax_d.axhline(0.50, color="#1d4ed8", linestyle="-", linewidth=1.8)
    ax_d.axvline(math.sqrt(2.0), color="#7c3aed", linestyle="--", linewidth=1.5)
    ax_d.axvline(1.45, color="#059669", linestyle="-.", linewidth=1.4)

    ax_d.text(5.2, 0.75, r"Unconditional $\omega \geq 1/2$: Zero-RH $\Theta_\omega$ inner ($\forall a \to +\infty$)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1e3a8a", bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#93c5fd", "alpha": 0.94})
    ax_d.text(1.15, 0.25, r"Zero-RH CAP $\leq 1.35$", ha="center", va="center", fontsize=6.9, color="#92400e", rotation=90, bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "edgecolor": "#fcd34d", "alpha": 0.95})
    ax_d.annotate(
        r"Route 2 $K=3$ CAP ($a=1.45$)",
        xy=(1.40, 0.10),
        xytext=(2.40, 0.07),
        ha="left",
        va="center",
        fontsize=7.0,
        color="#4c1d95",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f5f3ff", "edgecolor": "#c4b5fd"},
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.1},
    )
    ax_d.text(6.4, 0.29, "Direction A: GlobalInfiniteHorizon.lean\n" + r"$\mathrm{RiemannZetaZerosOnLine} \Rightarrow$" + "\n" + r"$\forall \omega > 0,\ \forall a \in (0,+\infty),\ \|H_{\omega,a}\| < 1$ & $I \pm H_{\omega,a}$ inv." + "\n" + r"(Resolves Regime II $K_{\min} \to +\infty$ ceiling)", ha="center", va="center", fontsize=7.5, color="#065f46", bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#6ee7b7", "alpha": 0.95})
    ax_d.annotate(
        r"$p=2$ ($\sqrt{2}$)",
        xy=(math.sqrt(2.0), 0.89),
        xytext=(2.30, 0.91),
        ha="left",
        va="center",
        fontsize=7.2,
        color="#6d28d9",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#ddd6fe"},
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.1},
    )

    ax_d.set_xscale("log")
    ax_d.set_xlim(1.0, 20.0)
    ax_d.set_xticks([1.0, 1.41421356, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
    ax_d.set_xticklabels(["1", r"$\sqrt{2}$", "2", "3", "5", "8", "12", r"$20\to\infty$"])
    ax_d.set_ylim(0.0, 1.0)
    ax_d.set_xlabel(r"Truncation radius $a$ (log scale across $a \to +\infty$)")
    ax_d.set_ylabel(r"Critical-strip parameter $\omega > 0$")
    ax_d.set_title(r"(d) Three-Regime Architecture: Zero-RH CAP vs. Post-GRH Closure")
    ax_d.grid(True, which="both", alpha=0.22)

    png_path = FIG_DIR / "fig11_post_grh_infinite_horizon.png"
    pdf_path = FIG_DIR / "fig11_post_grh_infinite_horizon.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    return {
        "innerness_summary": {
            "overall_max_boundary_err": inner_res["overall_max_boundary_err"],
            "overall_max_uhp_norm": inner_res["overall_max_uhp_norm"],
            "overall_max_hadamard_err": inner_res["overall_max_hadamard_err"],
        },
        "pythagorean_tail_w025": tail_25,
        "pythagorean_tail_w075": tail_75,
        "horizon_trajectory": {
            "max_resolved_norm": traj["max_resolved_norm"],
            "min_resolved_gap": traj["min_resolved_gap"],
            "max_asymptotic_saturation_err": traj["max_asymptotic_saturation_err"],
            "vmhwm_mib": traj["vmhwm_mib"],
            "trajectories": traj["trajectories"],
        },
        "three_regimes": regimes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hilbert-Polya publication figures.")
    parser.add_argument(
        "--only-fig10",
        action="store_true",
        help="Generate only Figure 10 (Route 2 multi-channel seesaw) and merge into benchmark_summary.json.",
    )
    parser.add_argument(
        "--only-fig11",
        action="store_true",
        help="Generate only Figure 11 (Direction A post-GRH infinite horizon) and merge into benchmark_summary.json.",
    )
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_MAIN_FIG_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_SUPP_FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    if args.only_fig10:
        fig10_summary = generate_fig10_route2_multichannel_seesaw()
        if SUMMARY_JSON.exists():
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        else:
            summary = {}
        summary["fig10_route2_multichannel_seesaw"] = fig10_summary
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        shutil.copy2(
            FIG_DIR / "fig10_route2_multichannel_seesaw.pdf",
            PAPER_MAIN_FIG_DIR / "fig6_route2_multichannel_seesaw.pdf",
        )
        print(f"\nFigure 10, paper main fig6 PDF, and {SUMMARY_JSON} updated successfully!")
        return

    if args.only_fig11:
        fig11_summary = generate_fig11_post_grh_infinite_horizon()
        if SUMMARY_JSON.exists():
            summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        else:
            summary = {}
        summary["fig11_post_grh_infinite_horizon"] = fig11_summary
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        shutil.copy2(
            FIG_DIR / "fig11_post_grh_infinite_horizon.pdf",
            PAPER_MAIN_FIG_DIR / "fig7_post_grh_infinite_horizon.pdf",
        )
        print(f"\nFigure 11, paper main fig7 PDF, and {SUMMARY_JSON} updated successfully!")
        return

    fig7_summary, battle3_summary = generate_fig7_unconditional_reverse_positivity()
    fig8_summary = generate_fig8_prime_free_emergence_and_conrey_li()
    fig9_summary = generate_fig9_local_nogo_and_emergence_triad()
    fig10_summary = generate_fig10_route2_multichannel_seesaw()
    fig11_summary = generate_fig11_post_grh_infinite_horizon()
    summary = {
        "fig1_resolvent": generate_fig1_resolvent_spectrum(),
        "fig2_phase_berry_keating": generate_fig2_phase_and_berry_keating(),
        "fig3_prime_orbits": generate_fig3_prime_periodic_orbits(),
        "fig4_suzuki_canonical": generate_fig4_suzuki_canonical_system(),
        "fig5_omega_zero_prime_comb": generate_fig5_omega_zero_prime_comb(),
        "fig6_chiral_dirichlet_gue": generate_fig6_chiral_dirichlet_gue(),
        "fig7_unconditional_reverse_positivity": fig7_summary,
        "fig8_prime_free_emergence_and_conrey_li": fig8_summary,
        "fig9_local_nogo_and_emergence_triad": fig9_summary,
        "fig10_route2_multichannel_seesaw": fig10_summary,
        "fig11_post_grh_infinite_horizon": fig11_summary,
        "battle3_open_frontier": battle3_summary,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    main_map = {
        "fig6_chiral_dirichlet_gue_spectrum.pdf": "fig1_chiral_dirichlet_gue_spectrum.pdf",
        "fig4_suzuki_canonical_hamiltonian.pdf": "fig2_suzuki_canonical_hamiltonian.pdf",
        "fig5_omega_zero_von_mangoldt_emergence.pdf": "fig3_omega_zero_von_mangoldt_emergence.pdf",
        "fig7_unconditional_reverse_positivity.pdf": "fig4_unconditional_reverse_positivity.pdf",
        "fig9_local_nogo_and_emergence_triad.pdf": "fig5_local_nogo_and_emergence_triad.pdf",
        "fig10_route2_multichannel_seesaw.pdf": "fig6_route2_multichannel_seesaw.pdf",
        "fig11_post_grh_infinite_horizon.pdf": "fig7_post_grh_infinite_horizon.pdf",
    }
    supp_map = {
        "fig1_euler_halfplane_resolvent_spectrum.pdf": "figS1_euler_halfplane_resolvent_spectrum.pdf",
        "fig2_debranges_phase_and_berry_keating.pdf": "figS2_debranges_phase_and_berry_keating.pdf",
        "fig3_prime_periodic_orbits_trace.pdf": "figS3_prime_periodic_orbits_trace.pdf",
        "fig8_prime_free_emergence_and_conrey_li.pdf": "figS4_prime_free_emergence_and_conrey_li.pdf",
    }
    for src_name, dst_name in main_map.items():
        shutil.copy2(FIG_DIR / src_name, PAPER_MAIN_FIG_DIR / dst_name)
    for src_name, dst_name in supp_map.items():
        shutil.copy2(FIG_DIR / src_name, PAPER_SUPP_FIG_DIR / dst_name)

    print(f"\nAll 11 figures, paper PDFs, and {SUMMARY_JSON} generated successfully!")


if __name__ == "__main__":
    main()
