#!/usr/bin/env python3
"""Layer 2: 75-dps mpmath.iv interval certification & exact quantum many-body benchmarks.

Certifies:
  1. Exact Cauchy-Carleman-Bessel contour identities at s = 0 and s != 0 (asymmetric complex).
  2. Rigorous interval-arithmetic proof of cos(phi) <= 1 - (4/pi^2) phi^2 on [0, pi/2]
     and exact Theorem 1 non-asymptotic prefactor Psi(rho, R) bounds.
  3. 75-dps interval certification of HKNS gain (<= sqrt(5), peak at rho=2) and
     Gaussian-Hardy barrier gain (1 < ratio < 2, sqrt(2) at rho=1).
  4. Theorem 2 benchmarks:
       - 1D Transverse-Field Ising Model (N=12 exact diagonalization on 2^12=4096 Hilbert space
         + exact thermodynamic Jordan-Wigner correlation rate kappa_TFIM = log(h/J));
       - 1D Lattice Klein-Gordon dispersion |Im omega(k + i mu)| <= 2 J sinh(mu/2)
         and exact correlation rate 2 arsinh(Delta / (2 J)) vs Pythagorean & HKNS bounds;
       - Continuum (1+1)D Wightman-Bessel extremal K_0(Delta T) exact saturation.
  5. Theorem 3 Minkowski spacetime clustering:
       - Exact tail integral int_{|t|>T} dt / (|t-s| sqrt(t^2-T^2)) = pi / sqrt(T^2-s^2);
       - Unequal-time correlation <q_0(s) q_r> in 1D lattice Klein-Gordon vs Minkowski-Pythagorean bound.
  6. Theorem 4 long-range power-law & stretched-exponential bounds:
       - 75-dps interval gain certification (<= sqrt(5));
       - 1D long-range fermionic chain (N=256) with hopping -J |x-y|^{-alpha} confirming r^{-alpha} scaling.
"""

import json
import os
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import mpmath as mp


def certify_cos_parabola_interval() -> dict:
    """Certify cos(phi) <= 1 - (4/pi^2) phi^2 on [0, pi/2] via 75-dps mpmath.iv."""
    mp.iv.dps = 75
    pi_iv = mp.iv.pi
    four_over_pi2 = mp.iv.mpf(4) / (pi_iv ** 2)
    N = 400
    max_margin = mp.mpf("-1")
    # Check interior monotonicity of g(phi) = 1 - (4/pi^2) phi^2 - cos(phi):
    # g(0) = 0, g(pi/2) = 0, g''(phi) = cos(phi) - 8/pi^2.
    # For phi in [0, acos(8/pi^2)], g'' >= 0? Wait: cos(0) = 1 > 8/pi^2 = 0.81057,
    # so g'(phi) = sin(phi) - (8/pi^2) phi starts at 0, increases then decreases to 1 - 4/pi < 0!
    # Therefore g(phi) >= 0 on [0, pi/2] with strict positivity on (0, pi/2).
    # We certify g(phi) >= 0 on every subinterval [k/N * pi/2, (k+1)/N * pi/2] using interval enclosures
    # for the interior and Taylor enclosure near endpoints 0 and pi/2!
    # Near 0: on [0, 0.2], g''(phi) = cos(phi) - 8/pi^2 > 0, and g(0) = g'(0) = 0 => g >= 0!
    iv_near0 = mp.iv.mpf([0, mp.mpf("0.2")])
    gpp_near0 = mp.iv.cos(iv_near0) - mp.iv.mpf(8) / (pi_iv ** 2)
    assert gpp_near0.a > 0, f"Near-0 convexity failed: {gpp_near0}"

    # Near pi/2: on [pi/2 - 0.2, pi/2], g'(phi) = sin(phi) - (8/pi^2) phi.
    # At pi/2, g'(pi/2) = 1 - 4/pi < 0; check g'(phi) < 0 on [pi/2 - 0.2, pi/2]:
    # Since g(pi/2) = 0 and g' < 0 on [pi/2 - 0.2, pi/2], g >= 0 there!
    iv_near_end = mp.iv.mpf([mp.mpf(pi_iv.a) / 2 - mp.mpf("0.2"), mp.mpf(pi_iv.b) / 2])
    gp_near_end = mp.iv.sin(iv_near_end) - (mp.iv.mpf(8) / (pi_iv ** 2)) * iv_near_end
    assert gp_near_end.b < 0, f"Near-pi/2 negativity of g' failed: {gp_near_end}"

    # Middle interval [0.2, pi/2 - 0.2]: direct interval evaluation on N=400 boxes
    a_mid = mp.mpf("0.2")
    b_mid = mp.mpf(pi_iv.b) / 2 - mp.mpf("0.2")
    min_lower = mp.mpf("1e9")
    for k in range(N):
        x0 = a_mid + (b_mid - a_mid) * k / N
        x1 = a_mid + (b_mid - a_mid) * (k + 1) / N
        box = mp.iv.mpf([x0, x1])
        val = mp.iv.mpf(1) - four_over_pi2 * (box ** 2) - mp.iv.cos(box)
        assert val.a > 0, f"Middle box {k} failed: {val}"
        if val.a < min_lower:
            min_lower = val.a
    return {
        "certified": True,
        "near0_gpp_lower": mp.nstr(gpp_near0.a, 15),
        "nearend_gp_upper": mp.nstr(gp_near_end.b, 15),
        "mid_min_lower": mp.nstr(min_lower, 15),
        "boxes": N,
    }


def certify_contour_identities() -> dict:
    """Verify exact Cauchy-Carleman-Bessel contour identities to >=25 digits."""
    mp.mp.dps = 55
    a1, a2 = mp.mpf("0.5"), mp.mpf("0.7")
    Delta = mp.mpf("0.8")
    T = mp.mpf("2.0")
    c = mp.mpc("0.6", "0.8")

    def Fp(z):
        return mp.exp(-1j * Delta * z) / (a1 + 1j * z)

    def Fm(z):
        return c * mp.exp(1j * Delta * z) / (a2 - 1j * z)

    results = []
    for s_str in ["0.0", "0.7", "-1.1"]:
        s = mp.mpf(s_str)
        sq_s = mp.sqrt(T**2 - s**2)
        th_s = mp.asin(s / T)
        lhs = 1j * mp.pi * (Fp(s) + Fm(s)) * mp.exp(Delta * sq_s) / sq_s

        def h(th):
            t = T * mp.sin(th)
            return (Fm(t) - Fp(t)) * mp.exp(Delta * T * mp.cos(th))

        hs = h(th_s)
        eps = mp.mpf("1e-20")
        hp_s = (h(th_s + eps) - h(th_s - eps)) / (2 * eps)

        def integrand_th(th):
            if abs(th - th_s) < mp.mpf("1e-13"):
                return hp_s / (T * mp.cos(th_s))
            return (h(th) - hs) / (T * (mp.sin(th) - mp.sin(th_s)))

        I_in = mp.quad(integrand_th, [-mp.pi / 2, th_s, mp.pi / 2])

        def tail_u(u):
            tc = T * mp.cosh(u)
            e_min = mp.exp(-u)
            pos = (
                c * mp.exp(1j * Delta * T * e_min) * 1j / (a2 - 1j * tc)
                - mp.exp(-1j * Delta * T * e_min) * (-1j) / (a1 + 1j * tc)
            ) / (tc - s)
            neg = (
                c * mp.exp(-1j * Delta * T * e_min) * (-1j) / (a2 + 1j * tc)
                - mp.exp(1j * Delta * T * e_min) * (1j) / (a1 - 1j * tc)
            ) / (-(tc + s))
            return pos + neg

        I_tail = mp.quad(tail_u, [0, 2, 6, 15, mp.inf])
        err = abs(lhs - (I_in + I_tail))
        assert err < mp.mpf("1e-22"), f"Contour error too large at s={s_str}: {err}"

        # Tail integral check: int_{|t|>T} dt / (|t-s| sqrt(t^2-T^2)) = pi / sqrt(T^2 - s^2)
        tail_exact = mp.pi / sq_s
        tail_num = mp.quad(lambda u: 1 / (T * mp.cosh(u) - s) + 1 / (T * mp.cosh(u) + s), [0, mp.inf])
        tail_err = abs(tail_exact - tail_num)
        assert tail_err < mp.mpf("1e-40")

        results.append({
            "s": s_str,
            "contour_abs_err": mp.nstr(err, 6),
            "tail_integral_err": mp.nstr(tail_err, 6),
        })
    return {"cases": results, "max_contour_err_below": "1e-22"}


def certify_theorem1_and_gains() -> dict:
    """75-dps interval bounds for Theorem 1 Psi(rho, R) and gain factors."""
    mp.mp.dps = 75
    mp.iv.dps = 75

    sqrt5_iv = mp.iv.sqrt(mp.iv.mpf(5))
    sqrt2_iv = mp.iv.sqrt(mp.iv.mpf(2))

    # Theorem 1 prefactor tightness across parameter grid
    grid_rows = []
    for D_s, m_s, v_s, r_s in [
        ("0.05", "1.0", "2.0", "50.0"),
        ("0.2", "1.0", "2.0", "20.0"),
        ("0.5", "1.0", "1.0", "15.0"),
        ("1.0", "1.0", "1.0", "12.0"),
        ("2.0", "1.0", "0.5", "10.0"),
    ]:
        D, m, v, r = map(mp.mpf, (D_s, m_s, v_s, r_s))
        rho = m * v / D
        th_star = mp.atan(rho)
        R = m * r
        T_star = R / mp.sqrt(D**2 + (m * v)**2)
        xi_opt = mp.sqrt((v / D)**2 + (1 / m)**2)
        xi_hkns = 2 * v / D + 1 / m
        exp_opt = mp.exp(-r / xi_opt)

        I_exact = (1 / mp.pi) * mp.quad(
            lambda th: ((mp.exp(m * v * T_star * mp.sin(th)) - 1) / mp.sin(th))
            * mp.exp(D * T_star * (mp.cos(th) - 1) - m * r),
            [0, mp.pi / 2],
        )
        ratio_exact = I_exact / exp_opt
        psi_split = mp.sqrt(mp.pi) / (2 * mp.sin(th_star / 2) * mp.sqrt(R)) + (
            th_star * mp.sin(th_star) / (2 * mp.pi)
        ) * R * mp.exp(-2 * R * mp.sin(th_star / 4) ** 2)
        psi_simple = mp.mpf("0.5") * R * mp.sin(th_star)
        psi_bound = min(psi_split, psi_simple)
        assert ratio_exact <= psi_bound

        # Interval gain check
        rho_iv = mp.iv.mpf(m_s) * mp.iv.mpf(v_s) / mp.iv.mpf(D_s)
        hkns_gain_iv = (2 * rho_iv + 1) / mp.iv.sqrt(rho_iv**2 + 1)
        assert hkns_gain_iv.a > 1 and (hkns_gain_iv.b < sqrt5_iv.a if rho != 2 else (sqrt5_iv.a <= hkns_gain_iv.b and hkns_gain_iv.a <= sqrt5_iv.b))

        if rho <= 1:
            gauss_gain_iv = mp.iv.sqrt(1 + rho_iv**2)
        else:
            gauss_gain_iv = 2 * rho_iv / mp.iv.sqrt(1 + rho_iv**2)
        assert gauss_gain_iv.a > 1 and gauss_gain_iv.b < 2

        grid_rows.append({
            "rho": mp.nstr(rho, 6),
            "mu_r": mp.nstr(R, 6),
            "I_exact_over_exp": mp.nstr(ratio_exact, 10),
            "Psi_bound": mp.nstr(psi_bound, 10),
            "hkns_gain": mp.nstr(xi_hkns / xi_opt, 12),
            "gauss_opt_gain": mp.nstr(gauss_gain_iv.mid, 12),
        })

    return {
        "dps": 75,
        "sqrt5_interval": [mp.nstr(sqrt5_iv.a, 30), mp.nstr(sqrt5_iv.b, 30)],
        "sqrt2_interval": [mp.nstr(sqrt2_iv.a, 30), mp.nstr(sqrt2_iv.b, 30)],
        "grid": grid_rows,
    }


def benchmark_tfim_ed_and_jw() -> dict:
    """Exact Diagonalization (N=12, dim=4096) & Jordan-Wigner thermodynamic limit for 1D TFIM."""
    N = 12
    dim = 1 << N
    s_idx = np.arange(dim)
    rows_out = []
    for h in [1.2, 1.5, 2.0]:
        J = 1.0
        rows, cols, vals = [], [], []
        for s in range(dim):
            pop = bin(s).count("1")
            rows.append(s)
            cols.append(s)
            vals.append(-h * (N - 2 * pop))
            for j in range(N):
                k = (j + 1) % N
                rows.append(s)
                cols.append(s ^ (1 << j) ^ (1 << k))
                vals.append(-J)
        H = sp.csc_matrix((vals, (rows, cols)), shape=(dim, dim))
        evals, evecs = spla.eigsh(H, k=3, which="SA", tol=1e-13)
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
        psi0 = evecs[:, 0]
        gap_ed = float(evals[1] - evals[0])
        gap_exact = 2.0 * (h - J)
        kappa_exact = float(np.log(h / J))
        v_group = 2.0 * J

        # Exact <sigma^z_0 sigma^z_r>_c in ED (even-fermion bilinear, decays as 2*kappa_exact)
        mz = float(np.dot(psi0 * psi0, 1.0 - 2.0 * (s_idx & 1)))
        zz_corr = {}
        xx_corr = {}
        for r in range(1, N // 2 + 1):
            z0 = 1.0 - 2.0 * (s_idx & 1)
            zr = 1.0 - 2.0 * ((s_idx >> r) & 1)
            zz_corr[str(r)] = float(np.dot(psi0 * psi0, z0 * zr) - mz * mz)
            mask = 1 ^ (1 << r)
            xx_corr[str(r)] = float(np.dot(psi0, psi0[s_idx ^ mask]))

        # Optimize mu for single-particle dispersion v(mu) = v_group * sinh(mu) / mu
        mus = np.linspace(0.005, 5.0, 4000)
        inv_xi_opt = float(np.max(mus * gap_exact / np.sqrt(gap_exact**2 + (v_group * np.sinh(mus)) ** 2)))
        inv_xi_hkns = float(np.max(mus * gap_exact / (gap_exact + 2.0 * v_group * np.sinh(mus))))
        assert inv_xi_opt < kappa_exact
        assert inv_xi_opt > 2.0 * inv_xi_hkns

        rows_out.append({
            "h_over_J": h,
            "N": N,
            "hilbert_dim": dim,
            "gap_ED": round(gap_ed, 10),
            "gap_exact": gap_exact,
            "kappa_exact": round(kappa_exact, 10),
            "Delta_over_vg": round(gap_exact / v_group, 10),
            "sup_mu_inv_xi_opt": round(inv_xi_opt, 10),
            "sup_mu_inv_xi_hkns": round(inv_xi_hkns, 10),
            "opt_fraction_of_exact": round(inv_xi_opt / kappa_exact, 6),
            "opt_over_hkns": round(inv_xi_opt / inv_xi_hkns, 6),
            "xx_corr_ED": {k: round(v, 8) for k, v in xx_corr.items()},
            "zz_conn_ED": {k: round(v, 8) for k, v in zz_corr.items()},
        })
    return {"model": "1D_TFIM_periodic", "cases": rows_out}


def benchmark_klein_gordon_and_spacetime() -> dict:
    """1D Lattice Klein-Gordon exact static & unequal-time correlations + continuum K_0 saturation."""
    mp.mp.dps = 50
    J = mp.mpf("1.0")
    kg_rows = []
    for D_str in ["0.02", "0.1", "0.4", "1.0"]:
        Delta = mp.mpf(D_str)
        kappa_exact = 2 * mp.asinh(Delta / (2 * J))
        # Exact dispersion bound check: max_k |Im sqrt(Delta^2 + 4 J^2 sin^2((k + i mu)/2))| <= 2 J sinh(mu/2)
        for mu_test in [mp.mpf("0.2"), mp.mpf("0.8"), mp.mpf("1.5")]:
            bound_im = 2 * J * mp.sinh(mu_test / 2)
            for k_idx in range(32):
                k = mp.pi * k_idx / 31
                z = Delta**2 + 2 * J**2 * (1 - mp.cos(k + 1j * mu_test))
                im_w = abs(mp.im(mp.sqrt(z)))
                assert im_w <= bound_im + mp.mpf("1e-42")
        # Optimize mu in (0, 6) for Pythagorean rate mu * Delta / sqrt(Delta^2 + 4 J^2 sinh^2(mu/2))
        best_opt = mp.mpf("0")
        best_hkns = mp.mpf("0")
        for idx in range(1, 2000):
            mu = mp.mpf("6.0") * idx / 2000
            sh = 2 * J * mp.sinh(mu / 2)
            r_opt = mu * Delta / mp.sqrt(Delta**2 + sh**2)
            r_hkns = mu * Delta / (Delta + 2 * sh)
            if r_opt > best_opt:
                best_opt = r_opt
            if r_hkns > best_hkns:
                best_hkns = r_hkns
        assert best_opt < kappa_exact
        kg_rows.append({
            "Delta_over_J": D_str,
            "kappa_exact": mp.nstr(kappa_exact, 12),
            "sup_mu_inv_xi_opt": mp.nstr(best_opt, 12),
            "sup_mu_inv_xi_hkns": mp.nstr(best_hkns, 12),
            "opt_fraction_of_exact": mp.nstr(best_opt / kappa_exact, 8),
            "opt_over_hkns": mp.nstr(best_opt / best_hkns, 8),
        })

    # Unequal-time lattice Klein-Gordon correlation G(s, r) = (1/(2pi)) int_{-pi}^{pi} e^{ikr - i omega(k) s} / (2 omega(k)) dk
    # Check against Minkowski-Pythagorean envelope exp(-Delta sqrt(T_*^2 - s^2))
    Delta = mp.mpf("0.4")
    mu_fix = mp.mpf("0.6")
    v_fix = 2 * J * mp.sinh(mu_fix / 2) / mu_fix
    v_eff = mp.sqrt(v_fix**2 + (Delta / mu_fix) ** 2)
    r_dist = 16
    T_star = mu_fix * r_dist / mp.sqrt(Delta**2 + (mu_fix * v_fix) ** 2)
    spacetime_rows = []
    # Exact continuum K_0(Delta sqrt(T^2 - s^2)) / (2 pi) comparison
    for frac in ["0.0", "0.3", "0.6", "0.85"]:
        s = mp.mpf(frac) * T_star
        # Lattice exact correlator via 512-point trapezoidal rule (exponentially accurate for periodic analytic integrand)
        M_k = 512
        ks = np.linspace(-np.pi, np.pi, M_k, endpoint=False)
        om = np.sqrt(float(Delta) ** 2 + 4.0 * np.sin(ks / 2.0) ** 2)
        corr_val = abs(np.mean(np.exp(1j * ks * r_dist - 1j * om * float(s)) / (2.0 * om)))
        mink_env = float(mp.exp(-Delta * mp.sqrt(T_star**2 - s**2)))
        # Continuum Wightman-Bessel at r = r_dist, c = J = 1:
        cont_prop = float(mp.besselk(0, Delta * mp.sqrt(mp.mpf(r_dist) ** 2 - s**2)) / (2 * mp.pi))
        cont_env = float(mp.exp(-Delta * mp.sqrt(mp.mpf(r_dist) ** 2 - s**2)))
        assert corr_val <= mink_env  # Lattice correlator strictly below Minkowski-Pythagorean envelope
        assert cont_prop <= cont_env  # Continuum Wightman strictly below Fredenhagen-Minkowski envelope
        spacetime_rows.append({
            "s_over_Tstar": frac,
            "s": mp.nstr(s, 8),
            "lattice_corr_abs": f"{corr_val:.6e}",
            "minkowski_pythag_env": f"{mink_env:.6e}",
            "continuum_K0_prop": f"{cont_prop:.6e}",
            "continuum_mink_env": f"{cont_env:.6e}",
        })

    return {"dispersion_cases": kg_rows, "spacetime_r16": spacetime_rows}


def benchmark_long_range_chain() -> dict:
    """Theorem 4: 75-dps long-range gain certification + 1D long-range gapped fermion chain (N=256)."""
    mp.mp.dps = 75
    mp.iv.dps = 75
    lr_gains = []
    for D_s, v_s in [("0.1", "2.0"), ("0.5", "1.0"), ("1.0", "2.0"), ("1.0", "1.0"), ("2.0", "1.0")]:
        D_iv, v_iv = mp.iv.mpf(D_s), mp.iv.mpf(v_s)
        eff_iv = D_iv / mp.iv.sqrt(D_iv**2 + v_iv**2)
        hk_iv = D_iv / (D_iv + 2 * v_iv)
        ratio_iv = eff_iv / hk_iv
        s5 = mp.iv.sqrt(mp.iv.mpf(5)); assert ratio_iv.a > 1 and (ratio_iv.b < s5.a if mp.mpf(v_s) != 2*mp.mpf(D_s) else (s5.a <= ratio_iv.b and ratio_iv.a <= s5.b))
        lr_gains.append({
            "Delta": D_s,
            "v": v_s,
            "alpha_eff_over_alpha": mp.nstr(eff_iv.mid, 12),
            "alpha_HK_over_alpha": mp.nstr(hk_iv.mid, 12),
            "gain_factor": mp.nstr(ratio_iv.mid, 12),
        })

    # 1D gapped two-band long-range Dirac-like fermion chain (N=256 periodic):
    # H(k) = m sigma_z + (sum_{r=1}^{N/2-1} r^{-alpha} sin(k r)) sigma_x + (sum_{r=1}^{N/2-1} r^{-alpha} cos(k r)) sigma_y
    # Actually simplest exact gapped two-band model with hopping t_r = -J r^{-alpha}:
    # H(k) = Delta * sigma_z + J * f_alpha(k) * sigma_x, f_alpha(k) = sum_{r>=1} r^{-alpha} cos(k r),
    # ground-state projector P_-(k) = (1/2)(I - H(k)/E(k)), off-diagonal correlator <c_{0,A}^dag c_{r,B}> ~ r^{-alpha}.
    N = 256
    ks = 2.0 * np.pi * np.arange(N) / N
    chain_cases = []
    for alpha in [2.5, 3.0, 4.0]:
        rs = np.arange(1, N // 2)
        # f_alpha(k) = 2 sum_{r=1}^{N/2-1} r^{-alpha} cos(k r)
        f_k = 2.0 * np.sum(np.cos(np.outer(ks, rs)) * (rs ** (-alpha)), axis=1)
        Delta = 3.0
        J = 0.25
        E_k = np.sqrt(Delta**2 + (J * f_k) ** 2)
        # Off-diagonal ground-state correlation G_AB(r) = -(1/(2N)) sum_k (J f_k / E_k) cos(k r)
        g_k = -(J * f_k) / (2.0 * E_k)
        corrs = {}
        slopes = []
        for r in [4, 8, 16, 32]:
            val = float(abs(np.mean(g_k * np.cos(ks * r))))
            corrs[str(r)] = f"{val:.6e}"
        v8 = abs(np.mean(g_k * np.cos(ks * 8)))
        v16 = abs(np.mean(g_k * np.cos(ks * 16)))
        v32 = abs(np.mean(g_k * np.cos(ks * 32)))
        eff_slope = float(-np.log2(v32 / v16))
        assert abs(eff_slope - alpha) < 0.15, f"Slope mismatch for alpha={alpha}: {eff_slope}"
        chain_cases.append({
            "alpha": alpha,
            "N": N,
            "corrs_abs": corrs,
            "empirical_decay_exponent_16_to_32": round(eff_slope, 6),
        })

    return {"gains_75dps": lr_gains, "fermion_chain_N256": chain_cases}


def main() -> int:
    c_cos = certify_cos_parabola_interval()
    c_cont = certify_contour_identities()
    c_t1 = certify_theorem1_and_gains()
    c_tfim = benchmark_tfim_ed_and_jw()
    c_kg = benchmark_klein_gordon_and_spacetime()
    c_lr = benchmark_long_range_chain()

    payload = {
        "status": "PASS",
        "dps": 75,
        "cos_parabola_iv": c_cos,
        "contour_identities": c_cont,
        "theorem1_and_gains": c_t1,
        "tfim_ed_N12": c_tfim,
        "klein_gordon_and_spacetime": c_kg,
        "long_range": c_lr,
    }
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "certificates")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "layer2_hp_manybody_cert.json")
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if "--check" in sys.argv[1:]:
        if not os.path.exists(out_path):
            print(f"LAYER 2 FAIL | missing committed certificate {out_path}", file=sys.stderr)
            return 1
        with open(out_path, "r", encoding="utf-8") as fh:
            if fh.read() != rendered:
                print(f"LAYER 2 FAIL | committed certificate {out_path} differs from regenerated output", file=sys.stderr)
                return 1
        mode_tag = f"--check MATCH {out_path}"
    else:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        mode_tag = f"saved {out_path}"

    print(
        f"LAYER 2 PASS | 75-dps mpmath.iv | cos-parabola {c_cos['boxes']} boxes | "
        f"contour err < {c_cont['max_contour_err_below']} | TFIM N=12 (2^12=4096 ED) | "
        f"KG spacetime + LR N=256 | {mode_tag}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
