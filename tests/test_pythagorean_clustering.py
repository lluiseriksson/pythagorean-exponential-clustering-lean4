"""Layer 4: Deterministic symbolic, adversarial, interval, and many-body pytest suite."""

import json
import os
import subprocess
import sys
import mpmath as mp
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_layer1_zero_float_ast_and_certs():
    script = os.path.join(REPO_ROOT, "src", "verify_zero_float.py")
    proc = subprocess.run([sys.executable, script, "--check"], capture_output=True, text=True, check=True)
    assert "LAYER 1 PASS | AST=(0, 0, 0)" in proc.stdout
    with open(os.path.join(REPO_ROOT, "certificates", "layer1_zero_float_cert.json"), encoding="utf-8") as fh:
        cert = json.load(fh)
    assert cert["status"] == "PASS"
    assert cert["ast_audit"] == [0, 0, 0]
    assert cert["symbolic_identities_verified"] == 8


def test_layer2_hp_interval_and_manybody_certs():
    script = os.path.join(REPO_ROOT, "src", "hp_certify.py")
    proc = subprocess.run([sys.executable, script, "--check"], capture_output=True, text=True, check=True)
    assert "LAYER 2 PASS | 75-dps mpmath.iv" in proc.stdout
    with open(os.path.join(REPO_ROOT, "certificates", "layer2_hp_manybody_cert.json"), encoding="utf-8") as fh:
        cert = json.load(fh)
    assert cert["status"] == "PASS"
    assert cert["dps"] == 75
    assert cert["cos_parabola_iv"]["certified"] is True
    for case in cert["contour_identities"]["cases"]:
        assert float(case["contour_abs_err"]) < 1e-22
        assert float(case["tail_integral_err"]) < 1e-40


def test_adversarial_gaussian_hardy_barrier_grid():
    """Adversarial grid test over (alpha, T) confirming no Gaussian filter can beat E_Gauss*."""
    Delta, mu, v, r = 0.4, 1.0, 2.0, 25.0
    rho = mu * v / Delta  # 5.0 > 1
    e_gauss_star = (Delta / (2.0 * v)) * r
    e_ccb_star = (mu * r) / np.sqrt(1.0 + rho**2)
    assert e_ccb_star > np.sqrt(2.0) * e_gauss_star
    assert e_ccb_star < 2.0 * e_gauss_star

    alphas = np.geomspace(1e-4, 10.0, 200)
    Ts = np.linspace(0.5, 40.0, 200)
    best = 0.0
    for a in alphas:
        for T in Ts:
            e1 = Delta**2 / (4.0 * a)
            e2 = a * T**2
            t0 = min(T, mu * v / (2.0 * a))
            e3 = mu * r - (mu * v * t0 - a * t0**2)
            val = min(e1, e2, e3)
            if val > best:
                best = val
    assert best <= e_gauss_star * (1.0 + 1e-9)
    assert abs(best - e_gauss_star) / e_gauss_star < 0.02


def test_adversarial_small_rho_gaussian_barrier():
    """Verify exact small-rho (rho <= 1) optimal Gaussian exponent mu*r/(1+rho^2) < mu*r/sqrt(1+rho^2)."""
    Delta, mu, v, r = 2.0, 1.0, 1.0, 20.0
    rho = mu * v / Delta  # 0.5 <= 1
    e_gauss_star = (mu * r) / (1.0 + rho**2)
    e_ccb_star = (mu * r) / np.sqrt(1.0 + rho**2)
    assert abs(e_ccb_star / e_gauss_star - np.sqrt(1.0 + rho**2)) < 1e-12

    alphas = np.geomspace(1e-3, 10.0, 250)
    Ts = np.linspace(0.5, 30.0, 250)
    best = 0.0
    for a in alphas:
        for T in Ts:
            e1 = Delta**2 / (4.0 * a)
            e2 = a * T**2
            t0 = min(T, mu * v / (2.0 * a))
            e3 = mu * r - (mu * v * t0 - a * t0**2)
            val = min(e1, e2, e3)
            if val > best:
                best = val
    assert best <= e_gauss_star * (1.0 + 1e-9)


def test_degenerate_ground_space_c0_exact_cancellation():
    """Verify P.V. int_{-T}^T c0 * exp(Delta sqrt(T^2-t^2)) / (t sqrt(T^2-t^2)) dt = 0 identically."""
    mp.mp.dps = 50
    T, Delta, c0 = mp.mpf("2.3"), mp.mpf("0.9"), mp.mpc("1.7", "-0.4")
    for eps in [mp.mpf("0.5"), mp.mpf("0.1"), mp.mpf("0.01")]:
        left = mp.quad(lambda t: c0 * mp.exp(Delta * mp.sqrt(T**2 - t**2)) / (t * mp.sqrt(T**2 - t**2)), [-T, -eps])
        right = mp.quad(lambda t: c0 * mp.exp(Delta * mp.sqrt(T**2 - t**2)) / (t * mp.sqrt(T**2 - t**2)), [eps, T])
        assert abs(left + right) < mp.mpf("1e-44")


def test_finite_hilbert_transform_chebyshev_vanishing():
    """Verify P.V. int_{-T}^T dt / ((t - s) sqrt(T^2 - t^2)) = 0 for s in (-T, T)."""
    mp.mp.dps = 45
    T = mp.mpf("2.5")
    for s_str in ["-1.7", "0.0", "0.9", "2.1"]:
        s = mp.mpf(s_str)
        eps = mp.mpf("1e-9")
        val = mp.quad(lambda t: 1 / ((t - s) * mp.sqrt(T**2 - t**2)), [-T, s - eps]) + mp.quad(
            lambda t: 1 / ((t - s) * mp.sqrt(T**2 - t**2)), [s + eps, T]
        )
        assert abs(val) < mp.mpf("1e-7")


def test_long_range_linear_cone_bound():
    """Verify Theorem 4(b) integral bound for algebraic Lieb-Robinson tail |t|^gamma / r^alpha."""
    mp.mp.dps = 50
    Delta = mp.mpf("0.5")
    for gamma in [mp.mpf("1.0"), mp.mpf("2.0"), mp.mpf("3.0")]:
        T = mp.mpf("12.0")
        exact_I = mp.quad(
            lambda th: (mp.sin(th) ** (gamma - 1)) * mp.exp(-Delta * T * (1 - mp.cos(th))),
            [0, mp.pi / 2],
        )
        upper_I = mp.mpf("0.5") * mp.gamma(gamma / 2) * ((mp.pi**2 / (4 * Delta * T)) ** (gamma / 2))
        assert exact_I <= upper_I


def test_quasi_degenerate_band_width_error_bound():
    """Verify Corollary 1.1 error term for quasi-degenerate spectral band of width W > 0."""
    mp.mp.dps = 50
    Delta, T = mp.mpf("0.7"), mp.mpf("15.0")
    exact_factor = (2 / mp.pi) * T * mp.quad(lambda th: mp.exp(-Delta * T * (1 - mp.cos(th))), [0, mp.pi / 2])
    upper_factor = (mp.sqrt(mp.pi) / 2) * mp.sqrt(T / Delta)
    assert exact_factor <= upper_factor
