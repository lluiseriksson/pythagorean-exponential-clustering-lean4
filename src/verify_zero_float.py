#!/usr/bin/env python3
"""Layer 1: Zero-float exact symbolic and rational certification (AST=(0,0,0)).

Audits its own AST to verify zero floating-point literals, zero float() casts,
and zero numeric-float module imports, then certifies all algebraic identities,
optimal time balances, sharp gain constants, piecewise Gaussian-Hardy barrier
identities (including the golden-ratio peak gain over HKNS), Minkowski spacetime
identities, and TFIM dispersion velocity using exact SymPy / rational arithmetic.

CLI:
  python src/verify_zero_float.py          # regenerate certificates/layer1_zero_float_cert.json
  python src/verify_zero_float.py --check  # verify exact bit-for-bit match against committed JSON
"""

import ast
import json
import os
import sys
from fractions import Fraction
import sympy as sp


FORBIDDEN_IMPORTS = {"numpy", "scipy", "mpmath", "math", "cmath", "decimal"}


def require(cond: bool, msg: str = "") -> None:
    if not cond:
        raise RuntimeError(f"Certification assertion failed: {msg}")


def audit_zero_float_ast(filepath: str) -> tuple[int, int, int]:
    with open(filepath, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=filepath)
    float_literals = 0
    float_calls = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id == "float":
                float_calls += 1
            elif isinstance(fn, ast.Attribute) and fn.attr in {"evalf", "N"}:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                bad_imports += 1
    return (float_literals, float_calls, bad_imports)


def run_certifications() -> dict:
    # 1. Exact Carleman cut-plane square-root identity (Lemma 2.1(i))
    u, T, t, tau = sp.symbols("u T t tau", real=True)
    v_tilde = -t * tau / u
    re_eq = sp.simplify(u**2 - v_tilde**2 - (T**2 - t**2 + tau**2))
    carleman_poly = sp.simplify(sp.expand(u**2 * re_eq))
    target_poly = sp.simplify(sp.expand((u**2 - tau**2) * (u**2 + t**2) - T**2 * u**2))
    require(sp.simplify(carleman_poly - target_poly) == 0, "Carleman identity")

    # 2. Theorem 1.1: Pythagorean correlation length & optimal time T*
    Delta, mu, vel, r = sp.symbols("Delta mu v r", positive=True)
    T_star = mu * r / sp.sqrt(Delta**2 + (mu * vel)**2)
    xi_opt = sp.sqrt((vel / Delta)**2 + (1 / mu)**2)
    require(sp.simplify(Delta * T_star - r / xi_opt) == 0, "Delta T* = r / xi_opt")
    require(sp.simplify(T_star * sp.sqrt(Delta**2 + (mu * vel)**2) - mu * r) == 0, "T* balance")

    # 3. Exact gain over HKNS: (2*rho + 1) / sqrt(rho^2 + 1) <= sqrt(5), equality iff rho = 2
    x = sp.symbols("x", positive=True)
    gain_sq_defect = sp.simplify(5 * (x**2 + 1) - (2 * x + 1)**2)
    require(sp.simplify(gain_sq_defect - (x - 2)**2) == 0, "sqrt(5) gain defect")
    d_gain = sp.diff((2 * x + 1)**2 / (x**2 + 1), x)
    require(sp.solve(sp.Eq(d_gain, 0), x) == [2], "unique peak at rho = 2")

    # 4. Theorem 1.3(i): Exact piecewise Gaussian-Hardy barrier identities & golden-ratio HKNS peak
    alpha_p, T_p, x_sub = sp.symbols("alpha_p T_p x_sub", positive=True)
    rho_sym = mu * vel / Delta
    E1 = Delta**2 / (4 * alpha_p)
    E2 = alpha_p * T_p**2
    # Hardy product obstruction: E1 * E2 = (Delta * T_p / 2)^2
    require(sp.simplify(E1 * E2 - (Delta * T_p / 2)**2) == 0, "Hardy product E1*E2")
    # Case 1 (rho > 1) attainment at T = r/v, alpha = Delta*v/(2*r):
    a_large = Delta * vel / (2 * r)
    T_large = r / vel
    require(sp.simplify(E1.subs(alpha_p, a_large) - Delta * r / (2 * vel)) == 0, "Case 1 E1")
    require(sp.simplify(E2.subs({alpha_p: a_large, T_p: T_large}) - Delta * r / (2 * vel)) == 0, "Case 1 E2")
    require(sp.simplify((mu * r - mu * vel * T_large + a_large * T_large**2) - Delta * r / (2 * vel)) == 0, "Case 1 E3")
    # Case 2 (rho <= 1), subcase T >= t0: rho^2 * E1 + (mu*r - (mu*v)^2/(4*alpha)) = mu*r
    E3_int = mu * r - (mu * vel)**2 / (4 * alpha_p)
    require(sp.simplify(rho_sym**2 * E1 + E3_int - mu * r) == 0, "Case 2a linear elimination")
    # Case 2 (rho <= 1), subcase T < t0 (x = 2*alpha*T/(mu*v) in (0,1)): ((2-x)/x)*E2 + E3 = mu*r
    E2_x = (x_sub / 2) * mu * vel * T_p
    E3_x = mu * r - (1 - x_sub / 2) * mu * vel * T_p
    require(sp.simplify(((2 - x_sub) / x_sub) * E2_x + E3_x - mu * r) == 0, "Case 2b linear elimination")
    # Case 2 attainment at alpha = (Delta^2+(mu*v)^2)/(4*mu*r), T = Delta/(2*alpha):
    a_small = (Delta**2 + (mu * vel)**2) / (4 * mu * r)
    T_small = Delta / (2 * a_small)
    require(sp.simplify(E1.subs(alpha_p, a_small) - mu * r / (1 + rho_sym**2)) == 0, "Case 2 E1")
    require(sp.simplify(E2.subs({alpha_p: a_small, T_p: T_small}) - mu * r / (1 + rho_sym**2)) == 0, "Case 2 E2")
    require(sp.simplify(E3_int.subs(alpha_p, a_small) - mu * r / (1 + rho_sym**2)) == 0, "Case 2 E3")
    # Continuity and limits of E_CCB* / E_Gauss*:
    require(sp.simplify(sp.sqrt(1 + sp.Integer(1)**2) - 2 / sp.sqrt(2)) == 0, "Ratio continuity at rho=1")
    require(sp.limit(2 * x / sp.sqrt(1 + x**2), x, sp.oo) == 2, "Ratio limit 2 as rho -> oo")
    # Exact golden-ratio peak of HKNS / Optimal Gaussian on (0, 1]: f(x) = (2x + 1)/(1 + x^2)
    f_hkns_gauss = (2 * x + 1) / (1 + x**2)
    df_hkns_gauss = sp.simplify(sp.diff(f_hkns_gauss, x))
    phi = (1 + sp.sqrt(5)) / 2
    rho_gold = (sp.sqrt(5) - 1) / 2
    require(sp.simplify(df_hkns_gauss.subs(x, rho_gold)) == 0, "Golden ratio critical point")
    require(sp.simplify(f_hkns_gauss.subs(x, rho_gold) - phi) == 0, "Golden ratio peak value")
    # Algebraic nonnegativity certificate: phi*(1+x^2) - (2x+1) = phi*(x - rho_gold)^2 >= 0!
    require(sp.simplify(phi * (1 + x**2) - (2 * x + 1) - phi * (x - rho_gold)**2) == 0, "Golden ratio global max")

    # 5. Theorem 1.4: Minkowski spacetime exponent identity & exact tail antiderivative (Lemma 2.2)
    s = sp.symbols("s", real=True)
    v_eff = sp.sqrt(vel**2 + (Delta / mu)**2)
    lhs_mink = Delta**2 * (T_star**2 - s**2)
    rhs_mink = (Delta / v_eff)**2 * (r**2 - v_eff**2 * s**2)
    require(sp.simplify(lhs_mink - rhs_mink) == 0, "Minkowski identity")

    tt = sp.symbols("tt", positive=True)
    yy = sp.symbols("yy", real=True)
    sqy = sp.sqrt(1 - yy**2)
    sqt = sp.sqrt(tt**2 - 1)
    anti = sp.atan((tt * yy - 1) / (sqy * sqt)) / sqy
    deriv = sp.simplify(sp.diff(anti, tt))
    expected_integrand = 1 / ((tt - yy) * sqt)
    require(sp.simplify(deriv - expected_integrand) == 0, "Tail antiderivative sign")

    # 6. Theorem 1.5: Long-range Pythagorean exponent & gain
    alpha = sp.symbols("alpha", positive=True)
    alpha_eff = Delta / sp.sqrt(Delta**2 + vel**2) * alpha
    alpha_hk = Delta / (Delta + 2 * vel) * alpha
    lr_gain_sq_defect = sp.simplify(5 * (Delta**2 + vel**2) - (Delta + 2 * vel)**2)
    require(sp.simplify(lr_gain_sq_defect - (vel - 2 * Delta)**2) == 0, "Long-range sqrt(5) defect")
    require(sp.simplify((alpha_eff / alpha_hk)**2 - (Delta + 2 * vel)**2 / (Delta**2 + vel**2)) == 0, "LR gain ratio")

    # 7. Theorem 1.3(iii): Exact TFIM group velocity max_k |eps'(k)| = 2 J & BdG Im-part norm
    J, h, c = sp.symbols("J h c", positive=True)
    vp_sq = 4 * h**2 * J**2 * (1 - c**2) / (h**2 + J**2 - 2 * h * J * c)
    d_vp = sp.simplify(sp.diff(vp_sq, c))
    require(sp.simplify(d_vp.subs(c, J / h)) == 0, "TFIM group velocity critical point")
    require(sp.simplify(vp_sq.subs(c, J / h) - 4 * J**2) == 0, "TFIM v_g^2 = 4 J^2")
    # BdG matrix anti-Hermitian part at k + i*mu:
    # Im(h_BdG(k+i*mu)) = 2*J*sinh(mu)*(sin(k)*sigma_z + cos(k)*sigma_y) has squared eigenvalues (2*J*sinh(mu))^2*(sin^2 k + cos^2 k) = (2*J*sinh(mu))^2
    k_sym = sp.symbols("k_sym", real=True)
    bdg_im_norm_sq = sp.simplify((2 * J * sp.sinh(mu) * sp.sin(k_sym))**2 + (2 * J * sp.sinh(mu) * sp.cos(k_sym))**2)
    require(sp.simplify(bdg_im_norm_sq - (2 * J * sp.sinh(mu))**2) == 0, "BdG Im norm = 2 J sinh(mu)")

    # 8. Exact rational sample table (Fraction only, zero floats)
    rational_checks = []
    for num, den in [(1, 4), (1, 2), (1, 1), (2, 1), (5, 1), (10, 1)]:
        r_val = Fraction(num, den)
        hkns_sq_ratio = (2 * r_val + 1) ** 2 / (r_val ** 2 + 1)
        require(hkns_sq_ratio <= Fraction(5, 1), "HKNS sq ratio <= 5")
        if r_val == Fraction(2, 1):
            require(hkns_sq_ratio == Fraction(5, 1), "HKNS peak at 2")
        if r_val <= Fraction(1, 1):
            gauss_sq_ratio = r_val ** 2 + 1
            require(gauss_sq_ratio > Fraction(1, 1), "Small rho > 1")
        else:
            gauss_sq_ratio = (4 * r_val ** 2) / (r_val ** 2 + 1)
            require(Fraction(2, 1) < gauss_sq_ratio < Fraction(4, 1), "Large rho in (2,4)")
        rational_checks.append({
            "rho": f"{r_val.numerator}/{r_val.denominator}",
            "hkns_over_pythag_sq": f"{hkns_sq_ratio.numerator}/{hkns_sq_ratio.denominator}",
            "pythag_over_opt_gauss_sq": f"{gauss_sq_ratio.numerator}/{gauss_sq_ratio.denominator}",
        })

    return {
        "status": "PASS",
        "symbolic_identities_verified": 8,
        "rational_grid_checks": rational_checks,
        "peak_hkns_gain_sq": "5",
        "peak_hkns_gain_rho": "2",
        "opt_gauss_over_hkns_peak": "(1 + sqrt(5))/2 at rho = (sqrt(5) - 1)/2",
        "gaussian_limit_gain_sq": "4",
        "tfim_exact_group_velocity_sq": "4*J^2",
        "tfim_bdg_im_norm": "2*J*sinh(mu)",
    }


def main() -> int:
    check_mode = "--check" in sys.argv[1:]
    self_path = os.path.abspath(__file__)
    ast_counts = audit_zero_float_ast(self_path)
    if ast_counts != (0, 0, 0):
        print(f"LAYER 1 FAIL | AST={ast_counts} != (0, 0, 0)", file=sys.stderr)
        return 1

    cert = run_certifications()
    cert["ast_audit"] = list(ast_counts)
    rendered = json.dumps(cert, indent=2, sort_keys=True)

    out_dir = os.path.join(os.path.dirname(os.path.dirname(self_path)), "certificates")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "layer1_zero_float_cert.json")

    if check_mode:
        if not os.path.exists(out_path):
            print(f"LAYER 1 FAIL | missing committed certificate {out_path}", file=sys.stderr)
            return 1
        with open(out_path, "r", encoding="utf-8") as fh:
            committed = fh.read()
        if committed != rendered:
            print(f"LAYER 1 FAIL | committed certificate {out_path} differs from regenerated output", file=sys.stderr)
            return 1
        print(f"LAYER 1 PASS | AST={ast_counts} | {cert['symbolic_identities_verified']}/8 exact symbolic certs | --check MATCH {out_path}")
    else:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        print(f"LAYER 1 PASS | AST={ast_counts} | {cert['symbolic_identities_verified']}/8 exact symbolic certs | saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
