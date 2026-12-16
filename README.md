# Pythagorean Exponential Clustering, Minkowski Spacetime Decay, and Sharp Power-Law Bounds (Lean 4.36.0)

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden, `editor@airr.science`)  
**Manuscript:** `paper/main.tex` (CC-BY-4.0) | **Code & Lean 4:** MIT License

## Overview

This repository provides the complete four-layer verification and manuscript source for:

> **Pythagorean Exponential Clustering, Minkowski Spacetime Decay, and Sharp Power-Law Bounds for Gapped Quantum Many-Body Systems via the Cauchy--Carleman--Bessel Contour**

Adapting Fredenhagen's cut-plane $\sqrt{T^2 - z^2}$ analytic device from strict Einstein locality to approximate Lieb--Robinson locality via the Cauchy--Carleman--Bessel kernel $K_{T,\Delta,s}(z) = \exp(\Delta\sqrt{T^2 - z^2})/((z - s)\sqrt{T^2 - z^2})$ establishes four non-asymptotic theorems:

1. **Theorem 1.1 & Corollary 1.2 (Pythagorean Exponential Clustering & Quasi-Degenerate Bands):** $\xi_{\mathrm{opt}} = \sqrt{(v/\Delta)^2 + (1/\mu)^2}$ for arbitrarily degenerate gapped ground spaces (strictly improving $\xi_{\mathrm{HKNS}} = 2v/\Delta + 1/\mu$ by up to $\sqrt{5}$ at $\mu v/\Delta = 2$ and exactly $2\times$ as $\Delta/(\mu v) \to 0$, recovering Fredenhagen's optimal relativistic constant $1$ as $\mu \to \infty$, plus Corollary 1.2 for isolated bands of width $W > 0$ with sharpened constant $\frac{\sqrt{\pi}}{2}$).
2. **Theorem 1.3 (Sharpness, Physical Saturation & Exact Gaussian--Hardy Barrier):** Exact optimal exponent within the bilateral Gaussian-filter model ($E_{\mathrm{Gauss}}^* = \mu r/(1+\rho^2)$ for $\rho \le 1$, $\Delta r/(2v)$ for $\rho > 1$; golden-ratio peak gain $\varphi = (1+\sqrt{5})/2$ over HKNS at $\rho = \varphi - 1$), exact saturation on 1D lattice Klein--Gordon Weyl observables and spatially mollified $(1+1)$D Wightman--Bessel correlators, plus a 1D TFIM benchmark ($v_g = 2J$, BdG velocity bound $v_{\mathrm{BdG}}(\mu) = \frac{2J}{\mu}\sinh\mu$).
3. **Theorem 1.4 (Minkowski Spacetime Light-Cone Clustering):** $\exp\bigl(-\frac{\Delta}{v_{\mathrm{eff}}}\sqrt{r^2 - v_{\mathrm{eff}}^2 s^2}\bigr)$ for unequal-time correlations across $|s| < r/v_{\mathrm{eff}}$, $v_{\mathrm{eff}} = \sqrt{v^2 + (\Delta/\mu)^2}$.
4. **Theorem 1.5 (Pythagorean Long-Range & Stretched-Exponential Bounds):** $\alpha_{\mathrm{eff}} = \frac{\Delta}{\sqrt{\Delta^2 + v^2}}\alpha$ (up to $\sqrt{5}\times$ over Hastings--Koma), exact $r^{-\alpha}$ exponent up to $(\log r)^{\gamma/2}$ under linear-cone algebraic tails (with sharpened factor $(\pi^2/4)^{\gamma/2}$), and stretched-exponential $e^{-\mu r^\eta}$ bounds.

## Four-Layer Verification

```bash
python src/verify_zero_float.py --check
python src/hp_certify.py --check
pytest -v -W error tests/test_pythagorean_clustering.py
cd lean && lake build --wfail && python check_axioms.py
```

- **Layer 1:** Zero-float AST-audited (`AST=(0,0,0)`) SymPy & exact rational certification (`8/8` symbolic identities, including piecewise Gaussian--Hardy barrier identities, golden-ratio peak, and BdG imaginary-part norm; `--check` verifies bit-exact match against committed JSON).
- **Layer 2:** 75-dps `mpmath.iv` interval certification + 1D TFIM $N=12$ ($\dim = 4096$) ED + lattice Klein--Gordon spacetime + $N=256$ long-range fermionic chain (`--check` verifies bit-exact match against committed JSON).
- **Layer 3:** Standalone pure-`Init` Lean 4.36.0 (`lake build --wfail`, zero Mathlib, `22/22` integer-arithmetic shadows of the homogeneous polynomial cores strictly in `{propext, Quot.sound}`).
- **Layer 4:** `8/8` deterministic and adversarial `pytest -v -W error` tests.
