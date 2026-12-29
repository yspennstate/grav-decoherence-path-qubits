# Finite-Phase Discrimination, Nonperturbative Gap Bounds, and Sharp Diósi–Penrose Entanglement Thresholds for Massive Path Qubits

[Paper PDF](tex/main.pdf)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25642913.svg)](https://doi.org/10.5281/zenodo.25642913) — [Zenodo Record 25642913](https://zenodo.org/record/25642913)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; work done while in research partnership with Axia / BRAG Research Partnership)

## Overview

This repository contains the complete LaTeX source, compiled PDF, 7 publication-grade vector figures, primary-source experimental datasets, verified reference metadata, and a single self-contained exact-rational and high-precision `python-flint` ARB verification script for the paper:

> **Finite-Phase Discrimination, Nonperturbative Gap Bounds, and Sharp Diósi–Penrose Entanglement Thresholds for Massive Path Qubits**

### Main Results (11 Self-Contained Theorems + 8 Primary-Source Confrontations)

1. **Exact Common-Bath Simulation Distance (Theorem 1):** Exact trace-distance and diamond-norm separation $g$ between a nonlocal gravitational phase gate $\mathcal{U}$ and any separable state, separable path-preserving channel, or single-message LOCC simulator passed through a shared calibrated dephasing bath $D_{r,s}$—including regimes where the output loses all entanglement (e.g., $g = 0.118125$ at $r = 0.35$, $\theta = \pi/2$, strictly beating prior tangent bounds).
2. **Sharp Incomplete-Fringe Negativity & Quantum Capacity (Theorems 2–3):** Exact worst-case negativity $N_{\min}(t) = [R + t - 1]_+/4$, all-completion survival criterion $xy\sin^2\theta > (1-x)(1-y)$, and common-code quantum capacity $Q_J = 2 - \max_{t\in J} H_2(p(t))$ with non-asymptotic finite-block bounds insensitive to coherent off-diagonal errors.
3. **Nonperturbative GUP Spectral Gap Bracket (Theorem 4):** Exact variational bracket $\sqrt{1+\lambda^2/4}+\lambda \le (E_1 - E_0)/(\hbar\omega) \le \sqrt{1+\Lambda^2/4}+\Lambda$ for general nonquadratic minimal-length commutators $1 + \lambda p^2 \le f(p) \le 1 + \Lambda p^2$.
4. **Sharp Diósi–Penrose Geometric Cutoffs & All-Noise Slab Envelopes (Theorems 5–8):**
   - Exact parallel-plane and collinear cutoffs $d_T = 2.21092762064747275\ldots$ and $d_C = 0.850872256263158\ldots$ (Theorem 5).
   - Proof of optimality of the straddling layout for closest-approach constraints: sharp unattained cutoff $d_* = 2.738072730583488\ldots$ and minimum-split quadratic expansion $d_*(\ell) = d_* - \ell/2 + C_{\mathrm{quad}}\ell^2 + O(\ell^4)$ with $C_{\mathrm{quad}} = 0.08558781475\ldots$ (Theorem 6).
   - Sharp slab cutoff $d_T$ for independently tilted unequal splits, capped cutoff $d_{256} = 2.200066071851995\ldots$ with asymptotic slope $A_{\mathrm{slab}} = 2.782624016105\ldots$ (Theorem 7), and complete all-noise slab envelope $b(C)$ and $b_{256}(C)$ (Theorem 8).
5. **Short-Cap Orientation Switch, Unequal Optimal Splits & Exact Critical Cap (Theorems 9–11):**
   - Complete global slab characterization for $0 < L \le 0.02$ with an orientation switch at $\delta_L \to \delta_* = 2.994811885166641\ldots$, collinear peak $r_L \to r_* = 3.227265668455033\ldots$, threshold jump $\Delta d > 0.17$, and explicit finite counterexample at $(d, L, C) = (3, 0.02, 0.327)$ (Theorem 9).
   - Complete seven-regime weak-noise classification for $0 < L \le 0.02$ across transition gaps $a_L < u_L < e_L < r_* < 8 < w_L \sim 40/L$, two square-root threshold singularities, and a certified strict unequal-length separation at $(L, d, C) = (0.02, 3.21254, 0.32760833)$ (Theorem 10).
   - Exact critical cap $L_{\mathrm{c}} \in (0.238128219405287, 0.238128219405288)$ where the threshold discontinuity vanishes linearly with slope $0.95232455\ldots$, certified for all $0 < L \le 0.24$ across all $d > 0$ and for all finite $L > 0$ across $d > 2.211$ via 857 adaptive ARB rotation-moment intervals, 739 ARB plateau-localization cells, and 182 ARB fourth-derivative cells (Theorem 11).
6. **Confrontation with Eight Primary Experiments:** Quantitative calibration tests using verbatim reported values from silicon spin Bell coherences ([Si19]), levitated silica photon recoil ([Jain16]), superconducting and trapped-ion Bell witnesses ([SC13], [Ca16]), atom-interferometric differential acceleration budgets ([Rb20]), Gran Sasso underground photon counts ([GS21]), XENONnT collapse limits ([Xe26]), and LISA Pathfinder acceleration noise ([LP17]).

## Repository Structure

```
.
├── tex/
│   ├── main.tex              # Complete self-contained manuscript + linked notation table
│   ├── main.pdf              # Compiled publication PDF
│   ├── main.notation.json    # Verified notation-gate proof certificate
│   ├── main.review.json      # Notation-gate review manifest
│   └── figures/              # 7 pure-black-text large-font vector PDF figures
├── code/
│   ├── verify_and_plot.py    # Self-contained python-flint ARB certifier + 7-figure generator
│   └── verification_summary.json
├── data/
│   ├── primary_experiments.json
│   └── verified_refs.json
└── README.md
```

## Reproducing All Certificates and Figures

```bash
python code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

Requires Python 3.10+, `python-flint`, `numpy`, and `matplotlib`. No network access is required.

## Funding & Acknowledgements

The research presented in this paper was supported by the European Research Council (ERC) under the European Union's Horizon Europe research and innovation program (grant agreement No. 101041711). It was also supported by the Simons Foundation as part of the Collaboration on the Mathematical and Scientific Foundations of Deep Learning, by Convex Nexus Capital, by the Israel Science Foundation (grant number 2258/19 and ISF Grant 4101/25), and by Axia through the BRAG Research Partnership. Computational resources were provided in part by Google Cloud through its education credits program (credit 530550103). This work was carried out within the Math Brain program (`yspennstate/math-brain-public`) and the Brain framework (`yspennstate/brain-framework-public`).

## Citation

If you use this work, please cite the Zenodo deposit above.
