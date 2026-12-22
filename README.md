# Large-Angle Anharmonicity and Coupled Oscillations

Poster presented at **NUPC 2026, IISER Tirupati** (9–11 Dec 2026).

 **Poster (A0 PDF):** [`poster/Pendulum_Poster_NUPC_A0.pdf`](poster/Pendulum_Poster_NUPC_A0.pdf)
 **Simulation code:** [pendulum-anharmonicity_updated](https://github.com/MaheshragvendraV/pendulum-anharmonicity_updated)

> A preprint that extends this work is in progress: **Energy self-trapping in two coupled pendulums: threshold, critical slowing, and hysteretic release under weak damping** (draft v6.3, Dec 2026). PDF: [`preprint/Energy_self-trapping_preprint_v6.3.pdf`](preprint/Energy_self-trapping_preprint_v6.3.pdf). All its results are in the [Preprint results](#preprint-results) section below.

## In short

This poster explores what happens to pendulums when the swings get large and the simple textbook formula breaks down. Using computer simulations, I show how a single pendulum slows down at large angles, and how two coupled pendulums switch from sharing energy back and forth to trapping it in one pendulum above about 76°. It's a simple everyday system that shows a key idea of nonlinear physics: energy localization.

## About the poster

Most of us learn that a pendulum's period depends only on its length. That's only true for small swings. This poster looks at what happens when the swings get large and the system becomes nonlinear.

First, I simulated a single pendulum at large angles and measured how its period grows with amplitude. The results match the exact elliptic-integral solution, and they show how far the simple small-angle formula drifts from reality as the angle grows.

Next, I joined two identical pendulums with a weak spring. At small angles, the energy moves back and forth between them in a regular beat, with one full swap taking about 20.55 s. As the starting angle increases, this exchange gets weaker. Above about 76°, it stops completely: the energy stays trapped in the pendulum that started moving. This "self-trapping" stayed stable for over 1500 s in my simulations.

This switch from sharing energy to trapping it is called energy localization. It's a key idea in nonlinear physics, and it also appears in molecules, optical lattices and Bose–Einstein condensates. Two coupled pendulums offer a simple, visual way to see it, using only classical mechanics and careful numerical simulation.

## What's in this repo

| Folder | What it is |
|---|---|
| `poster/` | NUPC 2026 A0 poster (PDF) |
| `poster-code/` | Poster simulation code (`simulate.py`, `plots.py`), data CSVs and figures |
| `preprint/Energy_self-trapping_preprint_v6.3.pdf` | Preprint draft v6.3 (current) |
| `preprint/Energy_self-trapping_preprint_v5.pdf` | Preprint draft v5 (older) |
| `preprint/Energy_self-trapping_preprint_v4.pdf` | Preprint draft v4 (older) |
| `preprint/code/` | All preprint scripts: RK4 model, threshold search, critical slowing, memory gap, trapped orbit, adiabatic breakdown, release formula, offset theory, `calc.py`, `fig4.py`, `slowing_two_sided.py`, `release_action.py`, `figs_5_6.py`, `run_all.py`. New in v6.3: `threshold_scan.py`, `make_figures.py`, `reproduce_v6.py`, `check_*.py` |
| `preprint/data/` | Every data file behind the preprint numbers (CSVs and summaries) |
| `preprint/figures/` | All preprint figures (main + supplementary) |
| `preprint/latex/` | LaTeX source, bibliography and figure PDFs |
| `figures/` | Figures used in this README |

### Run it

```bash
# poster results (~2 min)
cd poster-code && pip install -r requirements.txt
python simulate.py && python plots.py

# preprint results
cd ../preprint/code && pip install -r requirements.txt
python run_all.py          # writes ../data and ../figures
python calc.py                   # Table 1, predictions
python threshold_scan.py         # Table 1, simulated thresholds (a few min)
python slowing_two_sided.py      # Fig. 5, Section 5
python release_action.py         # Table 2, Fig. 6(c,d) (~5 min)
python make_figures.py           # all six figures -> ../figures (~30 s)
python reproduce_v6.py           # main numbers of every section (~1 min)
```

## Full results (all numbers on the poster)

All runs: L = 1 m, g = 9.81 m/s², so ω₀ = 3.13 s⁻¹ and T₀ = 2.006 s. Pendulums are released from rest. Solver: fourth-order Runge–Kutta (RK4) in Python/NumPy, 2000 steps per period, amplitudes 5° to 179°.

### 1. The small-angle formula and its limits

| Amplitude | 10° | 30° | 60° | 90° |
|---|---|---|---|---|
| Error of sin θ ≈ θ | 0.5% | 4.7% | 21% | 57% |

- Measuring g with a 20° swing and the simple formula gives **9.66 m/s²** instead of 9.81 m/s² (**1.5% too low**).
- The small-angle formula is within **1% only below 23°**, and within **0.1% only below 7°**.

### 2. Period versus amplitude

| Amplitude | 10° | 30° | 60° | 90° | 120° | 160° | 179° |
|---|---|---|---|---|---|---|---|
| T / T₀ | 1.002 | 1.017 | 1.073 | 1.180 | 1.373 | 2.008 | 3.901 |

- About 1% longer at 23°, **18% longer at 90°**, **twice as long at 160°**, and the period diverges as the amplitude approaches 180°.
- Exact period from energy conservation uses the complete elliptic integral K; Gauss's arithmetic–geometric mean gives 16-digit accuracy at 90° in four iterations.

![Period vs amplitude: RK4 vs exact theory](figures/period_vs_amplitude.png)

### 3. Solver checks

| Check | Result |
|---|---|
| RK4 vs exact elliptic-integral period | agrees to **1 part in 10¹²** |
| Convergence | error drops **16×** each time the step is halved (fourth order) |
| Euler vs RK4 energy | Euler invents **+27%** energy in 10 swings; RK4 loses **0.0005%** in 100 |
| Energy in phase-portrait runs | kept to about 1 part in 10¹² |

### 4. Shape of the motion and its harmonics

- Only **odd harmonics** appear; even harmonics are **zero** (the motion flips sign every half period). The third harmonic is the largest.
- Size of the 3rd harmonic: **0.016% at 10°**, **1.5% at 90°**, **20% at 179°**.
- Simulated FFT agrees with the exact Fourier series to **8 digits**.
- Phase portrait: closed loops = swinging (ellipses at small amplitude, lens-shaped at large amplitude); dashed separatrix at energy exactly 2mgL; open curves = rotating over the top.

### 5. Two coupled pendulums: small swings

Two identical pendulums joined by a spring of stiffness k, a distance d below the pivots (gravity kept fully nonlinear). Start 5°:

| Quantity | Value |
|---|---|
| Energy reaching pendulum 2 | **99.94%** |
| Swap time (simulated) | **20.57 s** |
| Swap time (normal-mode theory) | **20.55 s** |
| Total energy conserved over 90 s | **8 digits** |

### 6. Large swings: energy self-trapping (κ = 0.05 g/L)

Threshold θc = the starting angle at which the largest share of energy ever reaching pendulum 2 first drops below 50%, found by bisection.

| Quantity | Value |
|---|---|
| Threshold θc | **≈ 76°** (75.9°) |
| Most energy ever reaching pendulum 2 from a 90° start | **18%** |
| Most energy ever reaching pendulum 2 from a 120° start | **7%** |
| Swap time just below threshold (75.7° start) | **45.6 s** (vs 20.6 s for small swings) |
| Trapped state stability | stable for **over 1500 s** |

**Why:** two oscillators share energy only while they stay in tune. A large swing detunes pendulum 1, and energy stops flowing once this detuning exceeds about twice the mode splitting (Kenkre & Campbell). Across ten coupling strengths, this tuning estimate is within **3%** for weak coupling and **6%** off at κ = 0.05 g/L. The same mechanism traps energy in nonlinear lattices and in Bose–Einstein condensates in a double-well trap.

![Energy self-trapping: transfer collapses above a threshold, and the threshold vs coupling](figures/energy_trapping.png)

## Preprint results

**Known vs new.** Self-trapping in coupled pendulums (Kenkre & Campbell 1986; Manevitch & Romeo 2015, arXiv:1508.01148), threshold formulas (Manevitch & Romeo; Kovaleva et al. 2017), the separatrix-area criterion for leaving the trap (Itin & Watanabe 2007), and the log slowing and damped release in one framework (Doucette 2026) are known. The preprint adds careful, checkable numbers: a threshold rule accurate to 0.05%, the measured slowing rate explained to 1% by a Floquet exponent, and a quantitative test of the area criterion and its breakdown.

From the preprint draft v6.3 (Dec 2026, not yet on arXiv). Model: θ̈ᵢ = −ω₀² sin θᵢ − κ(θᵢ − θⱼ) − γθ̇ᵢ, with L = 1 m, g = 9.81 m/s², ω₀ = 3.132 s⁻¹, T₀ = 2.006 s. Pendulum 1 starts from rest at θ₀, pendulum 2 at rest at 0.

### A. Solver validation

| Check | Result |
|---|---|
| RK4 period vs exact AGM period (2000 steps/period) | ~10⁻¹² for θ₀ ≤ 120°, 1.6 × 10⁻¹⁰ at 179° |
| Error drop when step is halved | 16.1× (200 to 400 steps per period, up to 120°; fourth order) |
| FFT harmonics vs exact Fourier series | relative 4.7 × 10⁻⁹ |
| Euler, 90°, 1000 steps/T₀ | +27% energy in 10 T₀ |
| RK4, 100 steps/T₀ | −5 × 10⁻⁶ energy over 100 T₀ |
| Coupled runs, production step (T₀/400) | energy drift < 10⁻⁸ over 300 s |
| RK4 vs DOP853 (tol 10⁻¹²) | agree to 2 × 10⁻⁷ rad over 164 s |
| Halving step to T₀/800 | θc unchanged to 10⁻⁴ degrees |

### B. Single pendulum

- T/T₀ = 1.002, 1.017, 1.073, 1.180, 1.373, 2.008, 3.901 at 10°, 30°, 60°, 90°, 120°, 160°, 179°.
- Series T/T₀ = 1 + θ₀²/16 + 11θ₀⁴/3072 fails above ~120°; near the top T/T₀ ≃ (2/π) ln[8/(π − θ₀)].
- Only odd harmonics; a₃/a₁ = 1.5% at 90°.

### C. Threshold (κ = 0.05 ω₀²)

- Linear swap time t_swap = π/Δω = **20.55 s**; at 5° the simulation transfers **99.94%** at **20.57 s**.
- Maximum transfer M: **99.9%** at 75°, **30.1%** at 80°, **17.5%** at 90°, **6.9%** at 120°.
- **θc = 75.8837°**. Any cutoff between 47% and 99% gives the same θc to within 0.1°.
- Cubic estimate θc ≃ √(32κ)/ω₀-type forms give 72.47° and 71.61°.

### D. Threshold vs coupling: four predictions

| κ/ω₀² | simulation | cubic, Eq. 4 | energy–action, Eq. 9 | Manevitch–Romeo, Eq. 10 | energy rule, Eq. 5 |
|---|---|---|---|---|---|
| 0.0050 | 23.01° | 22.89 (−0.5%) | 22.99 (−0.13%) | 23.00 (−0.08%) | 23.01 (< 0.001%) |
| 0.0075 | 28.25° | 28.02 (−0.8%) | 28.19 (−0.19%) | 28.21 (−0.13%) | 28.25 (< 0.001%) |
| 0.0100 | 32.69° | 32.33 (−1.1%) | 32.60 (−0.26%) | 32.63 (−0.17%) | 32.69 (< 0.001%) |
| 0.0150 | 40.21° | 39.55 (−1.6%) | 40.05 (−0.40%) | 40.10 (−0.26%) | 40.21 (< 0.001%) |
| 0.0200 | 46.64° | 45.61 (−2.2%) | 46.39 (−0.54%) | 46.47 (−0.36%) | 46.64 (+0.001%) |
| 0.0250 | 52.38° | 50.93 (−2.8%) | 52.02 (−0.68%) | 52.14 (−0.45%) | 52.38 (+0.001%) |
| 0.0350 | 62.56° | 60.12 (−3.9%) | 61.93 (−0.99%) | 62.15 (−0.66%) | 62.56 (+0.002%) |
| 0.0500 | 75.88° | 71.61 (−5.6%) | 74.74 (−1.51%) | 75.13 (−0.99%) | 75.89 (+0.003%) |
| 0.0700 | 91.74° | 84.34 (−8.1%) | 89.62 (−2.31%) | 90.34 (−1.52%) | 91.74 (−0.001%) |
| 0.1000 | 113.81° | 100.13 (−12.0%) | 109.43 (−3.85%) | 110.90 (−2.56%) | 113.76 (−0.046%) |

- **Energy rule (empirical, no fitted parameter):** ω₀²(1 − cos θc) + ½κθc² = 16κ. Within 0.003% for κ ≤ 0.07 ω₀², 0.05% at κ = 0.1 ω₀². It predicts trapping from rest up to κ = 0.181 ω₀²; the simulation finds none for κ ≥ 0.175 ω₀².
- Kovaleva et al. criterion (for a 1 − cos spring law) gives 71.3° at κ = 0.05 ω₀².

![Threshold vs coupling: simulation and four predictions](figures/threshold_predictions.png)

### E. Critical slowing (κ = 0.05 ω₀², θc = 75.8837°)

Over 0.002° ≤ |θ₀ − θc| ≤ 1° (15 starts per side, times from s₂ averaged over one period; `slowing_two_sided.py`):

| Side | Fit | Max residual |
|---|---|---|
| Below θc (time to full transfer) | t = 35.35 − 6.009 ln|θ₀ − θc| s | 0.55 s |
| Above θc (time of closest approach) | t = 17.53 − 3.030 ln|θ₀ − θc| s | 0.37 s |

- Slope ratio **1.98** (saddle prediction: 2).
- Measured saddle rate λ = 1/6.009 = **0.166 s⁻¹ = 1.063 κ/ω₀** (1.089 Δω). Cubic dimer: κ/ω₀ (6% low). Averaged Hamiltonian with exact pendulum motion: 1.027 κ/ω₀ at its own threshold (74.74°), 1.057 κ/ω₀ at the simulated threshold.
- **Floquet exponent** of the in-phase orbit at threshold energy: λ = 0.1653 s⁻¹ = 1.056 κ/ω₀ (slope 6.05 s); leading-order λ = κ/ω gives slope 6.04 s. Both within 1% of the measured 6.009 s.
- Just above θc the max share tends to 50%: 39.8% at 1° above, 49.5% at 0.002° above.

### F. Hysteretic release under weak damping

- Quality factors Q = ω₀/γ from 157 to 15 660.
- Example (θ₀ = 90°, γ = 10⁻³ s⁻¹): release at **t = 650 s**, N_r/N_c = **0.73**, equivalent to a single pendulum at **63.8°**, well below θc = 75.9°. With 40% / 50% / 60% cutoffs the energy-equivalent release angle is 66.8° / 64.5° / 64.1°.
- Trapped energy is released only after the total action falls to **54–87%** of the action needed to trap from rest.

Release action in the adiabatic regime (γ = 2 × 10⁻⁴ s⁻¹, Q = 15 660) vs the closed-form separatrix-area criterion (`release_action.py`):

| κ/ω₀² | θ₀ | Λ₀ | N_r/N_c (sim.) | area criterion | deviation | θ_eq |
|---|---|---|---|---|---|---|
| 0.05 | 80° | 2.20 | 0.868 | 0.852 | +1.9% | 70.2° |
| 0.05 | 85° | 2.45 | 0.787 | 0.768 | +2.6% | 66.6° |
| 0.05 | 90° | 2.70 | 0.735 | 0.716 | +2.7% | 64.2° |
| 0.05 | 100° | 3.23 | 0.668 | 0.653 | +2.2% | 61.0° |
| 0.05 | 110° | 3.76 | 0.620 | 0.618 | +0.4% | 58.6° |
| 0.05 | 120° | 4.29 | 0.605 | 0.595 | +1.7% | 57.8° |
| 0.02 | 51.3° | 2.40 | 0.775 | 0.780 | −0.6% | 40.9° |
| 0.02 | 58.3° | 3.06 | 0.672 | 0.669 | +0.5% | 38.0° |
| 0.02 | 70.0° | 4.31 | 0.585 | 0.594 | −1.5% | 35.4° |
| 0.02 | 83.9° | 5.97 | 0.539 | 0.557 | −3.2% | 34.0° |

- In the adiabatic limit (ε = γ/Δω ≈ 10⁻³) release follows the Itin–Watanabe area criterion within **3%** up to Λ₀ ≈ 4.3 (κ = 0.05 ω₀²) and within **3.5%** up to Λ₀ = 6.0 (κ = 0.02 ω₀²). Without the simulated N_c (energy label, Q = 6000, 90° start) it predicts 65.1°; 16 runs give 64.4° on average, so it is about 0.8° too high.
- Release scatter (16-run ensembles): standard deviation about **0.47 ε ln(1/ε)** (range 0.42–0.52) (a power law near ε^0.8 can't be excluded). Mean deviation goes from **+0.015** (ε = 0.0013) to **−0.083** (ε = 0.033), roughly −3ε.
- Scaling holds up to ε ≈ 0.033; at **ε ≈ 0.065** and above the area criterion no longer describes the release.

## Poster limitations

- No friction: air drag and pivot friction are ignored.
- Ideal pendulum: point mass on a rigid, massless rod.
- Linear spring: a real spring stretches nonlinearly at large angles, which could shift the 76° threshold.
- Approximate threshold estimate: uses only the first frequency correction (θ₀²/16).
- Simulation only: not yet checked against a real experiment.

## References

1. G. L. Baker and J. A. Blackburn, *The Pendulum: A Case Study in Physics* (OUP, 2005)
2. F. M. S. Lima and P. Arun, Am. J. Phys. 74, 892 (2006)
3. S. H. Strogatz, *Nonlinear Dynamics and Chaos*, 2nd ed. (Westview, 2015)
4. A. Smerzi et al., Phys. Rev. Lett. 79, 4950 (1997)
5. M. Albiez et al., Phys. Rev. Lett. 95, 010402 (2005)
6. V. M. Kenkre and D. K. Campbell, Phys. Rev. B 34, 4959(R) (1986)

Prior work on energy localization in coupled pendulums: arXiv:1508.01148.

---
**Maheshragavendra V** · B.Sc. Applied Science, PSG College of Technology, Coimbatore · [LinkedIn](https://www.linkedin.com/in/maheshragavendra-v)
