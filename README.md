# Large-Angle Anharmonicity and Coupled Oscillations

Poster presented at **NUPC 2026, IISER Tirupati** (9–11 Dec 2026).

📄 **Poster (A0 PDF):** [`poster/Pendulum_Poster_NUPC_A0.pdf`](poster/Pendulum_Poster_NUPC_A0.pdf)
💻 **Simulation code:** [pendulum-anharmonicity_updated](https://github.com/MaheshragvendraV/pendulum-anharmonicity_updated)

> A preprint that extends this work is in progress.

## In short

This poster explores what happens to pendulums when the swings get large and the simple textbook formula breaks down. Using computer simulations, I show how a single pendulum slows down at large angles, and how two coupled pendulums switch from sharing energy back and forth to trapping it in one pendulum above about 76°. It's a simple everyday system that shows a key idea of nonlinear physics: energy localization.

## About the poster

Most of us learn that a pendulum's period depends only on its length. That's only true for small swings. This poster looks at what happens when the swings get large and the system becomes nonlinear.

First, I simulated a single pendulum at large angles and measured how its period grows with amplitude. The results match the exact elliptic-integral solution, and they show how far the simple small-angle formula drifts from reality as the angle grows.

Next, I joined two identical pendulums with a weak spring. At small angles, the energy moves back and forth between them in a regular beat, with one full swap taking about 20.55 s. As the starting angle increases, this exchange gets weaker. Above about 76°, it stops completely: the energy stays trapped in the pendulum that started moving. This "self-trapping" stayed stable for over 1500 s in my simulations.

This switch from sharing energy to trapping it is called energy localization. It's a key idea in nonlinear physics, and it also appears in molecules, optical lattices and Bose–Einstein condensates. Two coupled pendulums offer a simple, visual way to see it, using only classical mechanics and careful numerical simulation.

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

### Limitations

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
