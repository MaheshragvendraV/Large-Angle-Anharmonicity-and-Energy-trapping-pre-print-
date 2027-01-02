# Energy self-trapping in two coupled pendulums

Code, data and paper for my pendulum project.

Paper (preprint, version 2, Jan 2027): *Energy self-trapping in two coupled pendulums: threshold, critical slowing, and hysteretic release under weak damping*
DOI: [10.5281/zenodo.25766076](https://doi.org/10.5281/zenodo.25766076) · PDF: [`preprint/Energy_self-trapping_preprint_v2.pdf`](preprint/Energy_self-trapping_preprint_v2.pdf)

The first part of this work was a poster at NUPC 2026, IISER Tirupati (9–11 Dec 2026): [`poster/Pendulum_Poster_NUPC_A0.pdf`](poster/Pendulum_Poster_NUPC_A0.pdf)

## What this is about

Take two identical pendulums and join them with a weak spring. Pull one back a little and let go, and the energy slowly moves to the other one, then comes back, over and over.

Pull it back far enough, though, and the energy stays stuck in the first pendulum. A big swing is slower than a small one, so the two pendulums go out of tune and the energy can't get across. This is called self-trapping. It's already known (it shows up in molecules and in Bose–Einstein condensates too), so what I did was check it carefully in the real pendulum equation with a solver tested against exact results.

What I found:

1. The switch is sudden. At coupling κ = 0.05 ω₀² it happens at 75.88°. Below that almost all the energy crosses over, and a few degrees above it barely any does. The usual small-angle formula gets this angle up to 12% too low. A simple energy rule, E(θc) = 16κ, gets all ten couplings I tried to within 0.05%. I can't derive why it works this well yet.
2. Near the threshold the exchange slows down, and the time grows like the log of the distance from θc. The slopes on the two sides come out in a ratio of 1.98, close to the 2 you'd expect near a saddle point, and the rate matches a Floquet calculation to 1%.
3. With a little friction the energy stays trapped until well below the threshold (around 64° after a 90° start), so the system remembers how it started. For slow damping this matches the separatrix-area rule of Itin and Watanabe to within 3.2%.

## Main numbers

Threshold angle against coupling (L = 1 m, g = 9.81 m/s², both released from rest):

| κ/ω₀² | simulation | small-angle formula | energy rule |
|---|---|---|---|
| 0.005 | 23.01° | 22.89° | 23.01° |
| 0.010 | 32.69° | 32.33° | 32.69° |
| 0.020 | 46.64° | 45.61° | 46.64° |
| 0.035 | 62.56° | 60.12° | 62.56° |
| 0.050 | 75.88° | 71.61° | 75.89° |
| 0.070 | 91.74° | 84.34° | 91.74° |
| 0.100 | 113.81° | 100.13° | 113.76° |

The full table, with two more predictions, is Table 1 in the paper. Every number in the paper is in `preprint/data/`.

![Threshold vs coupling](figures/energy_trapping.png)

## How I checked the solver

It's a fourth-order Runge–Kutta solver in Python/NumPy, written from scratch.

- The single-pendulum period matches the exact elliptic-integral (AGM) result to about 10⁻¹² up to 120° with 2000 steps per period, and to better than 10⁻⁹ at the 400 steps per T₀ used for the results.
- Halving the step cuts the error by 16, which is what a fourth-order method should do.
- Energy in the coupled runs drifts by less than 10⁻⁸ over 300 s.
- It agrees with SciPy's DOP853 to 2 × 10⁻⁷ rad.
- Halving the step again leaves θc unchanged to 10⁻⁴ degrees.

## Run it

```bash
# poster results (~2 min)
cd poster-code && pip install -r requirements.txt
python simulate.py && python plots.py

# paper results
cd ../preprint/code && pip install -r requirements.txt
python reproduce_v6.py      # main numbers of every section (~1 min)
python make_figures.py      # all six figures (~30 s)
python threshold_scan.py    # Table 1 thresholds (a few min)
python release_action.py    # Table 2 (~5 min)
```

## Folders

- `preprint/` has the paper PDF, LaTeX source (`latex/`), code (`code/`), data (`data/`) and figures (`figures/`).
- `poster/` has the NUPC poster.
- `poster-code/` has the simpler code and data behind the poster.
- `figures/` has the pictures used in this README.

## Limits

No air drag except in the damping runs, an ideal point-mass pendulum, and a linear spring. It's all simulation; I haven't tested it on real pendulums yet.

## How to cite

Maheshragavendra V, *Energy self-trapping in two coupled pendulums: threshold, critical slowing, and hysteretic release under weak damping*, preprint, version 2 (2027). doi:10.5281/zenodo.25766076

---

Maheshragavendra V, B.Sc. Applied Science, PSG College of Technology, Coimbatore · [LinkedIn](https://www.linkedin.com/in/maheshragavendra-v)

I used AI tools (Claude) to help write code and text. I ran the code myself, and every number here comes from it.
