# v6.3 (22 Dec 2026)

Main results are unchanged: the thresholds, slopes, release points and equations are the same as in v6 to v6.2.

## Two v6.2 "corrections" that were wrong, now undone
- Appendix D, Q = 6000: the original "0.8 deg" was right. v6.2 compared two different kinds of angle (one from energy, one from action). Re-simulated with 16 runs: predicted 65.1 deg, simulated 64.4 deg on average, scatter 0.5 deg.
- Appendix C: the original averaged rate 1.027 was right. It is evaluated at the averaged model's own threshold (74.74 deg). At the simulated threshold the same formula gives 1.057. Both are now stated.

## Other text fixes
- Table 1 and appendix B: Manevitch-Romeo error at the weakest coupling is -0.08%, not -0.09%.
- Section 4.2: dw/w0 is at most 0.0954, so "<= 0.095" became "< 0.1".
- Section 4.1: a cutoff between 47% and 99% changes theta_c by less than 0.1 deg (it said 1 deg).
- Section 6: release "hardly depends" on slow damping (it said "does not depend"; there is a small drift). The abstract now says the 3.2% agreement is for slow damping.
- Appendix A: the step-halving factor 16.1 is now stated for the case checked (200 to 400 steps per period, up to 120 deg).
- Reference 22 (Kim, Levi, Zhou): full details added, vol. 35, p. 3545 (2023).
- Date line: version number removed.

## Figures
- All six redrawn in one style by code/make_figures.py. Labels no longer overlap.

## Code
- code/ and data/ now hold what the paper needs. New: threshold_scan.py, make_figures.py and three check_*.py scripts.

## Still to do before arXiv
- The repository must be public and contain this code/ and data/ in its folder "preprint", because the paper says so.
