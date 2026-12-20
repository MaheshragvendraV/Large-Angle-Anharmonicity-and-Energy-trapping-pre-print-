"""
run_all.py -- regenerate every number, CSV and figure from scratch (about 10 minutes on a laptop; 9 min 13 s in the agent run).
Order matters:
  fig2 writes theta_c(kappa) (threshold_vs_coupling.csv), which threshold_theory, fig4, fig5,
  fig6 and fig7 read; fig3 writes slowing_scan.csv, which chaos_layer_probe reads;
  check_draft_numbers reads the outputs of fig2, fig3 and fig5.
Pass 2 added: threshold_theory.py (factor-2 check), fig6 (adiabatic breakdown),
fig7 (release vs slow phase), chaos_layer_probe.py, check_draft_numbers.py.
Pass 3 added: bessel_slowflow_test.py (reads fig5 + fig6 outputs), strong_coupling_limit.py,
and renumbered the supplementary figures by first mention in the draft:
  S1 verification (verification.py), S2 chaos layer (chaos_layer_probe.py),
  S3 adiabatic breakdown (fig6_adiabatic_breakdown.py), S4 release phase (fig7_release_phase.py).
Pass 4 added: release_formula.py (analytic release law, figure S5; reads threshold_vs_coupling.csv
from fig2 and release_vs_start.csv from fig5; see 06-release-formula.md).
"""
# Pass 4 (Move 2) added offset_theory.py: reads fig2, fig3, fig5, fig6 outputs; runs its own high-Q
# release simulations (about 12 min; "python offset_theory.py --reuse" skips them). See 07-offset-explanation.md.
import subprocess, sys, time, os

HERE = os.path.dirname(os.path.abspath(__file__))
scripts = ["verification.py", "fig1_threshold.py", "fig2_threshold_map.py", "threshold_theory.py",
           "fig3_slowing.py", "fig4_memory_gap.py", "fig5_trapped_orbit.py",
           "fig6_adiabatic_breakdown.py", "fig7_release_phase.py", "chaos_layer_probe.py",
           "bessel_slowflow_test.py", "strong_coupling_limit.py", "release_formula.py",
           "offset_theory.py", "check_draft_numbers.py"]
for s in scripts:
    t0 = time.time()
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, s)], check=True, cwd=HERE)
    print(f"===== {s} finished in {time.time() - t0:.0f} s =====", flush=True)
print("\nAll done. Numbers: ../data/*.txt and *.csv; figures: ../figures/*.png")
