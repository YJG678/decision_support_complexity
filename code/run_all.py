"""Run the whole pipeline in order.  A step is skipped if all of its output files
already exist, so an interrupted run can be resumed.  Use  --force  to rerun all.

    python run_all.py            # resume / run missing steps
    python run_all.py --force    # recompute everything
"""
import os, subprocess, sys, time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)
os.makedirs("output", exist_ok=True)

STEPS = [
    (["bench1d.py"],          ["results/bench1d.json"]),
    (["run_main.py"],         ["results/main.json", "results/main_fine.npz"]),
    (["run_sens.py"],         ["results/sens.json"]),
    (["mc.py", "0.0"],        ["results/mc_x0.0.npz"]),
    (["mc_analyze.py", "0.0"], ["results/mc_summary_x0.0.json"]),
    (["mc2.py", "inc"],       ["results/mc2_inc.json"]),
    (["mc2.py", "dec"],       ["results/mc2_dec.json"]),
    (["nonlinear.py"],        ["results/nonlinear.json"]),
    (["nl_check.py"],         ["results/nl_check.json"]),
    (["mc_nl.py"],            ["results/mc_nl.json"]),
    (["make_figs.py"],        ["output/Fig2.pdf", "output/Fig3.pdf", "output/Fig4.pdf", "output/Fig5.pdf"]),
    (["make_tables.py"],      ["output/tab_const.tex", "output/tab_conv.tex", "output/tab_oc.tex",
                               "output/tab_aug.tex", "output/tab_nl.tex"]),
    (["check_claims.py"],     ["output/claims_report.txt"]),
]

force = "--force" in sys.argv
for cmd, outs in STEPS:
    if not force and all(os.path.exists(o) for o in outs):
        print(f"[skip] {' '.join(cmd)} (outputs exist)")
        continue
    print(f"[run ] {' '.join(cmd)}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + cmd)
    if r.returncode != 0:
        sys.exit(f"step failed: {' '.join(cmd)}")
    missing = [o for o in outs if not os.path.exists(o)]
    if missing:
        sys.exit(f"step {' '.join(cmd)} finished but did not write {missing}")
    print(f"[done] {' '.join(cmd)} in {time.time() - t:.0f}s", flush=True)
print("all steps complete")
