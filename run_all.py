# run_all.py
# ============================================================
# Whole pipeline in one command:
#   1. train the model          (python train.py)
#   2. test it on held-out traffic (python evaluate.py)
#   3. make the report charts   (python make_charts.py)
#   4. record the side-by-side comparison video (results/comparison.mp4)
#
#   python run_all.py                 # everything (~25-45 min on a laptop)
#   python run_all.py --skip-train    # reuse results/neuroflow_v2_best.pth
#
# Afterwards, watch it live:  python view_comparison.py --reuse
# ============================================================

import os
import sys
import time
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def step(title, args):
    print(f"\n=== {title} ===", flush=True)
    t0 = time.time()
    code = subprocess.call([sys.executable, "-u"] + args, cwd=HERE)
    if code != 0:
        sys.exit(f"\n'{' '.join(args)}' failed (exit code {code}); stopping here.")
    print(f"--- done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--episodes", type=int, default=150)
    args = p.parse_args()

    if not args.skip_train:
        step("1/4  Training", ["train.py", "--episodes", str(args.episodes)])
    step("2/4  Held-out test", ["evaluate.py"])
    step("3/4  Charts", ["make_charts.py"])
    step("4/4  Comparison video", ["view_comparison.py", "--save", os.path.join("results", "comparison.mp4"),
                                   "--png", os.path.join("results", "comparison_snapshot.png"), "--no-window"])
    print("\nAll done. Results are in the results/ folder.")
    print("Watch the comparison live:  python view_comparison.py --reuse")


if __name__ == "__main__":
    main()
