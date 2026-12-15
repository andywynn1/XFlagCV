# run_experiments.py
#
# Usage (from the repo root, with the clips already cached and labeled):
#   python src/run_experiments.py --clips runs/cache --heldout clipC clipD
#
# --clips is a folder holding <name>.pkl (from save_perception) and
# <name>_labels.json (from export_label_sheet, filled in) for every clip.

import argparse
import csv
import itertools
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from Eval import load_labels, score
from pipeline import load_perception, run_stitching

SOLVERS = ["greedy", "hungarian", "flow", "cpsat"]


def configs():
    """(name, group, kwargs for run_stitching). 'raw' is BoT-SORT with no stitching."""
    out = [("raw", "baseline", None)]
    # experiment 1: four solvers, with and without camera compensation
    for solver, cam in itertools.product(SOLVERS, [False, True]):
        out.append((f"{solver}{'+cam' if cam else ''}", "solvers",
                    dict(solver=solver, camera_comp=cam)))
    # experiment 2: ablations on the Hungarian solver
    out.append(("hungarian no team filter", "ablation",
                dict(solver="hungarian", use_team=False)))
    out.append(("hungarian no gap penalty", "ablation",
                dict(solver="hungarian", gap_weight=0.0)))
    out.append(("cpsat no concurrency rule", "ablation",
                dict(solver="cpsat", max_per_team=None)))
    for k in (5, 6, 7):
        out.append((f"cpsat cap={k} per team", "sweep_cap",
                    dict(solver="cpsat", max_per_team=k)))
    # experiment 3: sweeps
    for g in (15, 30, 45, 60):
        out.append((f"hungarian gap={g}", "sweep_gap",
                    dict(solver="hungarian", max_gap_frames=g)))
    for u in (0.3, 0.6, 0.9, 1.2):
        out.append((f"hungarian unmatched={u}", "sweep_unmatched",
                    dict(solver="hungarian", unmatched_cost=u)))
    return out


def run_all(clips_dir, heldout=(), verbose=True):
    """Score every config on every labeled clip. Returns a list of row dicts."""
    names = sorted(f[:-4] for f in os.listdir(clips_dir) if f.endswith(".pkl"))
    rows = []
    for name in names:
        labels_path = os.path.join(clips_dir, f"{name}_labels.json")
        if not os.path.exists(labels_path):
            print(f"skip {name}: no labels file")
            continue
        perception = load_perception(os.path.join(clips_dir, f"{name}.pkl"))
        labels = load_labels(labels_path)
        split = "heldout" if name in heldout else "tune"
        for cfg_name, group, kwargs in configs():
            if kwargs is None:
                remap, report = {}, {}
            else:
                result = run_stitching(perception, **kwargs)
                remap, report = result["remap"], result["stitch_report"]
            m = score(perception, remap, labels)
            rows.append({"clip": name, "split": split, "group": group, "config": cfg_name,
                         **m, "links": report.get("links", 0)})
            if verbose:
                print(f"{name:12s} {cfg_name:28s} IDF1 {m['idf1']:.3f}  switches {m['id_switches']:3d}  "
                      f"ids/player {m['ids_per_player']:.2f}  merged {m['merged_ids']}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True, help="folder with <name>.pkl and <name>_labels.json")
    ap.add_argument("--heldout", nargs="*", default=[], help="clip names kept for the final test")
    ap.add_argument("--out", default="results.csv")
    args = ap.parse_args()

    rows = run_all(args.clips, args.heldout)

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # mean over clips, per split and config
    print("\nmean over clips")
    agg = defaultdict(list)
    for r in rows:
        agg[(r["split"], r["config"])].append(r)
    for (split, cfg), rs in sorted(agg.items()):
        print(f"{split:8s} {cfg:28s} IDF1 {np.mean([r['idf1'] for r in rs]):.3f}  "
              f"switches {np.mean([r['id_switches'] for r in rs]):5.1f}  "
              f"ids/player {np.mean([r['ids_per_player'] for r in rs]):.2f}  "
              f"merged {np.mean([r['merged_ids'] for r in rs]):.1f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
