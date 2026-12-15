# prepare_clip.py
#
# Run detection, tracking and team assignment once for one clip, cache the
# result, and write the sheet used to label player identities.
#
#   python src/prepare_clip.py path/to/clip.mp4 --name clip1 --presnap 25
#
# Outputs in --out (default runs/cache):
#   clip1.pkl              cached perception result for run_experiments.py
#   clip1_raw_ids.mp4      clip with raw track IDs drawn on it
#   clip1_labels.json      fill in the "player" field of each track ID

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Eval import export_label_sheet
from pipeline import run_perception, save_perception


def prepare_folder(folder, model="weights/best.pt", out="runs/cache", presnap=None,
                   default_presnap=25, device="mps"):
    """
    Cache every .mp4/.mov in `folder`. `presnap` maps a clip name (file name
    without extension) to its pre-snap frame; other clips use default_presnap.
    Clips that already have a .pkl in `out` are skipped, so a re-run is cheap.
    """
    presnap = presnap or {}
    os.makedirs(out, exist_ok=True)
    for fname in sorted(os.listdir(folder)):
        name, ext = os.path.splitext(fname)
        if ext.lower() not in (".mp4", ".mov"):
            continue
        prefix = os.path.join(out, name)
        if os.path.exists(prefix + ".pkl"):
            print(f"skip {name}: already cached")
            continue
        print(f"=== {name} ===", flush=True)
        perception = run_perception(os.path.join(folder, fname), model,
                                    presnap.get(name, default_presnap), device=device)
        save_perception(perception, prefix + ".pkl")
        export_label_sheet(perception, prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--name", required=True)
    ap.add_argument("--presnap", type=int, default=25, help="frame where players are lined up")
    ap.add_argument("--model", default="weights/best.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="runs/cache")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    perception = run_perception(args.video, args.model, args.presnap, device=args.device)
    prefix = os.path.join(args.out, args.name)
    save_perception(perception, prefix + ".pkl")
    export_label_sheet(perception, prefix)
    print(f"cached {prefix}.pkl")


if __name__ == "__main__":
    main()
