<div align="center">

# XFlagCV
### Flag Football Player Detection, Tracking & Team Identification

*A computer vision pipeline for tracking players and assigning teams from drone footage*

***Andrew Nguyen***

<br />

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-YOLO11-brightgreen.svg)](#)
[![Tracker](https://img.shields.io/badge/Tracker-BoT--SORT-orange.svg)](#)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<br />

[Overview](#overview) | [Architecture](#architecture) | [Project Structure](#project-structure) | [Methodology](#methodology) | [Evaluation](#evaluation) | [Stitching experiments](#stitching-experiments) | [Results](#results) | [Limitations](#limitations) | [Installation](#installation) | [Usage](#usage) | [Future Work](#future-work) | [References](#references) | [Citation](#citation)

</div>

---

## Overview

<div align="center">
  <img src="./assets/clip.gif" alt="Demo" width="600" />
</div>

<br />

**XFlagCV** is a computer vision framework for detecting, tracking, and identifying players from drone footage of flag football games. Built on a custom-trained YOLO11 detector, BoT-SORT tracking, and SigLIP-based team classification, the pipeline turns raw aerial video into player-tracked and team-labeled footage — without relying on wearable sensors, jersey numbers, or manual annotation.

Flag football presents a uniquely difficult case for player tracking. Unlike broadcast American football with stabilized camera work and unified jerseys/numbers, flag football involves drone footage that can be wide, distant, and unstabilized.

Flag football also naturally packs 10+ players into a tight cluster with teammates wearing identical jerseys, leaving none of the individual visual cues that most tracking systems rely on.

### What It Does

- 🎯 **Detects players** 
- 🔗 **Tracks players frame-to-frame** 
- 🎽 **Assigns teams automatically** 
- 🎥 **Outputs labeled video** 

### What Makes It Hard

- 🤼 **Dense player contact** 
- 🚁 **Random drone orientation**

---

## Architecture

<p align="center">
  <img src="./assets/flowchart.png" alt="Flowchart Diagram" width="50%" /><br>
  <em>Pipeline Flowchart</em>
</p>

XFlagCV is built as a pipeline where each stage's output feeds into the next:
1. **Detection and tracking** run continuously across every frame.
2. **Team assignment** runs once, using a pre-snap frame.
3. **Stitching** runs once at the end, cleaning up broken IDs across the whole clip.

| Stage | Component | Input | Output |
|---|---|---|---|
| 1 | **Detection** — custom YOLO11 model | Raw video frame | Player bounding boxes |
| 2 | **Tracking** — BoT-SORT | Boxes across frames | Persistent track IDs |
| 3 | **Team Assignment** — SigLIP + UMAP + KMeans | One pre-snap frame's player crops | `{track_id: team}` lookup, locked |
| 4 | **Track Stitching** — position/time/team matching | Full clip's track history | Cleaned, reunited track IDs |

**Output:** Labeled video with every player boxed, tracked, and team-colored across the full play.

---

## Project Structure

```text
XFlagCV/
├── 📁 weights/
│   └── best.pt                 # trained YOLO11 detection model
├── 📁 src/
│   ├── pipeline.py             # run_perception, run_stitching, cache save/load
│   ├── TeamAssigner.py         # pre-snap SigLIP-based team classification
│   ├── TrackSplitter.py        # splits tracks where the team vote flips
│   ├── TrackStitcher.py        # greedy / Hungarian / flow / CP-SAT stitching
│   ├── CameraMotion.py         # per-frame affine camera compensation
│   ├── Eval.py                 # label loading and identity metrics
│   ├── Viewer.py               # timelines and labeled preview videos
│   ├── prepare_clip.py         # caches detection, tracking and teams per clip
│   ├── run_experiments.py      # runs every stitching configuration
│   └── render.py               # draws + saves the annotated output video
├── 📁 assets/
│   └── (photos/gifs etc)
├── 📄 experiments.ipynb        # step-by-step notebook for the experiments
├── 📄 results.csv              # output of run_experiments.py (4 labeled clips)
└── 📄 README.md
```

---

## Methodology

### Detection
*Located in `weights/best.pt`*

Player detection uses a custom-trained YOLO11 model rather than a generic pretrained detector. The model was fine-tuned across multiple rounds of hand annotated game footage involving a variety of drone heights, angles, and orientations.

### Tracking
*Located in `src/pipeline.py`*

Frame-to-frame player tracking uses **BoT-SORT**. This choice comes from published research ([Otsubo et al., 2025](#references)) where researchers benchmarked seven trackers and found BoT-SORT achieved the best scores both before and after fine-tuning.

### Team Assignment
*Located in `src/TeamAssigner.py` and `src/TrackSplitter.py`*

`TeamAssigner` fits once, on a single clean pre-snap frame, and locks each track's team permanently. Team color is extracted using **SigLIP embeddings, reduced with UMAP, and clustered with KMeans** (via `roboflow/sports`) instead of raw pixel color averaging.

### Track Stitching
*Located in `src/TrackStitcher.py`*

Like all current trackers, BoT-SORT does not preserve player identity through heavy contact; a tracked player can lose their ID mid-collision and be reassigned a new one on reappearance. `TrackStitcher` is a post-processing layer that detects these breaks and merges the pieces back together. It offers four solvers over one link cost: greedy, Hungarian, min-cost flow, and CP-SAT with a per-team concurrency rule. An optional camera-motion step (`src/CameraMotion.py`) maps positions into the frame-0 coordinate system. See [Stitching experiments](#stitching-experiments).

---

## Evaluation

<p align="center">
  <img src="./assets/ss1.png" alt="flag football computer vision pre snap team assignment" width="50%" /><br>
  <em>Pre-Snap Player detection and team assignment</em>
</p>

### Performance Metrics (Player Detection)

Trained on hand-annotated drone footage (Roboflow), final model: `weights/best.pt`

| Metric | Score |
|---|---|
| mAP@50 | 93.3% |
| mAP@50-95 | 65.4% |

<p align="center">
  <img src="./assets/v6results.png" alt="flag football computer vision player detection training results" width="50%" /><br>
  <em>Training Curves</em>
</p>

### Performance Metrics (Team Assignment)

Team assignment is not scored on its own. Its effect shows up in the stitching experiments below, where a wrong team label blocks a correct link or allows a wrong one.

---

## Stitching experiments

Course project for CSCI 4511W (Introduction to Artificial Intelligence), University of Minnesota. The question is whether global formulations (Hungarian, min-cost flow, CP-SAT) repair broken player identities better than greedy matching, and whether camera compensation changes the link decisions. The write-up is the final report; this section gives the numbers and how to rerun them.

**Setup.** Four labeled clips of ten players each (clips 1 and 2 from two different games held out, clips 3 and 4 from a third game). Ground truth maps each tracker ID to a player by frame range. Metrics: IDF1, identity switches, IDs per player, merged IDs.

| Method | IDF1 (mean of 4 clips) | ID switches | IDs per player | Merged IDs |
|---|---|---|---|---|
| Raw BoT-SORT | 0.737 | 12.8 | 2.12 | 0.75 |
| Greedy, Hungarian, flow (identical) | 0.829 | 9.2 | 1.62 | 3.00 |
| CP-SAT, 5 per team | 0.798 | 10.2 | 1.83 | 1.00 |
| CP-SAT, 6 per team | 0.834 | 9.0 | 1.65 | 1.75 |
| Hungarian, no team filter | 0.826 | 7.5 | 1.52 | 4.00 |

**Findings.**
- Stitching raises mean IDF1 from 0.737 to 0.829.
- Greedy, Hungarian, and flow choose identical links, because each fragment has at most three feasible successors.
- The CP-SAT concurrency rule depends on team label quality. A bound of 5 is correct for the sport but hurts when the team assigner counts a referee as a player. Bound 6 was picked after seeing results, so its score is optimistic.
- Camera compensation leaves IDF1 unchanged on all clips.

All numbers are in `results.csv`.

**Rerun.** Put clips in `clips/`, then use `experiments.ipynb` (restart the kernel before a rerun so it loads the current code), or from the command line:

```bash
pip install ortools networkx pandas matplotlib
python src/prepare_clip.py clips/<clip>.mp4 --name <clip> --presnap 25
# hand-label runs/cache/<clip>_labels.json (see the notebook), then:
python src/run_experiments.py --clips runs/cache --heldout <clip1> <clip2> --out results.csv
```

The clips and labels are not in the repository.

---

## Results

### Full Pipeline

<div align="center">
  <img src="./assets/clip2.gif" alt="Demo" width="600" />
</div>

<br />

The clip above shows the complete pipeline running. Detection, tracking, pre-snap team locking, and stitching are all overlaid live on unedited drone footage. Each box is colored by team and labeled with a persistent player ID.

### How to Read the Output

- **Solid team-colored box (red/blue)** — a player with a confidently resolved, locked team identity.
- **Yellow box** — an unresolved track, likely an identity the stitching layer could not confidently reunite after a break.

### What Works Well

- Pre-snap team assignment is reliable and, once locked, holds for the remainder of the play for any track that isn't interrupted.
- Player identity survives ordinary movement, running, and moderate crowding without issue.

### Where It Still Struggles

- **Contact and collisions:** When multiple players collide and separate over several frames, the tracker can fragment a single player's identity into multiple IDs.
- **Poor film conditions:** Team assignment struggles when jerseys are similar, lighting is overly bright or dark, and when drone angles are too steep or shallow.

---

## Limitations

- **Identity switches under heavy contact:** This is a known issue and is actively being researched ([Otsubo et al., 2025](#references)).
- **Same-team jersey ambiguity in edge cases:** Team assignment relies on visuals from a single pre-snap frame; similar or identical dark uniforms often produce a misclassification.
- **No ball tracking:** The pipeline tracks and identifies players only. For flag football, ball detection is exceptionally difficult due to small ball size, frequent occlusion, and heavy motion blur.
- **No field-coordinate mapping:** Player positions are in pixel space, not real world field coordinates. Distance, speed, and formation-based stats are not yet possible without a future homography transform.
- **Drone film variability:** Games are recorded with manned drone crews, creating variability in height, angle, and movement.

---

## Installation

**Prerequisites:**

- Python 3.9+
- OR-Tools and NetworkX (stitching solvers)
- PyTorch
- OpenCV Python
- NumPy
- Scikit-learn
- Ultralytics

```bash
# Clone repo
git clone https://github.com/andywynn1/XFlagCV.git
cd XFlagCV

# Create and start virtual environment
python -m venv cv
source cv/bin/activate  

# Install dependencies
pip install ultralytics opencv-python numpy scikit-learn torch ortools networkx pandas

# Install the SigLIP-based team classifier
pip install git+https://github.com/roboflow/sports.git
```

The trained player detector (`best.pt`, 5.5 MB) is in `weights/`.

---

## Usage

XFlagCV is designed to process one play at a time. Point it at a single video file containing a play, and it runs the full pipeline (detection $\rightarrow$ tracking $\rightarrow$ team assignment $\rightarrow$ stitching) end-to-end on that clip.

```python
from src.pipeline import run_full_pipeline
from src.render import render_annotated_video

result = run_full_pipeline(
    video_path="path/to/your_clip.mp4",
    model_path="weights/best.pt",
    presnap_frame_target=25,  # frame index where players are lined up pre-snap
)

print(result["team_summary"])  # e.g., {1: 6, 2: 5} — players per team
render_annotated_video(result, output_path="output/annotated_play.mp4")
```

This produces a fully labeled video with every player boxed, tracked with a persistent ID, and colored by team.

---

## Future Work

- 📁 Add batch/folder-mode processing to run the pipeline across multiple clips in a single execution.
- 🎯 Continue training the detector on more contact footage to reduce fragmented IDs during collisions.
- 🎽 Improve team assignment across a wider range of drone angles, lighting, and jersey color combinations.
- 🧵 Refine stitching algorithms so collided players are reunited more consistently.
- 🗺️ Implement field homography to convert player pixel positions into real-world statistics.

---

## References

- Otsubo, R., Sawafuji, K., & Saito, H. (2025). *Hand Held Multi-Object Tracking Dataset in American Football*. MMSports '25 (8th International ACM Workshop on Multimedia Content Analysis in Sports), Dublin, Ireland. [arXiv:2511.09455](https://arxiv.org/abs/2511.09455)
- Teklenburg, L. (2024). *AI-based Classification of American Football Plays Combining Computer Vision and Historical Play-by-Play Data*. Bachelor's Thesis, Technische Hochschule Ingolstadt.
- Roboflow. *sports* — SigLIP + UMAP + KMeans team classification toolkit for sports computer vision. [github.com/roboflow/sports](https://github.com/roboflow/sports)
- Ultralytics. *YOLO11*. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Aharon, N., Orfaig, R., & Bobrovsky, B. (2022). *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)

---

## Citation

```bibtex
@misc{XFlagCV,
  title        = {XFlagCV: Flag Football Player Detection, Tracking & Team Identification},
  author       = {Nguyen, Andrew},
  year         = {2026},
  publisher    = {GitHub},
  journal      = {GitHub Repository},
  howpublished = {\url{https://github.com/andywynn1/XFlagCV}}
}
```
