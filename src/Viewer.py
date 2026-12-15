# Viewer.py

import cv2
import numpy as np

from Eval import player_at
from render import TEAM_COLORS, _draw_labeled_box


def frame_image(result, frame_num, label_text=None):
    """RGB image of one frame with the result's stitched IDs drawn on it."""
    cap = cv2.VideoCapture(result["video_path"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"could not read frame {frame_num}")
    remap = result.get("remap", {})
    assigner = result["assigner"]
    for tid, box in result["track_boxes_per_frame"][frame_num]:
        cid = remap.get(tid, tid)
        team = assigner.get_team(cid)
        label = f"#{cid}" if team is None else f"T{team} #{cid}"
        _draw_labeled_box(frame, box, label, TEAM_COLORS[team])
    if label_text:
        cv2.putText(frame, label_text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (255, 255, 255), 3)
        cv2.putText(frame, label_text, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 0), 1)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def side_by_side(left, right, frame_num, left_name="left", right_name="right", width=1000):
    """Two results on the same frame, for example raw tracks vs a solver."""
    a = frame_image(left, frame_num, f"{left_name}  f{frame_num}")
    b = frame_image(right, frame_num, f"{right_name}  f{frame_num}")
    out = np.concatenate([a, b], axis=1)
    scale = width * 2 / out.shape[1] if out.shape[1] > width * 2 else 1.0
    return cv2.resize(out, None, fx=scale, fy=scale) if scale != 1.0 else out


def browse(left, right, left_name="raw", right_name="stitched"):
    """Notebook slider over frames. Needs ipywidgets and matplotlib."""
    import ipywidgets as widgets
    import matplotlib.pyplot as plt
    from IPython.display import display

    n = len(left["track_boxes_per_frame"])
    out = widgets.Output()

    def draw(frame):
        with out:
            out.clear_output(wait=True)
            plt.figure(figsize=(16, 5))
            plt.imshow(side_by_side(left, right, frame, left_name, right_name))
            plt.axis("off")
            plt.show()

    slider = widgets.IntSlider(value=0, min=0, max=n - 1, step=1, continuous_update=False,
                               layout=widgets.Layout(width="90%"))
    slider.observe(lambda c: draw(c["new"]), names="value")
    display(slider, out)
    draw(0)


def problem_frames(perception, remap, labels):
    """
    Frames worth looking at, from the labels:
      switch  a player's stitched ID changes at this frame
      merge   a stitched ID covers two different players from this frame on
    Returns a list of dicts sorted by frame.
    """
    events = []
    last_id = {}
    owners = {}
    for f, tracks in enumerate(perception["track_boxes_per_frame"]):
        here = {}                                   # player -> stitched IDs in this frame
        for tid, _ in tracks:
            player = player_at(labels, tid, f)
            if player is not None:
                here.setdefault(player, set()).add(remap.get(tid, tid))
        for player, cands in here.items():
            h = last_id[player] if last_id.get(player) in cands else min(cands)
            if player in last_id and last_id[player] != h:
                events.append({"frame": f, "type": "switch", "player": player,
                               "from_id": last_id[player], "to_id": h})
            last_id[player] = h
            for h2 in cands:
                seen = owners.setdefault(h2, set())
                if player not in seen and seen:
                    events.append({"frame": f, "type": "merge", "player": player,
                                   "id": h2, "with": sorted(seen)})
                seen.add(player)
    return sorted(events, key=lambda e: e["frame"])


# ---------- labeling aids ----------

def track_overview(perception, ids=None, max_frames=None):
    """
    One picture of the whole clip for labeling. Every track's path (where the
    player's feet were) is drawn on the first frame, in first-frame
    coordinates, so drone motion is removed. A circle marks where a track
    starts and a square where it ends. Labels read "id" at the start and
    "id:last frame" at the end, so two tracks that are one player show up
    as one path that stops and starts again.
    """
    from CameraMotion import estimate_transforms

    cap = cv2.VideoCapture(perception["video_path"])
    ok, base = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"could not read {perception['video_path']}")
    transforms = estimate_transforms(perception["video_path"])

    paths = {}
    for f, tracks in enumerate(perception["track_boxes_per_frame"]):
        if max_frames is not None and f >= max_frames:
            break
        T = transforms[min(f, len(transforms) - 1)]
        for tid, (x1, y1, x2, y2) in tracks:
            if ids is not None and tid not in ids:
                continue
            fx, fy = (x1 + x2) / 2, y2
            px = T[0, 0] * fx + T[0, 1] * fy + T[0, 2]
            py = T[1, 0] * fx + T[1, 1] * fy + T[1, 2]
            paths.setdefault(tid, []).append((f, px, py))

    img = cv2.addWeighted(base, 0.55, np.full_like(base, 255), 0.45, 0)
    order = sorted(paths, key=lambda t: paths[t][0][0])
    team_of = perception["assigner"].get_team
    palette = {0: (40, 40, 220), 1: (220, 120, 30), None: (0, 160, 160)}   # BGR
    for k, tid in enumerate(order):
        pts = paths[tid]
        color = palette[team_of(tid)]
        xy = np.array([[p[1], p[2]] for p in pts], dtype=np.int32)
        cv2.polylines(img, [xy], False, color, 2, cv2.LINE_AA)
        sx, sy = xy[0]
        ex, ey = xy[-1]
        cv2.circle(img, (sx, sy), 6, color, -1)
        cv2.rectangle(img, (ex - 5, ey - 5), (ex + 5, ey + 5), color, -1)
        dy = -10 if k % 2 == 0 else 18          # alternate so labels overlap less
        cv2.putText(img, f"{tid}", (sx + 7, sy + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(img, f"{tid}", (sx + 7, sy + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)
        cv2.putText(img, f"{tid}:f{pts[-1][0]}", (ex + 7, ey - dy // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, f"{tid}:f{pts[-1][0]}", (ex + 7, ey - dy // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def timeline(perception, path=None):
    """Bars from first to last frame for every track ID, colored by team."""
    import matplotlib
    import matplotlib.pyplot as plt

    spans = {}
    for f, tracks in enumerate(perception["track_boxes_per_frame"]):
        for tid, _ in tracks:
            s = spans.setdefault(tid, [f, f])
            s[1] = f
    order = sorted(spans, key=lambda t: (spans[t][0], t))
    team_of = perception["assigner"].get_team
    colors = {0: "#dc2828", 1: "#1e78dc", None: "#a0a0a0"}

    fig, ax = plt.subplots(figsize=(14, 0.32 * len(order) + 1.2))
    for row, tid in enumerate(order):
        a, b = spans[tid]
        ax.barh(row, b - a + 1, left=a, color=colors[team_of(tid)], height=0.7)
        ax.text(a - 1, row, str(tid), ha="right", va="center", fontsize=8)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel("frame (red = team 0, blue = team 1, gray = unknown)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
    return fig


def render_labeled(perception, labels, out_path):
    """
    Video of the hand labels: each real player has one color and one name, and
    unlabeled boxes are gray. Use it to check a label sheet by eye: a name
    should stay on the same person for the whole clip.
    """
    import colorsys

    names = sorted({n for lab in labels.values()
                    for n in ([lab] if isinstance(lab, str) else [x[2] for x in lab])})
    palette = {}
    for k, n in enumerate(names):
        r, g, b = colorsys.hsv_to_rgb(k / max(len(names), 1), 0.85, 1.0)
        palette[n] = (int(b * 255), int(g * 255), int(r * 255))
    cap = cv2.VideoCapture(perception["video_path"])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), perception["fps"], (w, h))
    for f, tracks in enumerate(perception["track_boxes_per_frame"]):
        ok, frame = cap.read()
        if not ok:
            break
        for tid, box in tracks:
            name = player_at(labels, tid, f)
            color = palette.get(name, (150, 150, 150))
            _draw_labeled_box(frame, box, name or "-", color)
        cv2.putText(frame, f"f{f}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        cv2.putText(frame, f"f{f}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1)
        out.write(frame)
    cap.release()
    out.release()
    print(f"saved to {out_path}")
