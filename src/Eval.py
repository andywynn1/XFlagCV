# Eval.py

import json
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from render import render_annotated_video


# ---------- labeling ----------

def export_label_sheet(perception, out_prefix):
    """
    Write what is needed to label one clip.

      <out_prefix>_raw_ids.mp4    the clip with every raw track ID drawn on it
      <out_prefix>_labels.json    one entry per track ID, to be filled in

    Fill the "player" field of each entry with a name for the real player
    (for example "A1" to "A5" and "B1" to "B5"), the same name for every ID
    that belongs to that player. Leave it null for tracks that are not a player
    (referee, bystander, false detection); those boxes are ignored in scoring.
    """
    tpf = perception["track_boxes_per_frame"]
    assigner = perception["assigner"]

    spans = {}
    for f, tracks in enumerate(tpf):
        for tid, _ in tracks:
            s = spans.setdefault(tid, {"first": f, "last": f, "frames": 0})
            s["last"] = f
            s["frames"] += 1
    sheet = {str(tid): {**s, "team": assigner.get_team(tid), "player": None}
             for tid, s in sorted(spans.items(), key=lambda kv: kv[1]["first"])}

    with open(f"{out_prefix}_labels.json", "w") as fh:
        json.dump(sheet, fh, indent=1)

    raw = dict(perception)
    raw["remap"] = {}          # no stitching: every box keeps its raw ID
    render_annotated_video(raw, f"{out_prefix}_raw_ids.mp4")
    print(f"labels to fill in: {out_prefix}_labels.json ({len(sheet)} track IDs)")


def load_labels(path):
    """
    {track_id: label}. A label is a player name, or for a track that changes
    player part-way, a list of (first_frame, last_frame, name). Tracks labeled
    null are left out.
    """
    with open(path) as fh:
        sheet = json.load(fh)
    out = {}
    for tid, e in sheet.items():
        if e.get("segments"):
            out[int(tid)] = [(s["from"], s["to"], s["player"]) for s in e["segments"]]
        elif e.get("player"):
            out[int(tid)] = e["player"]
    return out


def player_at(labels, tid, frame):
    """The real player a box belongs to, or None when it is not labeled."""
    lab = labels.get(tid)
    if lab is None or isinstance(lab, str):
        return lab
    for a, b, name in lab:
        if a <= frame <= b:
            return name
    return None


# ---------- scoring ----------

def score(perception, remap, labels):
    """
    Identity metrics for one stitching result.

    Ground truth and result use the same boxes, so no box matching is needed:
    a labeled box belongs to one real player (ground truth) and carries one
    stitched ID (result). Unlabeled boxes are ignored on both sides.

      idf1            F1 of identity matching: players are matched one-to-one to
                      stitched IDs to maximize the labeled boxes that agree
      id_switches     times a player's stitched ID changes along the clip
      ids_per_player  distinct stitched IDs used by a player (1 is ideal)
      merged_ids      stitched IDs that contain two or more real players
    """
    players = defaultdict(list)                 # player -> [(frame, stitched id)]
    for f, tracks in enumerate(perception["track_boxes_per_frame"]):
        for tid, _ in tracks:
            player = player_at(labels, tid, f)
            if player is not None:
                players[player].append((f, remap.get(tid, tid)))

    names = sorted(players)
    hyp_ids = sorted({h for seq in players.values() for _, h in seq})
    if not names:
        raise ValueError("no labeled boxes: fill in the 'player' fields first")

    counts = np.zeros((len(names), len(hyp_ids)))
    h_index = {h: k for k, h in enumerate(hyp_ids)}
    for i, name in enumerate(names):
        for _, h in players[name]:
            counts[i, h_index[h]] += 1

    rows, cols = linear_sum_assignment(-counts)
    idtp = counts[rows, cols].sum()
    total = counts.sum()                         # same boxes on both sides
    idf1 = idtp / total if total else 0.0

    switches = 0
    for seq in players.values():
        by_frame = defaultdict(set)
        for f, h in seq:
            by_frame[f].add(h)
        prev = None
        for f in sorted(by_frame):
            cands = by_frame[f]
            # two boxes on one player in a frame (a duplicate box) are not a switch
            cur = prev if prev in cands else min(cands)
            if prev is not None and cur != prev:
                switches += 1
            prev = cur

    ids_per_player = float(np.mean([len({h for _, h in players[n]}) for n in names]))
    players_per_id = defaultdict(set)
    for name, seq in players.items():
        for _, h in seq:
            players_per_id[h].add(name)
    merged = sum(1 for v in players_per_id.values() if len(v) > 1)

    return {"idf1": round(float(idf1), 4),
            "id_switches": int(switches),
            "ids_per_player": round(ids_per_player, 3),
            "merged_ids": int(merged),
            "players": len(names),
            "stitched_ids": len(hyp_ids)}


def apply_labels(labels_path, groups, show=True):
    """
    Fill a label sheet from groups instead of editing the JSON by hand.

        apply_labels("runs/cache/clip1_labels.json",
                     {"A1": [3, 12], "A2": [5], "B1": [4, 9, 20, (47, 129, 208)]})

    Every ID listed under a name is that real player. A tuple (id, first, last)
    gives only those frames of the track to that player, for a track that
    swaps players part-way. IDs not listed anywhere stay null (referee,
    bystander, false detection). Calling it again replaces all earlier labels.
    Prints warnings for likely mistakes.
    """
    with open(labels_path) as fh:
        sheet = json.load(fh)

    whole, parts = {}, {}                       # id -> name ; id -> [(a, b, name)]
    for name, items in groups.items():
        for item in items:
            tid, a, b = (item if isinstance(item, tuple) else (item, None, None))
            key = str(tid)
            if key not in sheet:
                raise ValueError(f"{name}: track ID {tid} is not in {labels_path}")
            if a is None:
                if key in whole or key in parts:
                    raise ValueError(f"track ID {tid} is listed more than once ({name})")
                whole[key] = name
            else:
                if key in whole:
                    raise ValueError(f"track ID {tid} is listed whole and in parts ({name})")
                for a2, b2, _ in parts.get(key, []):
                    if a <= b2 and a2 <= b:
                        raise ValueError(f"track ID {tid}: frames {a}-{b} overlap frames {a2}-{b2}")
                parts.setdefault(key, []).append((a, b, name))

    for key, entry in sheet.items():
        entry.pop("segments", None)
        entry["player"] = whole.get(key)
        if key in parts:
            entry["segments"] = [{"from": a, "to": b, "player": n}
                                 for a, b, n in sorted(parts[key])]

    warnings = []
    spans = defaultdict(list)                   # name -> [(first, last, id, team)]
    for key, name in whole.items():
        e = sheet[key]
        spans[name].append((e["first"], e["last"], int(key), e["team"]))
    for key, segs in parts.items():
        for a, b, name in segs:
            spans[name].append((a, b, int(key), sheet[key]["team"]))
    for name, items in spans.items():
        items.sort()
        for (a0, a1, ta, _), (b0, b1, tb, _) in zip(items, items[1:]):
            if b0 <= a1:
                warnings.append(f"{name}: IDs {ta} and {tb} overlap in frames {b0}-{min(a1, b1)} "
                                "(one player cannot be two boxes at once, unless one is a duplicate box)")
    for name in groups:
        pass

    with open(labels_path, "w") as fh:
        json.dump(sheet, fh, indent=1)

    if show:
        left = [(k, e) for k, e in sheet.items() if e["player"] is None and "segments" not in e]
        print(f"{len(whole) + len(parts)} IDs labeled as {len(groups)} players, {len(left)} IDs left null")
        for k, e in left:
            print(f"   null: ID {k}  frames {e['first']}-{e['last']} ({e['frames']} boxes), team {e['team']}")
        for w in warnings:
            print("WARNING:", w)
    return warnings
