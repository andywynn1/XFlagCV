# TrackStitcher.py

import numpy as np
from scipy.optimize import linear_sum_assignment

INVALID = 1e6
SOLVERS = ("greedy", "hungarian", "flow", "cpsat")


class TrackStitcher:
    """
    Joins track fragments that belong to one player.

    A link (A -> B) means B starts after A ends, close to where A was
    heading, on the same team. All solvers share one link cost. They differ
    in how they choose the set of links:

      greedy     cheapest link first, no look-ahead (baseline)
      hungarian  global one-to-one assignment with an unlinked option
      flow       min-cost flow, at most `max_chains` chains in total
      cpsat      same objective as hungarian plus the rule that at most
                 `max_per_team` chains of a team exist in any frame

    The objective of greedy, hungarian and cpsat is the same: a link is worth
    making when its cost is below 2 * unmatched_cost (the price of leaving one
    track end and one track start unlinked).
    """

    def __init__(self, max_gap_frames=30, max_dist=None,
                 base_heights=1.5, heights_per_frame=0.05,
                 gap_weight=0.02, unmatched_cost=0.6,
                 embed_weight=0.5, vel_frames=5, max_project_frames=10,
                 solver="hungarian", max_chains=10, max_per_team=5,
                 cpsat_seconds=20):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        self.max_gap_frames = max_gap_frames
        self.max_dist = max_dist                  # optional absolute pixel cap
        self.base_heights = base_heights          # search radius at gap 0, in box heights
        self.heights_per_frame = heights_per_frame  # radius growth per gap frame
        self.gap_weight = gap_weight
        self.unmatched_cost = unmatched_cost      # lower = stricter linking
        self.embed_weight = embed_weight
        self.vel_frames = vel_frames
        self.max_project_frames = max_project_frames
        self.solver = solver
        self.max_chains = max_chains              # flow: chain budget (players on the field)
        self.max_per_team = max_per_team          # cpsat: chains per team per frame, None = off
        self.cpsat_seconds = cpsat_seconds
        self.report = {}

    # ---------- summaries ----------

    def build_summaries(self, track_boxes_per_frame, track_crops=None, transforms=None):
        """
        One summary per track. With `transforms` (a 2x3 affine per frame that
        maps frame pixels to a fixed reference frame) positions and box
        heights are stored in reference coordinates, which removes drone motion
        from the link cost.
        """
        summaries = {}
        for frame_num, frame_tracks in enumerate(track_boxes_per_frame):
            for track_id, box in frame_tracks:
                center, height = self._ref_center_height(box, transforms, frame_num)
                s = summaries.get(track_id)
                if s is None:
                    summaries[track_id] = {
                        "start_frame": frame_num, "end_frame": frame_num,
                        "start_box": box, "end_box": box,
                        "start_center": center, "end_center": center,
                        "end_h": height,
                        "count": 1,
                        "recent": [(frame_num, center)],
                    }
                else:
                    s["end_frame"] = frame_num
                    s["end_box"] = box
                    s["end_center"] = center
                    s["end_h"] = height
                    s["count"] += 1
                    s["recent"].append((frame_num, center))
                    if len(s["recent"]) > self.vel_frames:
                        s["recent"].pop(0)

        if track_crops:
            for track_id, s in summaries.items():
                crops = track_crops.get(track_id)
                if crops:
                    s["start_crop"] = crops["start"]
                    s["end_crop"] = crops["end"]
        return summaries

    def _ref_center_height(self, box, transforms, frame_num):
        x1, y1, x2, y2 = box
        cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1)
        if transforms is None:
            return (cx, cy), h
        T = transforms[frame_num]
        rx = T[0, 0] * cx + T[0, 1] * cy + T[0, 2]
        ry = T[1, 0] * cx + T[1, 1] * cy + T[1, 2]
        scale = abs(T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0]) ** 0.5
        return (rx, ry), h * scale

    def _dist(self, p1, p2):
        return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5

    def _velocity(self, summary):
        recent = summary["recent"]
        if len(recent) < 2:
            return (0.0, 0.0)
        (f0, c0), (f1, c1) = recent[0], recent[-1]
        dt = max(f1 - f0, 1)
        return ((c1[0] - c0[0]) / dt, (c1[1] - c0[1]) / dt)

    # ---------- link cost ----------

    def build_cost(self, summaries, ids, assigner=None, embed_fn=None):
        n = len(ids)
        end_embeds, start_embeds = {}, {}
        if embed_fn:
            for tid in ids:
                s = summaries[tid]
                if "end_crop" in s:
                    end_embeds[tid] = embed_fn(s["end_crop"])
                    start_embeds[tid] = embed_fn(s["start_crop"])

        cost = np.full((n, n), INVALID)

        for i, e_id in enumerate(ids):
            e = summaries[e_id]
            end_center = e["end_center"]
            box_h = e["end_h"]
            vx, vy = self._velocity(e)
            e_team = assigner.get_team(e_id) if assigner else None

            for j, s_id in enumerate(ids):
                if i == j:
                    continue
                s = summaries[s_id]
                gap = s["start_frame"] - e["end_frame"]
                if gap < 1 or gap > self.max_gap_frames:
                    continue

                # hard team filter
                s_team = assigner.get_team(s_id) if assigner else None
                if e_team is not None and s_team is not None and e_team != s_team:
                    self.report["team_rejections"] += 1
                    continue

                # project the end position forward along its last velocity
                steps = min(gap, self.max_project_frames)
                projected = (end_center[0] + vx * steps, end_center[1] + vy * steps)
                dist = self._dist(projected, s["start_center"])

                limit = box_h * (self.base_heights + self.heights_per_frame * gap)
                if self.max_dist is not None:
                    limit = min(limit, self.max_dist)
                if dist > limit:
                    continue

                c = dist / limit + self.gap_weight * gap

                if e_id in end_embeds and s_id in start_embeds:
                    a, b = end_embeds[e_id], start_embeds[s_id]
                    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
                    c += self.embed_weight * (1.0 - cos)

                cost[i, j] = c
        return cost

    # ---------- stitching ----------

    def stitch(self, summaries, assigner=None, embed_fn=None):
        ids = list(summaries.keys())
        n = len(ids)
        remap = {tid: tid for tid in ids}
        self.report = {"solver": self.solver, "raw_tracks": n, "links": 0,
                       "team_rejections": 0}
        if n < 2:
            self.report["canonical_tracks"] = n
            return remap

        cost = self.build_cost(summaries, ids, assigner, embed_fn)
        links = self._solve(cost, summaries, ids, assigner)
        self.report["links"] = len(links)

        parent = {ids[j]: ids[i] for i, j in links}

        def root(tid):
            while tid in parent:
                tid = parent[tid]
            return tid

        remap = {tid: root(tid) for tid in ids}
        self.report["canonical_tracks"] = len(set(remap.values()))

        # every track in a chain takes the chain's team, so a short fragment
        # with no label of its own inherits it
        if assigner is not None and hasattr(assigner, "propagate_chains"):
            weights = {tid: summaries[tid]["count"] for tid in ids}
            self.report["team_conflicts"] = assigner.propagate_chains(remap, weights)
        return remap

    def _solve(self, cost, summaries, ids, assigner):
        if self.solver == "greedy":
            return self._solve_greedy(cost)
        if self.solver == "hungarian":
            return self._solve_hungarian(cost)
        if self.solver == "flow":
            return self._solve_flow(cost)
        return self._solve_cpsat(cost, summaries, ids, assigner)

    # ---------- solver 1: greedy ----------

    def _solve_greedy(self, cost):
        """Cheapest link first. A link is made only when cost < 2 * unmatched_cost."""
        limit = 2 * self.unmatched_cost
        cand = [(cost[i, j], i, j) for i, j in zip(*np.where(cost < limit))]
        cand.sort()
        has_succ, has_pred, links = set(), set(), []
        for c, i, j in cand:
            if i in has_succ or j in has_pred:
                continue
            has_succ.add(i)
            has_pred.add(j)
            links.append((int(i), int(j)))
        return links

    # ---------- solver 2: hungarian ----------

    def _solve_hungarian(self, cost):
        """
        Global one-to-one matching with an 'unmatched' option. A link is
        made only when it is cheaper than leaving both tracks unlinked.
        """
        n = cost.shape[0]
        u = self.unmatched_cost
        big = np.zeros((2 * n, 2 * n))
        big[:n, :n] = cost
        big[:n, n:] = np.where(np.eye(n) > 0, u, INVALID)
        big[n:, :n] = np.where(np.eye(n) > 0, u, INVALID)
        # bottom-right block stays 0 (dummy to dummy)

        rows, cols = linear_sum_assignment(big)
        return [(int(r), int(c)) for r, c in zip(rows, cols)
                if r < n and c < n and cost[r, c] < INVALID]

    # ---------- solver 3: min-cost flow ----------

    def _solve_flow(self, cost):
        """
        Min-cost flow in the style of Zhang et al. (2008). Each unit of flow
        is one player's chain. Every fragment is a node with a large reward
        for being covered, so fragments are pulled into chains, and at most
        `max_chains` units exist, so at most that many identities remain.
        Unlike the other solvers, flow may use a link above 2 * unmatched_cost
        when the chain budget requires it.
        """
        import networkx as nx

        n = cost.shape[0]
        scale, reward = 1000, 10 ** 7
        start_cost = int(round(2 * self.unmatched_cost * scale))
        units = min(self.max_chains, n)

        G = nx.DiGraph()
        G.add_node("S", demand=-units)
        G.add_node("T", demand=units)
        G.add_edge("S", "T", capacity=units, weight=0)     # unused units skip the graph
        for i in range(n):
            G.add_edge("S", ("in", i), capacity=1, weight=start_cost)
            G.add_edge(("in", i), ("out", i), capacity=1, weight=-reward)
            G.add_edge(("out", i), "T", capacity=1, weight=0)
        edges = list(zip(*np.where(cost < INVALID)))
        for i, j in edges:
            G.add_edge(("out", int(i)), ("in", int(j)), capacity=1,
                       weight=int(round(cost[i, j] * scale)))

        flow = nx.min_cost_flow(G)
        return [(int(i), int(j)) for i, j in edges
                if flow[("out", int(i))][("in", int(j))] > 0]

    # ---------- solver 4: CP-SAT ----------

    def _solve_cpsat(self, cost, summaries, ids, assigner):
        """
        One boolean per candidate link. Constraints: at most one successor and
        one predecessor per fragment, and for each team at most `max_per_team`
        chains present in any frame. A chain is present from its first to its
        last frame, so a link also holds its player through the gap. The count
        in frame t is therefore (fragments of the team alive at t) plus
        (chosen links of the team whose gap contains t).
        """
        from ortools.sat.python import cp_model

        n = cost.shape[0]
        scale = 1000
        limit = 2 * self.unmatched_cost
        edges = [(int(i), int(j)) for i, j in zip(*np.where(cost < limit))]
        if not edges:
            self.report["cpsat_status"] = "no candidate links"
            return []

        model = cp_model.CpModel()
        x = {e: model.NewBoolVar(f"x_{e[0]}_{e[1]}") for e in edges}

        for i in range(n):
            out_i = [x[e] for e in edges if e[0] == i]
            in_i = [x[e] for e in edges if e[1] == i]
            if len(out_i) > 1:
                model.Add(sum(out_i) <= 1)
            if len(in_i) > 1:
                model.Add(sum(in_i) <= 1)

        n_concurrency = 0
        if self.max_per_team is not None and assigner is not None:
            teams = [assigner.get_team(ids[i]) for i in range(n)]
            start = [summaries[ids[i]]["start_frame"] for i in range(n)]
            end = [summaries[ids[i]]["end_frame"] for i in range(n)]

            alive = {}                       # (team, frame) -> fragments alive
            for i in range(n):
                if teams[i] is None:
                    continue
                for t in range(start[i], end[i] + 1):
                    alive[(teams[i], t)] = alive.get((teams[i], t), 0) + 1

            spanning = {}                    # (team, frame) -> link variables
            for (i, j) in edges:
                team = teams[i] if teams[i] is not None else teams[j]
                if team is None:
                    continue
                for t in range(end[i] + 1, start[j]):
                    spanning.setdefault((team, t), []).append(x[(i, j)])

            for key, variables in spanning.items():
                room = max(self.max_per_team, alive.get(key, 0)) - alive.get(key, 0)
                if len(variables) > room:
                    model.Add(sum(variables) <= room)
                    n_concurrency += 1

        model.Minimize(sum(int(round((cost[i, j] - limit) * scale)) * x[(i, j)]
                           for (i, j) in edges))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.cpsat_seconds
        solver.parameters.num_workers = 4
        status = solver.Solve(model)
        self.report["cpsat_status"] = solver.StatusName(status)
        self.report["concurrency_constraints"] = n_concurrency
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return []
        return [e for e in edges if solver.Value(x[e])]
