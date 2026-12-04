#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout (make.fun program/v1).

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure standard library, deterministic, no network.

How it works (fitted on the 12 public practice snapshots, three of each
week kind; leave-one-snapshot-out mean score 0.60 at the 0.4 bar, 9/12
practice snapshots passed):

1.  Score every eligible game (visits < 25,000) with a logistic model.
    The strongest signals are *sustained* growth: the log-slope of daily
    visits split into halves over the nonzero days, taking the smaller
    half-slope, so a game must be rising in both halves. A one-day spike
    that fades (flat base + terminal jump) gets a huge all-window slope
    but a flat or negative half-slope, so it is discounted; the same goes
    for launch ramps that flatten after a few days. Other features: the
    spike size (max of last 3 days vs median of the first 11 days),
    the biggest single-day jump, the last day vs the window max (decay),
    the spike-free projected coverage (trend level from a fit on the
    first 11 days x 30 days vs visits still needed to reach 100,000),
    favorites share and session length (winsorized staying-power hints),
    and how much history the game has.
2.  Week context: the platform drift of established games, how many
    games look strong, and the 90th percentile slope shift the model's
    probabilities, because a viral week has many more breakouts than a
    quiet one.
3.  List length is chosen by maximizing the expected NDCG-like score:
    each candidate pick is kept only while its probability beats the
    running expected score, so quiet weeks get short lists (a wrong pick
    costs more than a missing pick when few games break out) and viral
    weeks get the full ten. When the week looks like a no-breakout week
    (few strong games, established games drifting down, no confident
    pick), the answer is the empty list -- the only answer that scores
    on such a week.
"""

import json
import math
import os
import sys

# Fitted logistic-regression weights (L2=30, trained on all 12 practice
# snapshots). W[0] is the intercept; MU/SD standardize the 16 features
# in X below, in the same order.
W = [-4.722727, 0.101135, 0.375769, 0.120136, -0.268023, 0.126117,
     0.194023, 0.266142, 0.210474, -0.418933, 0.424029, 0.322866,
     0.226025, -0.030769, 0.089539, 0.279102, 0.249518]
MU = [-0.246604, -0.20273, 0.209534, 0.612685, 0.427484, 0.016399,
      0.677333, 0.090713, 3.36269, 0.936619, 0.517641, 0.685908,
      0.852258, 1.085661, 2.204657, 1.417064]
SD = [0.95573, 0.712907, 0.957453, 0.830737, 0.724704, 0.490102,
      0.269529, 0.138747, 1.656118, 0.325425, 0.277384, 0.362624,
      0.287697, 0.160719, 1.228504, 0.560202]

# NDCG-style rank weights: rank i (1-based) earns 1 / log2(i + 1).
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def loglin_fit(xs, ys):
    """Least-squares slope and intercept of ys against xs."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        num += (x - mx) * (y - my)
        den += (x - mx) * (x - mx)
    slope = num / den if den else 0.0
    return slope, my - slope * mx


def game_features(g):
    """Spike-aware features for one game record."""
    dv = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    nz = [(i, v) for i, v in enumerate(dv) if v > 0]
    vals = [v for _, v in nz]
    n_nz = len(nz)
    need = BREAKOUT_VISITS - visits

    if n_nz >= 2:
        ls_all, icpt = loglin_fit([i for i, _ in nz],
                                  [math.log(v) for _, v in nz])
    else:
        ls_all = 0.0
        icpt = math.log(vals[0]) if vals else 0.0

    # Sustained slope: split the nonzero days in halves and take the
    # smaller half-slope. A steady grower rises in both halves; a spike
    # or a launch ramp does not.
    if n_nz >= 4:
        half = n_nz // 2
        h1 = nz[:half]
        h2 = nz[half:]
        ls_h1, _ = loglin_fit([i for i, _ in h1],
                              [math.log(v) for _, v in h1])
        ls_h2, _ = loglin_fit([i for i, _ in h2],
                              [math.log(v) for _, v in h2])
        sustained = min(ls_h1, ls_h2)
    elif n_nz >= 2:
        sustained = ls_all
    else:
        sustained = 0.0

    # Trend level at day 13 from a fit on the first 11 days only, so a
    # terminal spike cannot inflate the projected level.
    early = [(i, v) for i, v in nz if i < 11]
    if len(early) >= 2:
        ls_early, icpt_e = loglin_fit(
            [i for i, _ in early], [math.log(v) for _, v in early])
    else:
        ls_early, icpt_e = ls_all, icpt
    trend_level = math.exp(icpt_e + ls_early * 13)

    jump = 1.0
    for (i1, v1), (i2, v2) in zip(nz, nz[1:]):
        if i2 == i1 + 1 and v1 >= 10 and v2 / v1 > jump:
            jump = v2 / v1

    early_vals = [v for i, v in nz if i < 11]
    med_early = (sorted(early_vals)[len(early_vals) // 2]
                 if early_vals else 0)
    spike_ratio = (max(dv[-3:]) / med_early) if med_early > 0 else 1.0

    if len(vals) >= 6:
        mom = (sum(vals[-3:]) / 3.0) / (sum(vals[-6:-3]) / 3.0)
    elif len(vals) >= 2:
        mom = vals[-1] / vals[0] if vals[0] > 0 else 1.0
    else:
        mom = 1.0

    r3 = sum(dv[-3:]) / 3.0
    fav = (g.get("favorites") or 0) / visits if visits else 0.0
    mx = max(vals) if vals else 0
    decay = (vals[-1] / mx) if mx > 0 else 1.0

    return {
        "id": g.get("id"),
        "sustained": clip(sustained, -0.2, 0.4),
        "ls_early": clip(ls_early, -0.1, 0.4),
        "jump": min(jump, 30.0),
        "spike_ratio": min(spike_ratio, 30.0),
        "mom": clip(mom, 0.2, 5.0),
        "decay": clip(decay, 0.0, 1.0),
        "trend_level": trend_level,
        "cover_trend": (trend_level * 30.0 / need) if need > 0 else 0.0,
        "reqM_trend": (need / (30.0 * trend_level)
                       if trend_level > 0 else 99.0),
        "fav": min(fav, 0.12),
        "sess": min(g.get("avg_session_min") or 0.0, 30.0),
        "n_nz": n_nz,
    }


def week_features(games, feats):
    """Week-kind context from the whole snapshot.

    drift_est: established games' (visits >= 25,000) total daily visits,
    last 7 days over first 7 days -- up in viral weeks, down in quiet
    and no-breakout weeks. strong: how many eligible games both grow
    steadily and are still rising. p90_ls: 90th percentile early slope.
    """
    est = [g for g in games if (g.get("visits") or 0) >= ELIGIBLE_VISITS]

    def drift(gs):
        a = sum(sum((g.get("daily_visits") or [])[:7]) for g in gs)
        b = sum(sum((g.get("daily_visits") or [])[-7:]) for g in gs)
        return b / a if a else 0.0

    strong = 0
    slopes = []
    for f in feats:
        slopes.append(f["ls_early"])
        g = f["_game"]
        vals = [v for v in (g.get("daily_visits") or []) if v > 0]
        if len(vals) >= 6:
            late = sum(vals[-3:]) / 3.0
            mid = sum(vals[-6:-3]) / 3.0
            if f["ls_early"] > 0.10 and late >= mid:
                strong += 1
    slopes.sort()
    p90 = slopes[int(0.9 * len(slopes))] if slopes else 0.0
    return {"drift_est": drift(est), "strong": strong, "p90_ls": p90}


def feature_vector(f, wk):
    """The 16 model features (plus intercept handled by the caller)."""
    trust = min(f["n_nz"], 14) / 14.0
    return [
        f["sustained"] * 10.0,
        f["sustained"] * 10.0 * trust,
        f["ls_early"] * 10.0,
        math.log(max(f["jump"], 1.0)),
        math.log(max(f["spike_ratio"], 1.0)),
        math.log(max(f["mom"], 0.2)),
        f["decay"],
        math.log1p(f["cover_trend"]),
        math.log(max(f["reqM_trend"], 0.05)),
        math.log(max(f["trend_level"], 1.0)) / 5.0,
        f["fav"] * 10.0,
        f["sess"] / 20.0,
        trust,
        wk["drift_est"],
        math.log1p(wk["strong"]),
        wk["p90_ls"] * 10.0,
    ]


def breakout_probability(f, wk):
    x = feature_vector(f, wk)
    z = W[0]
    for wi, xi, mui, sdi in zip(W[1:], x, MU, SD):
        z += wi * (xi - mui) / sdi
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def choose_ranked(scored, wk):
    """Pick the list length that maximizes the expected score.

    scored: [(game_id, probability)] sorted by probability desc.
    Empty list wins when the week looks like a no-breakout week:
    few strong games, established games drifting down, and no
    confident pick -- any pick on such a week scores 0.
    """
    if not scored:
        return []
    top_p = scored[0][1]
    if wk["strong"] <= 7 and wk["drift_est"] < 1.0 and top_p < 0.5:
        return []
    b_hat = sum(p for _, p in scored)
    p_none = math.exp(-b_hat)
    best_k = 0
    best_e = p_none
    for k in range(1, min(10, len(scored)) + 1):
        b_int = int(round(b_hat))
        n = min(max(k, b_int), 10)
        e = sum(scored[i][1] * RANK_W[i] for i in range(k))
        e /= sum(RANK_W[:n])
        if e > best_e:
            best_e = e
            best_k = k
    return [gid for gid, _ in scored[:best_k]]


def rank_snapshot(snap):
    games = snap.get("games") or []
    feats = []
    for g in games:
        if (g.get("visits") or 0) < ELIGIBLE_VISITS:
            f = game_features(g)
            f["_game"] = g
            feats.append(f)
    wk = week_features(games, feats)
    scored = []
    for f in feats:
        scored.append((f["id"], breakout_probability(f, wk)))
    # Sort by probability desc, id asc for a deterministic tie-break.
    scored.sort(key=lambda t: (-t[1], t[0]))
    return choose_ranked(scored, wk)


def find_input():
    """Locate the snapshot: argv[1] if given, else the single *.in in
    /input (the grader mounts exactly one case there)."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    in_dir = "/input"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in /input")
    return os.path.join(in_dir, names[0]), None


def main():
    in_path, _ = find_input()
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)

    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    else:
        case_id = os.path.basename(in_path)
        if case_id.endswith(".in"):
            case_id = case_id[:-3]
        out_path = os.path.join("/output", case_id + ".out")
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
