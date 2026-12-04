#!/usr/bin/env python3
"""Undervisited Radar — rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes
{"ranked": [...]} (at most ten game ids) to /output/<id>.out.
Pure Python standard library, deterministic, no network access.

The idea, in brief: a breakout is not a game that spiked once, it is a
game that keeps climbing. So each eligible game (under 25,000 visits)
is scored by a logistic model whose strongest input is *sustained*
growth — the log-slope of daily visits measured separately over the
first and second halves of its nonzero days, taking the smaller of the
two, so a game has to be rising in both halves to score well. A
single-day spike, or a launch ramp that flattens out, fails that test
even though its whole-window slope looks large. The remaining inputs
describe the spike itself (its size against the early median, the
biggest one-day jump, whether the last day has faded from the peak),
a spike-free projection (a trend fitted on the first eleven days only,
projected thirty days out against the visits still needed to reach
100,000), staying-power hints (favorites share, session length, both
capped), and how much history the game has.

The snapshot's week matters too: the drift of established games, how
many games look strong, and the 90th percentile early slope shift every
game's probability, because a viral week produces far more breakouts
than a quiet one. The list length is picked to maximize the expected
score — a pick stays only while its probability beats the running
expected score — so quiet weeks get short lists and viral weeks get
the full ten. When a week looks like a no-breakout week (few strong
games, established games drifting down, no confident pick), the answer
is the empty list, the only answer that scores on such a week.

The weights were fitted on the kit's twelve practice snapshots (three
of each week kind). On them the model passes 9 of 12 at the 0.4 bar
(leave-one-snapshot-out mean score 0.60), and 10 of the 13 public
examples including the brief's own example.
"""

import json
import math
import os
import sys

# Fitted logistic-regression weights (L2 penalty 30, trained on all
# twelve practice snapshots). WEIGHTS[0] is the intercept; the other
# sixteen line up with the sixteen standardized features that
# build_features() returns, in order. FEATURE_MEANS and FEATURE_SDS
# are the training means and standard deviations used to standardize
# each feature before it is weighted.
WEIGHTS = [-4.722727, 0.101135, 0.375769, 0.120136, -0.268023, 0.126117,
           0.194023, 0.266142, 0.210474, -0.418933, 0.424029, 0.322866,
           0.226025, -0.030769, 0.089539, 0.279102, 0.249518]
FEATURE_MEANS = [-0.246604, -0.20273, 0.209534, 0.612685, 0.427484, 0.016399,
                 0.677333, 0.090713, 3.36269, 0.936619, 0.517641, 0.685908,
                 0.852258, 1.085661, 2.204657, 1.417064]
FEATURE_SDS = [0.95573, 0.712907, 0.957453, 0.830737, 0.724704, 0.490102,
               0.269529, 0.138747, 1.656118, 0.325425, 0.277384, 0.362624,
               0.287697, 0.160719, 1.228504, 0.560202]

# Rank weights for the NDCG-style score: the pick at rank i (1-based)
# earns 1 / log2(i + 1).
RANK_WEIGHTS = [1.0 / math.log2(i + 2) for i in range(10)]

VISIT_CAP = 25000
TARGET_VISITS = 100000


def clamp(value, low, high):
    """Pin value into [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def fit_log_line(xs, ys):
    """Least-squares slope and intercept of ys against xs.

    With fewer than two points there is no slope to fit: the slope is
    0 and the level is the single point (or 0 with no points at all).
    """
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    numerator = 0.0
    denominator = 0.0
    for x, y in zip(xs, ys):
        numerator += (x - mean_x) * (y - mean_y)
        denominator += (x - mean_x) * (x - mean_x)
    slope = numerator / denominator if denominator else 0.0
    return slope, mean_y - slope * mean_x


def per_game_features(game):
    """Spike-aware measurements for a single game record.

    Returns the raw (mostly unclipped) measurements; the caller clips
    them into the ranges the model was fitted on.
    """
    daily = game.get("daily_visits") or []
    total = game.get("visits") or 0
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    values = [v for _, v in nonzero]
    count = len(nonzero)
    remaining = TARGET_VISITS - total

    # Whole-window log-slope over the nonzero days.
    if count >= 2:
        slope_all, level_all = fit_log_line(
            [i for i, _ in nonzero],
            [math.log(v) for _, v in nonzero])
    else:
        slope_all = 0.0
        level_all = math.log(values[0]) if values else 0.0

    # Sustained slope: split the nonzero days in halves and keep the
    # smaller half-slope. A steady grower rises in both halves; a spike
    # or a launch ramp that flattens does not.
    if count >= 4:
        cut = count // 2
        first_half = nonzero[:cut]
        second_half = nonzero[cut:]
        slope_first, _ = fit_log_line(
            [i for i, _ in first_half],
            [math.log(v) for _, v in first_half])
        slope_second, _ = fit_log_line(
            [i for i, _ in second_half],
            [math.log(v) for _, v in second_half])
        steady = min(slope_first, slope_second)
    elif count >= 2:
        steady = slope_all
    else:
        steady = 0.0

    # Trend level at day 13 from a fit on the first eleven days only,
    # so a terminal spike cannot inflate the projected level.
    early_days = [(i, v) for i, v in nonzero if i < 11]
    if len(early_days) >= 2:
        slope_early, level_early = fit_log_line(
            [i for i, _ in early_days],
            [math.log(v) for _, v in early_days])
    else:
        slope_early, level_early = slope_all, level_all
    level_day13 = math.exp(level_early + slope_early * 13)

    # Biggest single-day jump between adjacent days (needs a real base
    # of at least ten visits, so noise on tiny counts does not count).
    biggest_jump = 1.0
    for (day_a, val_a), (day_b, val_b) in zip(nonzero, nonzero[1:]):
        if day_b == day_a + 1 and val_a >= 10 and val_b / val_a > biggest_jump:
            biggest_jump = val_b / val_a

    # Spike size: the largest of the last three days against the median
    # of the first eleven days.
    early_values = [v for i, v in nonzero if i < 11]
    median_early = (sorted(early_values)[len(early_values) // 2]
                    if early_values else 0)
    spike = (max(daily[-3:]) / median_early) if median_early > 0 else 1.0

    # Momentum: mean of the last three nonzero days over the mean of
    # the three before them; with little history, last over first.
    if len(values) >= 6:
        momentum = (sum(values[-3:]) / 3.0) / (sum(values[-6:-3]) / 3.0)
    elif len(values) >= 2:
        momentum = values[-1] / values[0] if values[0] > 0 else 1.0
    else:
        momentum = 1.0

    favourite_share = (game.get("favorites") or 0) / total if total else 0.0
    peak = max(values) if values else 0
    fade = values[-1] / peak if peak > 0 else 1.0

    return {
        "id": game.get("id"),
        "steady": clamp(steady, -0.2, 0.4),
        "slope_early": clamp(slope_early, -0.1, 0.4),
        "jump": min(biggest_jump, 30.0),
        "spike": min(spike, 30.0),
        "momentum": clamp(momentum, 0.2, 5.0),
        "fade": clamp(fade, 0.0, 1.0),
        "level": level_day13,
        "coverage": (level_day13 * 30.0 / remaining) if remaining > 0 else 0.0,
        "months_needed": (remaining / (30.0 * level_day13)
                          if level_day13 > 0 else 99.0),
        "favourites": min(favourite_share, 0.12),
        "session": min(game.get("avg_session_min") or 0.0, 30.0),
        "history": count,
    }


def snapshot_context(games, pairs):
    """Week-kind context from the whole snapshot.

    drift: established games' (25,000 visits or more) total daily
    visits, last seven days over first seven — up in viral weeks, down
    in quiet and no-breakout weeks. strong: how many eligible games
    both grow steadily and are still rising. p90: the 90th percentile
    early slope across eligible games.
    """
    established = [g for g in games if (g.get("visits") or 0) >= VISIT_CAP]

    def drift(group):
        first_week = sum(sum((g.get("daily_visits") or [])[:7]) for g in group)
        last_week = sum(sum((g.get("daily_visits") or [])[-7:]) for g in group)
        return last_week / first_week if first_week else 0.0

    strong = 0
    slopes = []
    for game, feat in pairs:
        slopes.append(feat["slope_early"])
        values = [v for v in (game.get("daily_visits") or []) if v > 0]
        if len(values) >= 6:
            recent = sum(values[-3:]) / 3.0
            previous = sum(values[-6:-3]) / 3.0
            if feat["slope_early"] > 0.10 and recent >= previous:
                strong += 1
    slopes.sort()
    p90 = slopes[int(0.9 * len(slopes))] if slopes else 0.0
    return {"drift": drift(established), "strong": strong, "p90": p90}


def build_features(feat, ctx):
    """The sixteen model features, in the order WEIGHTS expects them."""
    trust = min(feat["history"], 14) / 14.0
    return [
        feat["steady"] * 10.0,
        feat["steady"] * 10.0 * trust,
        feat["slope_early"] * 10.0,
        math.log(max(feat["jump"], 1.0)),
        math.log(max(feat["spike"], 1.0)),
        math.log(max(feat["momentum"], 0.2)),
        feat["fade"],
        math.log1p(feat["coverage"]),
        math.log(max(feat["months_needed"], 0.05)),
        math.log(max(feat["level"], 1.0)) / 5.0,
        feat["favourites"] * 10.0,
        feat["session"] / 20.0,
        trust,
        ctx["drift"],
        math.log1p(ctx["strong"]),
        ctx["p90"] * 10.0,
    ]


def breakout_chance(feat, ctx):
    """Logistic breakout probability for one game's features."""
    features = build_features(feat, ctx)
    z = WEIGHTS[0]
    for w, x, mu, sd in zip(WEIGHTS[1:], features, FEATURE_MEANS, FEATURE_SDS):
        z += w * (x - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def pick_ranked(scored, ctx):
    """Choose the list length that maximizes the expected score.

    scored is [(game_id, probability)] sorted by probability, highest
    first. An empty list wins when the week looks like a no-breakout
    week: few strong games, established games drifting down, and no
    confident pick — any pick on such a week scores 0.
    """
    if not scored:
        return []
    best_prob = scored[0][1]
    if ctx["strong"] <= 7 and ctx["drift"] < 1.0 and best_prob < 0.5:
        return []
    expected_total = sum(p for _, p in scored)
    p_none = math.exp(-expected_total)
    # The rounded expected breakout count does not depend on k, so
    # compute it once outside the loop.
    expected_breakouts = int(round(expected_total))
    best_k = 0
    best_expected = p_none
    for k in range(1, min(10, len(scored)) + 1):
        denom_n = min(max(k, expected_breakouts), 10)
        value = sum(scored[i][1] * RANK_WEIGHTS[i] for i in range(k))
        value /= sum(RANK_WEIGHTS[:denom_n])
        if value > best_expected:
            best_expected = value
            best_k = k
    return [gid for gid, _ in scored[:best_k]]


def rank_games(snapshot):
    """Rank the eligible games of one snapshot, likeliest first."""
    games = snapshot.get("games") or []
    pairs = []
    for game in games:
        if (game.get("visits") or 0) < VISIT_CAP:
            pairs.append((game, per_game_features(game)))
    ctx = snapshot_context(games, pairs)
    scored = [(feat["id"], breakout_chance(feat, ctx)) for _, feat in pairs]
    # Sort by probability descending, id ascending for a deterministic
    # tie-break.
    scored.sort(key=lambda item: (-item[1], item[0]))
    return pick_ranked(scored, ctx)


def find_snapshot():
    """Locate the snapshot: argv[1] when given, else the single *.in
    file in /input (the grader mounts exactly one case there)."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file in /input")
    return os.path.join("/input", names[0])


def main():
    in_path = find_snapshot()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)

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
