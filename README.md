# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ovokai/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ovokai/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A [make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) program/v1 entry (Python 3.13, pure standard library).

Given a snapshot of Roblox games (14 days of daily visits each), it ranks the
under-25,000-visit games most likely to pass 100,000 visits within the next
30 days.

## How it works

`main.py` reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` (at most 10 game ids) to `/output/<id>.out`.

1. **Sustained growth, not spikes.** Each eligible game is scored by a
   logistic model fitted on the kit's 12 practice snapshots. The key signal
   is the log-slope of daily visits measured separately over the first and
   second halves of its nonzero days, taking the smaller half-slope — a game
   must be rising in both halves. A one-day spike that fades (flat base +
   terminal jump) gets a huge whole-window slope but a flat or negative
   half-slope, so it is discounted, as are launch ramps that flatten after
   a few days.
2. **Spike-free projection.** The projected level comes from a fit on the
   first 11 days only, so a terminal spike cannot inflate it; the model
   compares 30 days at that level against the visits still needed to
   reach 100,000. Favorites share and session length (capped) add a
   staying-power hint.
3. **Week context.** Platform drift of established games, the count of
   strong-looking games, and the 90th-percentile slope shift the
   probabilities, because a viral week has many more breakouts than a
   quiet one.
4. **List length by expected score.** Picks are kept only while their
   probability beats the running expected NDCG-like score, so quiet weeks
   get short lists (a wrong pick costs more than a missing pick when few
   games break out) and viral weeks get the full ten. On a week that
   looks like a no-breakout week (few strong games, established games
   drifting down, no confident pick) the answer is the empty list — the
   only answer that scores on such a week.

## Practice results (kit checker, bar 0.4)

| case | score | | case | score | | case | score |
|------|-------|-|------|-------|-|------|-------|
| ex1  | 1.000 pass | | p05 | 0.494 pass | | p09 | 0.681 pass |
| p01  | 0.000 fail | | p06 | 0.225 fail | | p10 | 1.000 pass |
| p02  | 0.235 fail | | p07 | 0.650 pass | | p11 | 1.000 pass |
| p03  | 0.765 pass | | p08 | 0.870 pass | | p12 | 1.000 pass |
| p04  | 0.601 pass | | | | | | |

10 of 13 public examples pass (9 of 12 practice snapshots at the 0.4 bar;
leave-one-snapshot-out mean score 0.60). Runs are deterministic
(byte-identical outputs across runs) and take ~50 ms per snapshot, far
under the 2-second cap.
