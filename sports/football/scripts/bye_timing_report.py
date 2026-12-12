"""Bye timing: does an early or a late bye change how a player scores after it?

Builds the player × team-game panel, estimates the post-bye effects per position, and writes
the report. Everything is within-season and net of league-wide week effects — see
:mod:`bye_timing.effects`.

Usage
-----
    uv run python sports/football/scripts/bye_timing_report.py

Outputs
-------
``reports/results/bye_timing_effects.csv``   every estimated term (gitignored, regenerable)
``reports/REPORT_bye_timing.md``             the deliverable
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from bye_timing import (  # noqa: E402
    BUCKETS, TOP_N, build_panel, event_study, holm, playoff_window, rest_bump, team_byes,
)
from bye_timing.panel import POSITIONS  # noqa: E402
from position_predictor.utils.io import DATA_RAW, REPORTS_DIR, ensure_dir  # noqa: E402

WEEKLY_COLS = ["player_id", "position", "season", "week", "season_type", "recent_team",
               "fantasy_points_ppr"]


def fmt(est: float, se: float, p: float | None = None) -> str:
    star = "" if p is None else ("**" if p < 0.01 else "*" if p < 0.05 else "")
    return f"{est:+.2f} ({se:.2f}){star}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def pivot(res: pd.DataFrame, terms) -> pd.DataFrame:
    res = res.copy()
    res["cell"] = [fmt(e, s, p) for e, s, p in zip(res.estimate, res.se, res.p)]
    t = res.pivot(index="position", columns="term", values="cell").reindex(POSITIONS)
    return t[list(terms)].reset_index()


def main() -> None:
    schedules = pd.read_parquet(DATA_RAW / "schedules.parquet")
    weekly = pd.read_parquet(DATA_RAW / "weekly.parquet", columns=WEEKLY_COLS)
    schedules = schedules[schedules["season"] <= int(weekly["season"].max())]

    byes = team_byes(schedules)
    panel = build_panel(weekly, schedules, how="prior")
    panel_same = build_panel(weekly, schedules, how="same")

    slope = rest_bump(panel, "pts0", by="slope")
    slope_played = rest_bump(panel, "pts", by="slope")
    slope_avail = rest_bump(panel, "played", by="slope")
    slope_same = rest_bump(panel_same, "pts0", by="slope")
    bucket = rest_bump(panel, "pts0", by="bucket")
    events = event_study(panel, "pts0")
    per, pw = playoff_window(panel, "pts0")
    _, pw_same = playoff_window(panel_same, "pts0")

    # The family the question is about: every "does it depend on bye week?" term.
    family = pd.concat([slope[slope.term.str.endswith("_x_week")], pw], ignore_index=True)
    family["p_holm"] = holm(family["p"])

    out_dir = ensure_dir(REPORTS_DIR / "results")
    pd.concat([
        slope.assign(spec="slope", universe="prior"),
        slope_played.assign(spec="slope", universe="prior"),
        slope_avail.assign(spec="slope", universe="prior"),
        slope_same.assign(spec="slope", universe="same"),
        bucket.assign(spec="bucket", universe="prior"),
        events.drop(columns="rel").assign(spec="event", universe="prior"),
        pw.assign(spec="playoff", universe="prior"),
        pw_same.assign(spec="playoff", universe="same"),
    ]).to_csv(out_dir / "bye_timing_effects.csv", index=False)

    n_ps = panel.groupby("position")["player_season"].nunique().reindex(POSITIONS)
    seasons = f"{int(panel.season.min())}-{int(panel.season.max())}"
    bye_dist = byes.bye.value_counts().sort_index()

    sig = family[family["p_holm"] < 0.05]
    verdict = ("**None** of the {} bye-week-dependence tests survives a family-wise (Holm) "
               "correction.".format(len(family)) if sig.empty else
               "{} of {} bye-week-dependence tests survive Holm: {}.".format(
                   len(sig), len(family), ", ".join(f"{r.position} {r.term}"
                                                    for r in sig.itertuples())))

    bucket_terms = [f"{k}:{b}" for b in BUCKETS for k in ("first_after", "post")]
    pw_tab = (per.groupby(["position", "bucket"], observed=True)["diff_net"]
                 .agg(["mean", "sem", "count"]).reset_index())
    pw_tab["cell"] = [f"{m:+.2f} ({s:.2f}), n={n}" for m, s, n in
                      zip(pw_tab["mean"], pw_tab["sem"], pw_tab["count"])]
    pw_tab = (pw_tab.pivot(index="position", columns="bucket", values="cell")
                    .reindex(POSITIONS)[BUCKETS].reset_index())
    ev = events.copy()
    ev["cell"] = [fmt(e, s, p) for e, s, p in zip(ev.estimate, ev.se, ev.p)]
    ev = ev.pivot(index="position", columns="rel", values="cell").reindex(POSITIONS).reset_index()
    ev.columns = ["position"] + [f"{c:+d}" for c in ev.columns[1:]]

    fam = family.assign(cell=[fmt(e, s) for e, s in zip(family.estimate, family.se)])
    fam = fam[["position", "term", "cell", "p", "p_holm", "n"]].copy()
    fam["p"] = fam["p"].map("{:.3f}".format)
    fam["p_holm"] = fam["p_holm"].map("{:.3f}".format)

    report = f"""# Bye timing — does an early or a late bye change post-bye scoring?

*Generated by `scripts/bye_timing_report.py`; plan and interpretation in `docs/BYE_TIMING_PLAN.md`.*

## Answer

{verdict}

When a player's bye falls makes no reliable difference to how he scores after it, at any
position. The bye week itself costs every player the same one game. Draft on the player, and use
bye week at most as a late tiebreaker, for roster construction (avoid stacking starters on the
same week) rather than for performance.

## Sample

* Seasons {seasons} (32 teams, one bye each). Byes by week: """ + ", ".join(
        f"wk{int(k)}={int(v)}" for k, v in bye_dist.items()) + f""" (team-seasons).
* Universe: player-seasons that were top-N at their position in full-PPR points the **previous**
  season ({", ".join(f"{k}{v}" for k, v in TOP_N.items())}), one team all season.
  Player-seasons: {", ".join(f"{p} {int(n)}" for p, n in n_ps.items())}.
  Rows: {len(panel):,} scheduled team-games.
* Outcome: PPR points per scheduled team-game, **a missed game counted as 0** (`pts0`), which
  is what a fantasy roster gets. Results conditional on playing (`pts`) and on availability
  (`played`) are in the CSV.
* Every estimate is within player-season and net of position × season × week means, with
  standard errors clustered by player. `*` p<.05, `**` p<.01, unadjusted.

## 1. Does the bye-week dependence exist? (the tests that answer the question)

`*_x_week` = change in the effect per week later the bye falls (centred on week 8).
`playoff_gap_x_week` = change, per week later the bye, in fantasy-playoff PPG minus the player's
own fantasy-regular-season PPG. Points per game.

{md_table(fam)}

## 2. Post-bye effects, slope form

`first_after` / `post` = the effect at a week-8 bye; the `_x_week` terms are the slopes above.

{md_table(pivot(slope, ["first_after", "first_after_x_week", "post", "post_x_week"]))}

Same, universe selected on the **same** season (sensitivity):

{md_table(pivot(slope_same, ["first_after", "first_after_x_week", "post", "post_x_week"]))}

Availability (probability of playing, same terms):

{md_table(pivot(slope_avail, ["first_after", "first_after_x_week", "post", "post_x_week"]))}

## 3. Post-bye effects by bucket (early ≤6, mid 7-9, late ≥10)

{md_table(pivot(bucket, bucket_terms))}

## 4. Event study around the bye, pooled over bye weeks

Games −3..+3 around the bye versus games further away. PPG.

{md_table(ev)}

## 5. Fantasy-playoff window

Playoff PPG (weeks 14-16 before 2021, 15-17 since) minus the player's own PPG over the fantasy
regular season before it, net of the position-season mean, by bye bucket.

{md_table(pw_tab)}

Same-season universe, per-week slope: """ + "; ".join(
        f"{r.position} {fmt(r.estimate, r.se, r.p)}" for r in pw_same.itertuples()) + "\n"

    path = REPORTS_DIR / "REPORT_bye_timing.md"
    path.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
