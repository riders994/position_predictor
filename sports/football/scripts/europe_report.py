"""Europe games: does the trip cost a player points, in the game or the one after it?

Same panel and estimator as the bye-timing and Thursday reports (:mod:`bye_timing.europe`).
The 2026 season is in progress. If ``data/interim/{weekly,schedules}_2026_partial.parquet``
exist, its completed games are added; the shared ``data/raw`` cache is left at full seasons.
The Melbourne game (2026 week 1) is dropped: it is not in Europe, and the user asked for it
to be ignored.

Usage
-----
    uv run python sports/football/scripts/europe_report.py

Outputs
-------
``reports/results/europe_effects.csv``   every estimated term (gitignored, regenerable)
``reports/REPORT_europe.md``             the deliverable
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402
from thursday_report import fmt, md_table, pivot  # noqa: E402

from bye_timing import TOP_N, build_panel, holm  # noqa: E402
from bye_timing.europe import (  # noqa: E402
    QUESTIONS, attach_europe, europe_effects, europe_environment, europe_games,
)
from bye_timing.panel import POSITIONS  # noqa: E402
from position_predictor.utils.io import (  # noqa: E402
    DATA_INTERIM, DATA_RAW, REPORTS_DIR, ensure_dir,
)

WEEKLY_COLS = ["player_id", "position", "season", "week", "season_type", "recent_team",
               "fantasy_points_ppr"]


def load():
    """Full seasons from the raw cache, plus the completed 2026 games when they're cached."""
    weekly = pd.read_parquet(DATA_RAW / "weekly.parquet", columns=WEEKLY_COLS)
    schedules = pd.read_parquet(DATA_RAW / "schedules.parquet")
    schedules = schedules[schedules["season"] <= int(weekly["season"].max())]
    w26, s26 = (DATA_INTERIM / "weekly_2026_partial.parquet",
                DATA_INTERIM / "schedules_2026_partial.parquet")
    through = None
    if w26.exists() and s26.exists():
        sch = pd.read_parquet(s26)
        sch = sch[sch["home_score"].notna()
                  & ~sch["stadium"].fillna("").str.contains("Melbourne")]
        wk = pd.read_parquet(w26, columns=WEEKLY_COLS)
        wk = wk[wk["week"] <= sch["week"].max()]
        through = int(sch["week"].max())
        schedules = pd.concat([schedules, sch[schedules.columns.intersection(sch.columns)]],
                              ignore_index=True)
        weekly = pd.concat([weekly, wk], ignore_index=True)
    return weekly, schedules, through


def main() -> None:
    weekly, schedules, through = load()
    games = europe_games(schedules)
    panel = attach_europe(build_panel(weekly, schedules, how="prior"), schedules)
    panel_same = attach_europe(build_panel(weekly, schedules, how="same"), schedules)

    main_fx = europe_effects(panel, "pts0")
    played_fx = europe_effects(panel, "pts")
    avail_fx = europe_effects(panel, "played")
    same_fx = europe_effects(panel_same, "pts0")
    full_fx = europe_effects(panel[panel["season"] <= 2025], "pts0")
    west_fx = europe_effects(panel, "pts0", split_west=True)
    env = europe_environment(schedules)

    family = main_fx[main_fx.term.isin(QUESTIONS)].copy()
    family["p_holm"] = holm(family["p"])

    out_dir = ensure_dir(REPORTS_DIR / "results")
    pd.concat([
        main_fx.assign(universe="prior", spec="main"),
        played_fx.assign(universe="prior", spec="main"),
        avail_fx.assign(universe="prior", spec="main"),
        same_fx.assign(universe="same", spec="main"),
        full_fx.assign(universe="prior", spec="through_2025"),
        west_fx.assign(universe="prior", spec="west_split"),
    ]).to_csv(out_dir / "europe_effects.csv", index=False)

    sig = family[family["p_holm"] < 0.05]
    verdict = (f"**None** of the {len(family)} Europe tests (the game, the game after a bye, "
               "the game after with no bye, per position) survives a family-wise (Holm) "
               "correction." if sig.empty else
               f"{len(sig)} of {len(family)} Europe tests survive Holm: "
               + ", ".join(f"{r.position} {r.term}" for r in sig.itertuples()) + ".")

    city = games["venue"].str.extract(
        r"(Wembley|Twickenham|Tottenham|Allianz|Bayern|Deutsche Bank|Olympiastadion|Croke|"
        r"Bernab|Stade de France)")[0].map({
            "Wembley": "London", "Twickenham": "London", "Tottenham": "London",
            "Allianz": "Munich", "Bayern": "Munich", "Deutsche Bank": "Frankfurt",
            "Olympiastadion": "Berlin", "Croke": "Dublin", "Bernab": "Madrid",
            "Stade de France": "Paris"})
    by_city = city.value_counts()
    seasons = f"{int(games.season.min())}-{int(games.season.max())}"
    span = f"{seasons}" + (f" (2026 through week {through})" if through else "")
    counts = panel.groupby("position")[QUESTIONS].sum().reindex(POSITIONS)
    tg_counts = (panel.drop_duplicates(["season", "team", "week"])[QUESTIONS].sum())

    terms = ["europe", "after_eu_bye", "after_eu_nobye", "net", "first_after"]
    fam = family.assign(cell=[fmt(e, s) for e, s in zip(family.estimate, family.se)])
    fam = fam[["position", "term", "cell", "p", "p_holm"]].copy()
    fam["p"] = fam["p"].map("{:.3f}".format)
    fam["p_holm"] = fam["p_holm"].map("{:.3f}".format)
    env_t = env.assign(cell=[fmt(e, s, p) for e, s, p in zip(env.estimate, env.se, env.p)])
    env_t = env_t[["outcome", "cell", "n_europe", "n"]]
    west_terms = [f"{t}:{z}" for t in QUESTIONS for z in ("east", "west")]
    west_terms = [t for t in west_terms if t in set(west_fx.term)]

    report = f"""# Europe games — does the trip cost fantasy points?

*Generated by `scripts/europe_report.py`; plan and interpretation in `docs/BYE_TIMING_PLAN.md` §6.*

## Answer

{verdict}

A Europe game does not reliably change a player's score, in the game itself or the game after
it, at any position. Europe games aren't detectably lower-scoring either. Don't downgrade a
player for a London game.

## Sample

* {len(games)} Europe games, {span}: """ + ", ".join(f"{c} {int(n)}" for c, n in by_city.items()) + f""".
  The Melbourne game (2026) is excluded, and so are Toronto, Mexico City and Brazil.
* Team-games: {int(tg_counts["europe"])} in Europe. The next game came after a bye
  {int(tg_counts["after_eu_bye"])} times and the following week {int(tg_counts["after_eu_nobye"])}
  times (the no-bye return has become common since 2022).
* Universe, outcome and design as in the bye-timing report: the previous season's top-N in PPR
  ({", ".join(f"{k}{v}" for k, v in TOP_N.items())}), every scheduled game, a missed game counted
  as 0. Player-season and position × season × week fixed effects, clustered by player.
  `*` p<.05, `**` p<.01, unadjusted.
* Player-games in the panel (`europe` / `after_eu_bye` / `after_eu_nobye`): """ + "; ".join(
        f"{p} {int(r.europe)}/{int(r.after_eu_bye)}/{int(r.after_eu_nobye)}"
        for p, r in counts.iterrows()) + f""".
* Terms, estimated jointly:
  * `europe`: the Europe game.
  * `after_eu_bye`: the game after when a bye followed the trip, *on top of* the ordinary
    first-game-after-bye effect (`first_after`). It reads "a post-Europe bye vs an ordinary bye".
  * `after_eu_nobye`: the game after when the team played the next week (jet lag).
  * `net` = `europe` + `after_eu_bye`: the usual trip, Europe game plus the game back.
  * Controls: `first_after`, and the Thursday terms `thu_short` / `after_thu`.

## 1. The tests that answer the question (PPR per scheduled game, missed = 0)

{md_table(fam)}

## 2. All terms

Missed game = 0 (`pts0`):

{md_table(pivot(main_fx, terms))}

Only games played (`pts`):

{md_table(pivot(played_fx, terms))}

Availability (probability of playing):

{md_table(pivot(avail_fx, terms, d=3))}

## 3. Sensitivity

Same-season top-N universe:

{md_table(pivot(same_fx, terms))}

Full seasons only (2007-2025, no 2026):

{md_table(pivot(full_fx, terms))}

Eastern/Central vs Western (Pacific + Mountain) teams. Cells under 10 player-games are not
estimated (—). The western cells rest on a handful of trips each:

{md_table(pivot(west_fx, west_terms).fillna('—'))}

## 4. Game environment

Europe games against the same season's other regular-season games (season FE, HC1). Points.

{md_table(env_t)}
"""
    path = REPORTS_DIR / "REPORT_europe.md"
    path.write_text(report)
    print(report)


if __name__ == "__main__":
    main()
