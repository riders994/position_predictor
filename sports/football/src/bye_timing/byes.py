"""Each team's bye week, from the regular-season schedule."""

from __future__ import annotations

import pandas as pd

from medstaff.data.teams import canonical_team

#: 32 teams and one bye per team from 2002 on. 1999-2001 had 31 teams, so every week someone
#: sat out and "bye" stretched from week 1 to week 17.
FIRST_SEASON = 2002


def team_games(schedules: pd.DataFrame) -> pd.DataFrame:
    """One row per (season, week, team) regular-season game the team was *scheduled* to play.

    Scores are not required, so an unplayed season still has a grid.
    """
    reg = schedules[schedules["game_type"] == "REG"]
    sides = [
        reg[["season", "week", side]].rename(columns={side: "team"})
        for side in ("home_team", "away_team")
    ]
    out = pd.concat(sides, ignore_index=True)
    out["team"] = out["team"].map(canonical_team)
    return out


def team_byes(schedules: pd.DataFrame, *, first_season: int = FIRST_SEASON) -> pd.DataFrame:
    """``season, team, bye, n_off`` — the bye is the team's **first** week without a game.

    ``n_off`` counts every week the team did not play. It is 1 everywhere from 2002 except
    2022 BUF and CIN, whose week-17 game was cancelled after it started and never rescheduled
    (it is absent from the schedule), so their bye is still their first off week.
    """
    games = team_games(schedules)
    games = games[games["season"] >= first_season]
    n_weeks = games.groupby("season")["week"].max()
    rows = []
    for (season, team), grp in games.groupby(["season", "team"]):
        off = sorted(set(range(1, int(n_weeks[season]) + 1)) - set(grp["week"]))
        if not off:
            continue
        rows.append((season, team, off[0], len(off)))
    return pd.DataFrame(rows, columns=["season", "team", "bye", "n_off"])


def fantasy_playoff_start(season) -> int:
    """First week of the standard three-week fantasy playoff.

    Weeks 14-16 through the 17-week era; weeks 15-17 once the NFL went to 18 weeks in 2021.
    Vectorises over a pandas Series.
    """
    if isinstance(season, pd.Series):
        return (season >= 2021).map({True: 15, False: 14})
    return 15 if season >= 2021 else 14
