"""Europe games: venue matching (three schedule conventions), the after-trip flags, the guard,
and recovery of planted effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_bye_timing import N_WEEKS, make_schedule
from test_thursday import with_rest

from bye_timing import build_panel
from bye_timing.europe import (
    attach_europe, europe_effects, europe_environment, europe_games, team_game_europe,
)


def game(season, week, away, home, *, stadium_id="XXX00", stadium="Home Field",
         location="Home", gametime="13:00", weekday="Sunday", gid=None):
    return dict(game_id=gid or f"{season}_{week}_{away}_{home}", season=season, week=week,
                game_type="REG", away_team=away, home_team=home, stadium_id=stadium_id,
                stadium=stadium, location=location, gametime=gametime, weekday=weekday)


def test_europe_games_three_conventions_and_exclusions():
    sched = pd.DataFrame([
        game(2015, 7, "BUF", "JAX", stadium_id="LON00", stadium="Wembley Stadium",
             location="Neutral", gametime="09:30"),                         # by id
        game(2025, 4, "MIN", "PIT", stadium_id="PIT00", stadium="Acrisure Stadium",
             location="Neutral", gametime="09:30"),                         # by 2025 list
        game(2026, 7, "PIT", "NO", stadium_id="NOR00", stadium="Stade de France",
             location="Neutral", gametime="09:30"),                         # by name
        game(2026, 1, "SF", "LA", stadium_id="LAX01", stadium="Melbourne Cricket Ground",
             location="Neutral", gametime="20:35", weekday="Thursday"),     # not Europe
        game(2022, 11, "SF", "ARI", stadium_id="MEX00", stadium="Azteca Stadium",
             location="Neutral", gametime="20:15", weekday="Monday"),       # not Europe
        game(2022, 11, "CLE", "BUF", stadium_id="DET00", stadium="Ford Field",
             location="Neutral"),                                           # snow game
    ])
    eu = europe_games(sched).set_index("season")
    assert sorted(eu.index) == [2015, 2025, 2026]
    assert eu.loc[2025, "venue"] == "Croke Park, Dublin"
    assert eu.loc[2026, "venue"] == "Stade de France"


def test_guard_rejects_an_unrecorded_morning_neutral_game():
    sched = pd.DataFrame([game(2027, 5, "AAA", "BBB", stadium="Somewhere Field",
                               location="Neutral", gametime="09:30")])
    with pytest.raises(ValueError, match="unflagged"):
        europe_games(sched)


def test_after_flags_split_on_bye():
    sched = pd.DataFrame([
        game(2023, 4, "ATL", "JAX", stadium_id="LON00", stadium="Wembley Stadium",
             location="Neutral", gametime="09:30"),
        game(2023, 5, "JAX", "BUF", stadium_id="LON02", stadium="Tottenham Stadium",
             location="Neutral", gametime="09:30"),
        game(2023, 5, "ATL", "WAS"),   # ATL straight back: no bye
        game(2023, 7, "JAX", "SEA"),   # JAX week-6 bye: back after a bye
        game(2023, 7, "BUF", "LV"),
    ])
    tg = team_game_europe(sched).set_index(["team", "week"])
    assert tg.loc[("JAX", 4), "europe"] == 1 and tg.loc[("JAX", 5), "europe"] == 1
    assert tg.loc[("JAX", 5), "after_eu_nobye"] == 1      # back-to-back Europe
    assert tg.loc[("ATL", 5), "after_eu_nobye"] == 1
    assert tg.loc[("JAX", 7), "after_eu_bye"] == 1
    assert tg.loc[("BUF", 7), "after_eu_bye"] == 1
    assert tg.loc[("SEA", 7), "west"] == 1 and tg.loc[("JAX", 7), "west"] == 0


def with_europe(schedule, seed=0):
    """Mark one Sunday game per season (week 6) as London; every team still has its own bye."""
    rng = np.random.default_rng(seed)
    s = with_rest(schedule, seed=seed)
    s["stadium_id"], s["stadium"], s["location"], s["gametime"] = "XXX00", "Home", "Home", "13:00"
    for season, idx in s[(s.week.isin([6, 9])) & (s.weekday == "Sunday")].groupby("season").groups.items():
        for i in rng.choice(list(idx), size=2, replace=False):
            s.loc[i, ["stadium_id", "stadium", "location", "gametime"]] = [
                "LON00", "Wembley Stadium", "Neutral", "09:30"]
    return s


def test_europe_effects_recover_planted_dip():
    sched = with_europe(make_schedule(range(2009, 2023), n_teams=16, seed=21), seed=22)
    tg = team_game_europe(sched)
    rng = np.random.default_rng(23)
    shock = {w: rng.normal(0, 2) for w in range(1, N_WEEKS + 1)}
    rows = []
    for r in tg.itertuples():
        for k in range(3):
            pts = 10 + 3 * k + shock[r.week] + rng.normal(0, 1) - 2.0 * r.europe
            rows.append(dict(player_id=f"{r.team}_{k}", position="WR", season=r.season,
                             week=r.week, season_type="REG", recent_team=r.team,
                             fantasy_points_ppr=pts))
    panel = attach_europe(build_panel(pd.DataFrame(rows), sched, how="same"), sched)
    res = europe_effects(panel, "pts").set_index("term")
    assert res.loc["europe", "estimate"] == pytest.approx(-2.0, abs=0.35)
    assert abs(res.loc["after_eu_nobye", "estimate"]) < 0.6
    assert res.loc["net", "estimate"] == pytest.approx(
        res.loc["europe", "estimate"] + res.loc["after_eu_bye", "estimate"])
    west = europe_effects(panel, "pts", split_west=True)
    assert not west.term.str.contains(":west").any()   # no western teams in the fixture
    env = europe_environment(sched)
    assert set(env.outcome) == {"total", "total_minus_line", "total_line"}
    assert (env.n_europe == 2 * 14).all()
