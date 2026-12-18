"""Thursday games: the rest flags, the merge onto the panel, and recovery of planted effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_bye_timing import N_WEEKS, make_schedule

from bye_timing import build_panel
from bye_timing.thursday import (
    attach_rest, game_environment, team_game_rest, thursday_effects, thursdays_per_team_season,
)


def with_rest(schedule: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Add weekday / rest / gameday / scores / lines. One game per week (from week 2) is a TNF."""
    rng = np.random.default_rng(seed)
    s = schedule.copy().reset_index(drop=True)
    s["weekday"] = "Sunday"
    s["home_rest"] = 7
    s["away_rest"] = 7
    for (season, week), idx in s.groupby(["season", "week"]).groups.items():
        if week >= 2:
            i = rng.choice(list(idx))
            s.loc[i, ["weekday", "home_rest", "away_rest"]] = ["Thursday", 4, 4]
    s["gameday"] = [f"{y}-10-0{1 + w % 9}" for y, w in zip(s.season, s.week)]
    s["home_score"] = rng.integers(10, 35, len(s)).astype(float)
    s["away_score"] = rng.integers(10, 35, len(s)).astype(float)
    s["total_line"] = 44.5
    s["spread_line"] = 3.0
    s["game_id"] = [f"g{i}" for i in range(len(s))]
    return s


def test_team_game_rest_flags_after_and_implied():
    sched = pd.DataFrame([
        dict(game_id="a", season=2015, week=1, game_type="REG", gameday="2015-09-10",
             weekday="Thursday", home_team="NE", away_team="PIT", home_rest=7, away_rest=7,
             home_score=28.0, away_score=21.0, total_line=51.0, spread_line=7.0),
        dict(game_id="b", season=2015, week=2, game_type="REG", gameday="2015-09-17",
             weekday="Thursday", home_team="NE", away_team="PIT", home_rest=7, away_rest=7,
             home_score=20.0, away_score=17.0, total_line=45.0, spread_line=3.0),
        dict(game_id="c", season=2015, week=12, game_type="REG", gameday="2015-11-26",
             weekday="Thursday", home_team="NE", away_team="PIT", home_rest=4, away_rest=4,
             home_score=20.0, away_score=17.0, total_line=45.0, spread_line=3.0),
        dict(game_id="d", season=2015, week=13, game_type="REG", gameday="2015-12-06",
             weekday="Sunday", home_team="NE", away_team="PIT", home_rest=10, away_rest=10,
             home_score=20.0, away_score=17.0, total_line=45.0, spread_line=3.0),
    ])
    tg = team_game_rest(sched).set_index(["team", "week"])
    assert tg.loc[("NE", 1), "thu_rested"] == 1 and tg.loc[("NE", 1), "thu_short"] == 0
    assert tg.loc[("NE", 12), "thu_short"] == 1 and tg.loc[("NE", 12), "tg_thanks"] == 1
    assert tg.loc[("NE", 13), "after_thu"] == 1 and tg.loc[("NE", 2), "after_thu"] == 0
    assert tg.loc[("NE", 1), "implied"] == pytest.approx(29.0)   # (51 + 7) / 2
    assert tg.loc[("PIT", 1), "implied"] == pytest.approx(22.0)


def make_weekly_thu(schedule, *, thu=0.0, after=0.0, seed=1):
    rng = np.random.default_rng(seed)
    tg = team_game_rest(schedule)
    shock = {w: rng.normal(0, 2) for w in range(1, N_WEEKS + 1)}
    rows = []
    for r in tg.itertuples():
        for k in range(3):
            pts = 10 + 3 * k + shock[r.week] + rng.normal(0, 1)
            pts += thu * r.thu_short + after * r.after_thu
            rows.append(dict(player_id=f"{r.team}_{k}", position="RB", season=r.season,
                             week=r.week, season_type="REG", recent_team=r.team,
                             fantasy_points_ppr=pts))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def planted():
    sched = with_rest(make_schedule(range(2009, 2021), n_teams=16, seed=11), seed=12)
    weekly = make_weekly_thu(sched, thu=-2.0, after=1.5, seed=13)
    return sched, attach_rest(build_panel(weekly, sched, how="same"), sched)


def test_thursday_effects_recover_planted_dip_and_rebound(planted):
    _, panel = planted
    res = thursday_effects(panel, "pts").set_index("term")
    assert res.loc["thu_short", "estimate"] == pytest.approx(-2.0, abs=0.3)
    assert res.loc["after_thu", "estimate"] == pytest.approx(1.5, abs=0.3)
    assert res.loc["net", "estimate"] == pytest.approx(-0.5, abs=0.4)
    assert res.loc["net", "se"] > 0


def test_split_thanksgiving_terms(planted):
    _, panel = planted
    res = thursday_effects(panel, "pts", split_thanksgiving=True)
    assert {"thu_regular", "tg_thanks", "after_thu"} <= set(res.term)
    assert "net" not in set(res.term)


def test_attach_rest_refuses_unmatched_rows(planted):
    sched, panel = planted
    with pytest.raises(ValueError):
        attach_rest(panel.drop(columns=["rest", "thu_short", "thu_rested", "after_thu",
                                        "tg_thanks", "thu_regular"])
                         .assign(team="NOPE"), sched)


def test_game_environment_and_counts(planted):
    sched, _ = planted
    env = game_environment(sched)
    assert set(env.outcome) == {"total", "total_minus_line", "total_line"}
    assert env.loc[env.outcome == "total_line", "estimate"].abs().max() < 1e-6  # constant line
    counts = thursdays_per_team_season(sched, first_season=2009)
    assert counts.sum() == 16 * 12
