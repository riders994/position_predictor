"""Bye timing: bye detection, the panel, and that the estimators recover planted effects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bye_timing import (
    build_panel, event_study, fantasy_playoff_start, fe_ols, holm, playoff_window, rest_bump,
    team_byes, universe,
)

N_WEEKS = 17


def make_schedule(seasons, n_teams=8, seed=0):
    """Round-robin-ish REG schedule: each team plays every week except its own bye.

    Teams are paired off each week among those not on bye; ``n_teams`` must leave an even
    number active, so byes come in pairs.
    """
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    rows = []
    for season in seasons:
        bye_weeks = rng.choice(np.arange(4, 14), size=n_teams // 2, replace=False)
        byes = {t: int(bye_weeks[i // 2]) for i, t in enumerate(teams)}
        for week in range(1, N_WEEKS + 1):
            active = [t for t in teams if byes[t] != week]
            rng.shuffle(active)
            for h, a in zip(active[::2], active[1::2]):
                rows.append(dict(season=season, week=week, game_type="REG", home_team=h,
                                 away_team=a))
    return pd.DataFrame(rows)


def make_weekly(schedule, *, per_team=3, first_after=0.0, slope=0.0, seed=1, miss=0.0):
    """One player per team per position-ish slot; points = player level + week shock + effect."""
    rng = np.random.default_rng(seed)
    byes = team_byes(schedule)
    rows = []
    week_shock = {w: rng.normal(0, 2) for w in range(1, N_WEEKS + 1)}
    for r in byes.itertuples():
        for k in range(per_team):
            pid = f"{r.team}_{k}"
            level = 10 + 3 * k
            games = schedule[(schedule.season == r.season)
                             & ((schedule.home_team == r.team) | (schedule.away_team == r.team))]
            for week in games.week:
                if rng.random() < miss:
                    continue
                pts = level + week_shock[week] + rng.normal(0, 1)
                if week == r.bye + 1:
                    pts += first_after + slope * (r.bye - 8)
                rows.append(dict(player_id=pid, position="WR", season=r.season, week=week,
                                 season_type="REG", recent_team=r.team, fantasy_points_ppr=pts))
    return pd.DataFrame(rows)


def test_team_byes_first_off_week_and_canonical_codes():
    sched = pd.DataFrame([
        dict(season=2010, week=w, game_type="REG", home_team="SD", away_team="OAK")
        for w in (1, 2, 4, 6)
    ] + [dict(season=2010, week=w, game_type="REG", home_team="DEN", away_team="KC")
         for w in (1, 2, 3, 4, 5, 6)])
    b = team_byes(sched).set_index("team")
    assert b.loc["LAC", "bye"] == 3 and b.loc["LAC", "n_off"] == 2
    assert b.loc["LV", "bye"] == 3
    assert "DEN" not in b.index  # no off week -> no bye row


def test_team_byes_ignores_31_team_era():
    sched = make_schedule([2001, 2002])
    assert team_byes(sched).season.unique().tolist() == [2002]


def test_fantasy_playoff_start():
    assert fantasy_playoff_start(2020) == 14 and fantasy_playoff_start(2021) == 15
    s = fantasy_playoff_start(pd.Series([2019, 2024]))
    assert s.tolist() == [14, 15]


def test_universe_prior_season_selection_and_one_team():
    weekly = pd.DataFrame([
        # a: top in 2010 -> in 2011; b: rookie in 2011 -> out under "prior", in under "same"
        dict(player_id="a", position="TE", season=2010, week=1, season_type="REG",
             recent_team="X", fantasy_points_ppr=20.0),
        dict(player_id="a", position="TE", season=2011, week=1, season_type="REG",
             recent_team="X", fantasy_points_ppr=5.0),
        dict(player_id="b", position="TE", season=2011, week=1, season_type="REG",
             recent_team="Y", fantasy_points_ppr=9.0),
        # c: top in 2010, two teams in 2011 -> dropped
        dict(player_id="c", position="TE", season=2010, week=1, season_type="REG",
             recent_team="Z", fantasy_points_ppr=1.0),
        dict(player_id="c", position="TE", season=2011, week=1, season_type="REG",
             recent_team="Z", fantasy_points_ppr=1.0),
        dict(player_id="c", position="TE", season=2011, week=2, season_type="REG",
             recent_team="X", fantasy_points_ppr=1.0),
    ])
    prior = universe(weekly, how="prior")
    assert set(prior.query("season == 2011").player_id) == {"a"}
    same = universe(weekly, how="same")
    assert {"a", "b"} <= set(same.query("season == 2011").player_id)
    with pytest.raises(ValueError):
        universe(weekly, how="nope")


def test_panel_marks_missed_games_and_bye_clock():
    sched = make_schedule([2010, 2011])
    weekly = make_weekly(sched, miss=0.1)
    panel = build_panel(weekly, sched, how="prior")
    assert panel.season.unique().tolist() == [2011]
    # every scheduled game is a row: 16 per player-season
    assert (panel.groupby("player_season").size() == N_WEEKS - 1).all()
    missed = panel[panel.played == 0]
    assert len(missed) > 0 and missed.pts.isna().all() and (missed.pts0 == 0).all()
    assert (panel.rel != 0).all()
    assert (panel.loc[panel.first_after == 1, "rel"] == 1).all()
    assert set(panel.bucket.dropna().unique()) <= {"early", "mid", "late"}


def test_fe_ols_recovers_planted_first_game_effect_and_slope():
    sched = make_schedule(range(2009, 2021), n_teams=16, seed=3)
    weekly = make_weekly(sched, first_after=2.0, slope=-0.5, seed=4)
    panel = build_panel(weekly, sched, how="same")
    res = rest_bump(panel, "pts", by="slope")
    res = res[res.position == "WR"].set_index("term")
    assert res.loc["first_after", "estimate"] == pytest.approx(2.0, abs=0.3)
    assert res.loc["first_after_x_week", "estimate"] == pytest.approx(-0.5, abs=0.1)
    assert abs(res.loc["post", "estimate"]) < 0.3


def test_fe_ols_is_blind_to_week_shocks():
    # No planted effect, big common week shocks: the week fixed effect must absorb them.
    sched = make_schedule(range(2009, 2017), n_teams=16, seed=5)
    weekly = make_weekly(sched, seed=6)
    panel = build_panel(weekly, sched, how="same")
    fit = fe_ols(panel, "pts", ["first_after", "post"])
    assert abs(fit.params["first_after"]) < 0.3 and abs(fit.params["post"]) < 0.3


def test_event_study_and_playoff_window_shapes():
    sched = make_schedule(range(2009, 2015), n_teams=16, seed=7)
    weekly = make_weekly(sched, seed=8)
    panel = build_panel(weekly, sched, how="same")
    ev = event_study(panel, window=2)
    assert sorted(ev[ev.position == "WR"].rel) == [-2, -1, 1, 2]
    per, slopes = playoff_window(panel)
    assert {"reg", "playoff", "diff", "diff_net"} <= set(per.columns)
    assert per.groupby(["position", "season"]).diff_net.mean().abs().max() < 1e-9
    wr = slopes.set_index("position").loc["WR"]
    assert wr.term == "playoff_gap_x_week" and abs(wr.estimate) < 0.3


def test_holm_matches_textbook():
    adj = holm([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.20])
