"""Thursday games: does the short week cost a player points, and does the long week after pay
it back?

A regular Thursday game comes four days after the team's Sunday game; nflverse records that as
``rest == 4``. A few Thursdays are rested: the season kickoff (``rest == 7`` by convention) and
the odd Thursday after a bye. They are kept apart, because "Thursday" and "short week" are not
the same thing. The game after a short Thursday comes with about ten days of rest, a mini-bye.

The player-level design is :mod:`bye_timing.effects`: player-season and position × season ×
week fixed effects, clustered by player. Teams on a Thursday are compared with teams
playing the same week on normal rest. The first game after a real bye is a control term, so a
rested Thursday after a bye is not credited to Thursday.

The game-level check, :func:`game_environment`, asks whether short-rest Thursday games score
fewer points, measured against the same season's other games and against the closing total.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from bye_timing.effects import _positions, _rows, fe_ols
from medstaff.data.teams import canonical_team

#: A Thursday game on this many days' rest or fewer is a short week (4 is a regular TNF; 5 is
#: two 2022/2025 games after a Saturday).
SHORT_REST = 5
#: Player-level terms. ``first_after`` (the bye) is a control, not a question.
TERMS = ["thu_short", "thu_rested", "after_thu", "first_after"]


def _is_thanksgiving(gameday: pd.Series) -> pd.Series:
    d = pd.to_datetime(gameday)
    return (d.dt.month == 11) & d.dt.day.between(22, 28) & (d.dt.dayofweek == 3)


def team_game_rest(schedules: pd.DataFrame) -> pd.DataFrame:
    """One row per REG team-game: rest, weekday, Thursday flags, points and the implied total.

    ``after_thu`` marks the team's next game after a short-rest Thursday. ``implied`` is the
    team's share of the closing total (nflverse ``spread_line`` is positive when the home team
    is favoured).
    """
    reg = schedules[schedules["game_type"] == "REG"].copy()
    reg["thanksgiving"] = _is_thanksgiving(reg["gameday"])
    sides = []
    for me, op, sign in (("home", "away", 1), ("away", "home", -1)):
        sides.append(pd.DataFrame({
            "game_id": reg["game_id"], "season": reg["season"], "week": reg["week"],
            "gameday": reg["gameday"], "weekday": reg["weekday"],
            "thanksgiving": reg["thanksgiving"],
            "team": reg[f"{me}_team"].map(canonical_team),
            "rest": reg[f"{me}_rest"], "opp_rest": reg[f"{op}_rest"],
            "points": reg[f"{me}_score"], "total": reg["home_score"] + reg["away_score"],
            "total_line": reg["total_line"],
            "implied": (reg["total_line"] + sign * reg["spread_line"]) / 2,
        }))
    tg = pd.concat(sides, ignore_index=True).sort_values(["season", "team", "week"])
    thu = tg["weekday"] == "Thursday"
    tg["thu_short"] = (thu & (tg["rest"] <= SHORT_REST)).astype(int)
    tg["thu_rested"] = (thu & (tg["rest"] > SHORT_REST)).astype(int)
    prev = tg.groupby(["season", "team"])["thu_short"].shift(1)
    tg["after_thu"] = prev.fillna(0).astype(int)
    tg["tg_thanks"] = (tg["thu_short"].astype(bool) & tg["thanksgiving"]).astype(int)
    return tg.reset_index(drop=True)


def attach_rest(panel: pd.DataFrame, schedules: pd.DataFrame) -> pd.DataFrame:
    """Merge the Thursday flags onto the player panel (one team-game per row, so 1:1)."""
    tg = team_game_rest(schedules)[["season", "week", "team", "rest", "thu_short", "thu_rested",
                                    "after_thu", "tg_thanks"]]
    out = panel.merge(tg, on=["season", "week", "team"], how="left", validate="many_to_one")
    if out["thu_short"].isna().any():
        raise ValueError("panel rows without a schedule match")
    out["thu_regular"] = out["thu_short"] * (1 - out["tg_thanks"])
    return out


def thursday_effects(panel: pd.DataFrame, outcome: str = "pts0", *,
                     split_thanksgiving: bool = False) -> pd.DataFrame:
    """Per-position effects of the Thursday terms, plus ``net`` = ``thu_short + after_thu``.

    ``net`` is what one short Thursday costs or gains a roster over the two games it touches.
    With ``split_thanksgiving``, ``thu_short`` becomes ``thu_regular`` + ``tg_thanks``.
    """
    terms = (["thu_regular", "tg_thanks", "thu_rested", "after_thu", "first_after"]
             if split_thanksgiving else TERMS)
    out = []
    for pos in _positions(panel):
        g = panel[panel["position"] == pos]
        fit = fe_ols(g, outcome, terms)
        out += _rows(fit, pos, outcome)
        if not split_thanksgiving:
            c = pd.Series(0.0, index=fit.params.index)
            c[["thu_short", "after_thu"]] = 1.0
            est = float(c @ fit.params)
            se = float(np.sqrt(c @ fit.cov_params() @ c))
            out.append(dict(position=pos, outcome=outcome, term="net", estimate=est, se=se,
                            p=2 * norm.sf(abs(est / se)), n=int(fit.nobs)))
    return pd.DataFrame(out)


def game_environment(schedules: pd.DataFrame) -> pd.DataFrame:
    """Do short-rest Thursday games score less? Game-level, one row per question.

    * ``total``: game total points, versus that season's other games (season fixed effect).
    * ``total_minus_line``: total minus the closing total line. Is the dip already priced?
    * ``total_line``: is the closing line itself lower on Thursdays?

    Only short-rest Thursday games with both teams on short rest are compared with all other
    games. Standard errors are HC1.
    """
    reg = schedules[(schedules["game_type"] == "REG") & schedules["home_score"].notna()].copy()
    reg["total"] = reg["home_score"] + reg["away_score"]
    reg["total_minus_line"] = reg["total"] - reg["total_line"]
    thu = reg["weekday"] == "Thursday"
    reg["thu_short"] = (thu & (reg["home_rest"] <= SHORT_REST)
                        & (reg["away_rest"] <= SHORT_REST)).astype(int)
    reg["thu_rested"] = (thu & ~reg["thu_short"].astype(bool)).astype(int)
    rows = []
    for y in ("total", "total_minus_line", "total_line"):
        for era, d in (("all", reg), ("2012+", reg[reg["season"] >= 2012])):
            fit = smf.ols(f"{y} ~ thu_short + thu_rested + C(season)", d).fit(cov_type="HC1")
            rows.append(dict(outcome=y, era=era, estimate=fit.params["thu_short"],
                             se=fit.bse["thu_short"], p=fit.pvalues["thu_short"],
                             n_thu=int(d["thu_short"].sum()), n=int(fit.nobs)))
    return pd.DataFrame(rows)


def thursdays_per_team_season(schedules: pd.DataFrame, first_season: int = 2012) -> pd.Series:
    """How many short-rest Thursdays a team plays in a season (counts of team-seasons)."""
    tg = team_game_rest(schedules)
    tg = tg[tg["season"] >= first_season]
    return tg.groupby(["season", "team"])["thu_short"].sum().value_counts().sort_index()
