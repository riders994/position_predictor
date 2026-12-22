"""Europe games: does a trip across the Atlantic cost a player points, in the game or after it?

**Which games.** Every regular-season game played in Europe: London (Wembley, Twickenham,
Tottenham, 2007+), Germany (Munich 2022/2024/2026, Frankfurt 2023, Berlin 2025), Dublin 2025,
Madrid 2025/2026 and Paris 2026. Toronto, Mexico City, São Paulo, Rio and Melbourne are
international but not European, so they are excluded. The Melbourne game was excluded at the
user's request. The US relocation games (snow, COVID, wildfire) are also excluded.

nflverse's ``schedules`` records the venue three different ways, so it is matched three ways:

* 2007-2024 have a proper European ``stadium_id`` (``LON00``/``LON01``/``LON02``/``GER00``/
  ``FRA00``).
* 2025 lists every international game at the *home team's US stadium* (Dublin appears as
  Acrisure Stadium), so those six games are named explicitly in :data:`EUROPE_2025`. A guard
  raises if any other neutral-site 9:30 ET Sunday game appears, because that is the signature of
  an unrecorded Europe game.
* 2026 carries the right ``stadium`` *name* under the home team's ``stadium_id``, so it is
  matched on the name.

**Terms** (team-game level, both teams in a Europe game travelled):

* ``europe``: the Europe game itself.
* ``after_eu_bye``: the next game when the team took its bye straight after the trip, the
  league's usual arrangement. It is estimated *on top of* the ordinary first-game-after-bye
  effect (``first_after`` stays in the model), so it reads "the post-Europe bye versus an
  ordinary bye".
* ``after_eu_nobye``: the next game when the team played the following week. This is where
  jet lag would show.
* Controls: ``first_after`` (the bye), ``thu_short`` and ``after_thu`` (the short week).

``west`` marks Pacific and Mountain teams (an 8-9 hour shift and a 6:30 am body-clock kickoff),
for the travel-distance split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm

from bye_timing.effects import _positions, _rows, fe_ols
from bye_timing.thursday import attach_rest
from medstaff.data.teams import canonical_team

EUROPE_STADIUM_IDS = {"LON00", "LON01", "LON02", "GER00", "FRA00"}
EUROPE_STADIUM_NAMES = ("Wembley", "Twickenham", "Tottenham", "Allianz", "Bayern",
                        "Deutsche Bank Park", "Olympiastadion", "Croke", "Bernabeu", "Bernabéu",
                        "Stade de France")
#: 2025 lists these at the home team's US stadium. (season, week, away, home) -> real venue.
EUROPE_2025 = {
    (2025, 4, "MIN", "PIT"): "Croke Park, Dublin",
    (2025, 5, "MIN", "CLE"): "Tottenham Hotspur Stadium, London",
    (2025, 6, "DEN", "NYJ"): "Tottenham Hotspur Stadium, London",
    (2025, 7, "LA", "JAX"): "Wembley Stadium, London",
    (2025, 10, "ATL", "IND"): "Olympiastadion, Berlin",
    (2025, 11, "WAS", "MIA"): "Santiago Bernabéu, Madrid",
}
#: Pacific and Mountain time-zone franchises (canonical codes). The Raiders were in Oakland
#: and the Chargers in San Diego before moving, both Pacific either way.
WEST_TEAMS = {"SEA", "SF", "LA", "LAC", "LV", "ARI", "DEN"}
TERMS = ["europe", "after_eu_bye", "after_eu_nobye", "first_after", "thu_short", "after_thu"]
QUESTIONS = ["europe", "after_eu_bye", "after_eu_nobye"]
#: A split cell with fewer player-games than this is dropped, not estimated (one QB-game
#: otherwise yields a +25-point "effect").
MIN_CELL = 10


def europe_games(schedules: pd.DataFrame) -> pd.DataFrame:
    """REG games played in Europe: ``game_id, season, week, away_team, home_team, venue``."""
    reg = schedules[schedules["game_type"] == "REG"].copy()
    by_id = reg["stadium_id"].isin(EUROPE_STADIUM_IDS)
    by_name = reg["stadium"].fillna("").str.contains("|".join(EUROPE_STADIUM_NAMES))
    key = list(zip(reg["season"], reg["week"], reg["away_team"].map(canonical_team),
                   reg["home_team"].map(canonical_team)))
    by_list = pd.Series([k in EUROPE_2025 for k in key], index=reg.index)
    eu = by_id | by_name | by_list

    # Guard: a neutral-site 9:30 ET Sunday kickoff that isn't flagged is an unrecorded
    # Europe game. Fail rather than silently count it as a home game.
    early = ((reg["location"] == "Neutral") & (reg["gametime"] == "09:30")
             & (reg["weekday"] == "Sunday"))
    missing = reg[early & ~eu]
    if len(missing):
        raise ValueError("unflagged neutral 9:30 ET games (Europe?): "
                         + ", ".join(missing["game_id"].astype(str)))
    out = reg[eu].copy()
    out["venue"] = [EUROPE_2025.get(k, s) for k, s in
                    zip([k for k, e in zip(key, eu) if e], out["stadium"])]
    return out[["game_id", "season", "week", "away_team", "home_team", "venue"]].reset_index(
        drop=True)


def team_game_europe(schedules: pd.DataFrame) -> pd.DataFrame:
    """One row per REG team-game with the Europe flags (``europe``, ``after_eu_*``, ``west``)."""
    reg = schedules[schedules["game_type"] == "REG"]
    eu_ids = set(europe_games(schedules)["game_id"])
    sides = [pd.DataFrame({"game_id": reg["game_id"], "season": reg["season"],
                           "week": reg["week"], "team": reg[f"{s}_team"].map(canonical_team)})
             for s in ("home", "away")]
    tg = pd.concat(sides, ignore_index=True).sort_values(["season", "team", "week"])
    tg["europe"] = tg["game_id"].isin(eu_ids).astype(int)
    grp = tg.groupby(["season", "team"])
    prev_eu = grp["europe"].shift(1).fillna(0).astype(int)
    gap = tg["week"] - grp["week"].shift(1)
    tg["after_eu_bye"] = (prev_eu & (gap > 1)).astype(int)
    tg["after_eu_nobye"] = (prev_eu & (gap == 1)).astype(int)
    tg["west"] = tg["team"].isin(WEST_TEAMS).astype(int)
    return tg.reset_index(drop=True)


def attach_europe(panel: pd.DataFrame, schedules: pd.DataFrame) -> pd.DataFrame:
    """Merge the Europe flags, plus the Thursday controls, onto the player panel."""
    if "thu_short" not in panel:
        panel = attach_rest(panel, schedules)
    tg = team_game_europe(schedules)[["season", "week", "team", "europe", "after_eu_bye",
                                      "after_eu_nobye", "west"]]
    out = panel.merge(tg, on=["season", "week", "team"], how="left", validate="many_to_one")
    if out["europe"].isna().any():
        raise ValueError("panel rows without a schedule match")
    return out


def europe_effects(panel: pd.DataFrame, outcome: str = "pts0", *,
                   split_west: bool = False) -> pd.DataFrame:
    """Per-position estimates of :data:`TERMS`, plus ``net`` = ``europe + after_eu_bye``.

    ``net`` is the usual trip (the Europe game, a bye, then the game back) measured against an
    ordinary game plus an ordinary post-bye game. With ``split_west``, ``europe`` and
    ``after_eu_*`` are each split into ``*:east`` / ``*:west`` by the team's home time zone;
    a split cell under :data:`MIN_CELL` player-games is left out.
    """
    out = []
    for pos in _positions(panel):
        g = panel[panel["position"] == pos].copy()
        terms = list(TERMS)
        if split_west:
            terms = [t for t in TERMS if t not in QUESTIONS]
            for t in QUESTIONS:
                g[f"{t}:east"] = g[t] * (1 - g["west"])
                g[f"{t}:west"] = g[t] * g["west"]
                terms += [f"{t}:east", f"{t}:west"]
            terms = [t for t in terms if g[t].sum() >= MIN_CELL]
        fit = fe_ols(g, outcome, terms)
        out += _rows(fit, pos, outcome)
        if not split_west:
            c = pd.Series(0.0, index=fit.params.index)
            c[["europe", "after_eu_bye"]] = 1.0
            est = float(c @ fit.params)
            se = float(np.sqrt(c @ fit.cov_params() @ c))
            out.append(dict(position=pos, outcome=outcome, term="net", estimate=est, se=se,
                            p=2 * norm.sf(abs(est / se)), n=int(fit.nobs)))
    return pd.DataFrame(out)


def europe_environment(schedules: pd.DataFrame) -> pd.DataFrame:
    """Do Europe games score differently? Total, total minus closing line, and the line,
    versus the same season's other games (season FE, HC1)."""
    reg = schedules[(schedules["game_type"] == "REG") & schedules["home_score"].notna()].copy()
    reg["total"] = reg["home_score"] + reg["away_score"]
    reg["total_minus_line"] = reg["total"] - reg["total_line"]
    reg["europe"] = reg["game_id"].isin(set(europe_games(schedules)["game_id"])).astype(int)
    rows = []
    for y in ("total", "total_minus_line", "total_line"):
        fit = smf.ols(f"{y} ~ europe + C(season)", reg).fit(cov_type="HC1")
        rows.append(dict(outcome=y, estimate=fit.params["europe"], se=fit.bse["europe"],
                         p=fit.pvalues["europe"], n_europe=int(reg["europe"].sum()),
                         n=int(fit.nobs)))
    return pd.DataFrame(rows)
