"""The player × team-game panel the effects are estimated on.

**Universe.** A player-season is in when the player finished top-N at his position in full-PPR
points the *previous* season (QB24 / RB36 / WR48 / TE18 — the drafted, startable tier in a
12-team league). Using the prior season keeps the selection blind to the season being measured:
selecting on this season's points would favour players who happened to score well in whichever
half of the season was longer, and the length of each half is exactly what bye week sets.
``universe="same"`` selects on the season itself, as a sensitivity check.

**Rows.** Every scheduled regular-season game of the player's team, not just the games he
played, so a missed game is visible. ``pts`` is his PPR score when he played and NaN when he did
not; ``pts0`` counts the missed game as zero, which is what a fantasy roster actually got.

Players who appeared for more than one team in the season are dropped: a mid-season trade gives
him two byes, or none.
"""

from __future__ import annotations

import pandas as pd

from bye_timing.byes import team_byes, team_games
from medstaff.data.teams import canonical_team

POSITIONS = ("QB", "RB", "WR", "TE")
TOP_N = {"QB": 24, "RB": 36, "WR": 48, "TE": 18}
BUCKET_EDGES = [0, 6, 9, 99]
BUCKET_LABELS = ["early", "mid", "late"]


def season_totals(weekly: pd.DataFrame) -> pd.DataFrame:
    """Regular-season PPR totals per player-season, with position rank and team count."""
    w = weekly[(weekly["season_type"] == "REG") & weekly["position"].isin(POSITIONS)].copy()
    w["team"] = w["recent_team"].map(canonical_team)
    out = (w.groupby(["player_id", "position", "season"])
             .agg(pts=("fantasy_points_ppr", "sum"), n_team=("team", "nunique"),
                  team=("team", lambda s: s.mode().iloc[0]))
             .reset_index())
    out["pos_rank"] = (out.groupby(["position", "season"])["pts"]
                          .rank(ascending=False, method="first"))
    out["top"] = out["pos_rank"] <= out["position"].map(TOP_N)
    return out


def universe(weekly: pd.DataFrame, *, how: str = "prior") -> pd.DataFrame:
    """``player_id, position, season, team`` for the player-seasons under study."""
    st = season_totals(weekly)
    if how == "prior":
        prev = (st.loc[st["top"], ["player_id", "season"]]
                  .assign(season=lambda d: d["season"] + 1, keep=True))
        st = st.merge(prev, on=["player_id", "season"], how="left")
        keep = st["keep"].eq(True)
    elif how == "same":
        keep = st["top"]
    else:
        raise ValueError(f"universe must be 'prior' or 'same', not {how!r}")
    st = st[keep & (st["n_team"] == 1)]
    return st[["player_id", "position", "season", "team"]].reset_index(drop=True)


def build_panel(weekly: pd.DataFrame, schedules: pd.DataFrame, *,
                how: str = "prior") -> pd.DataFrame:
    """One row per universe player × scheduled team game, with the bye-relative clock."""
    byes = team_byes(schedules)
    uni = universe(weekly, how=how).merge(byes[["season", "team", "bye"]],
                                          on=["season", "team"], how="inner")
    grid = uni.merge(team_games(schedules), on=["season", "team"])
    scores = weekly.loc[weekly["season_type"] == "REG",
                        ["player_id", "season", "week", "fantasy_points_ppr"]]
    grid = grid.merge(scores, on=["player_id", "season", "week"], how="left")
    grid = grid.rename(columns={"fantasy_points_ppr": "pts"})
    grid["played"] = grid["pts"].notna().astype(int)
    grid["pts0"] = grid["pts"].fillna(0.0)
    grid["rel"] = grid["week"] - grid["bye"]
    grid["post"] = (grid["rel"] > 0).astype(int)
    grid["first_after"] = (grid["rel"] == 1).astype(int)
    grid["bucket"] = pd.cut(grid["bye"], BUCKET_EDGES, labels=BUCKET_LABELS)
    grid["player_season"] = grid["player_id"] + "_" + grid["season"].astype(str)
    grid["pos_week"] = (grid["position"] + "_" + grid["season"].astype(str) + "_"
                        + grid["week"].astype(str))
    return grid.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
