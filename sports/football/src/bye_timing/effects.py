"""Estimators. All per position; all net of league-wide week effects.

**Within-season design.** Every game is compared with the *same player's* other games that
season (player-season fixed effect) and with every other studied player at his position *that
same week* (position × season × week fixed effect). The second matters: scoring drifts across a
season (weather, injuries piling up), and an early-bye player's post-bye games are mostly
late-season games. Because byes in any given week are staggered across teams, the two effects
are separately identified. Standard errors cluster on the player.

Three questions, each asked as "does it depend on bye week?":

* :func:`rest_bump` — the first game back, and all games after, versus before.
* :func:`event_study` — the shape around the bye, pooled over bye weeks.
* :func:`playoff_window` — fantasy-playoff scoring versus the player's own fantasy regular season.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from bye_timing.byes import fantasy_playoff_start
from bye_timing.panel import BUCKET_LABELS, POSITIONS

BUCKETS = BUCKET_LABELS
#: Bye week the continuous interactions are centred on (the median bye, 2002-2025).
CENTER = 8
FES = ("player_season", "pos_week")


def demean(df: pd.DataFrame, cols, fes=FES, *, tol: float = 1e-9, max_iter: int = 200):
    """Sweep out several sets of fixed effects by alternating projections."""
    x = df[list(cols)].astype(float)
    for _ in range(max_iter):
        prev = x
        for fe in fes:
            x = x - x.groupby(df[fe]).transform("mean")
        if (x - prev).abs().to_numpy().max() < tol:
            break
    return x


def fe_ols(df: pd.DataFrame, y: str, xs, fes=FES):
    """OLS of ``y`` on ``xs`` net of ``fes``, clustered on ``player_id``."""
    d = df.dropna(subset=[y]).reset_index(drop=True)
    z = demean(d, [y, *xs], fes)
    groups = pd.factorize(d["player_id"])[0]
    return sm.OLS(z[y], z[list(xs)]).fit(cov_type="cluster", cov_kwds={"groups": groups})


def _positions(panel: pd.DataFrame) -> list[str]:
    present = set(panel["position"])
    return [p for p in POSITIONS if p in present]


def _rows(fit, position: str, outcome: str, **extra) -> list[dict]:
    return [dict(position=position, outcome=outcome, term=t, estimate=fit.params[t],
                 se=fit.bse[t], p=fit.pvalues[t], n=int(fit.nobs), **extra)
            for t in fit.params.index]


def rest_bump(panel: pd.DataFrame, outcome: str = "pts0", *, by: str = "slope") -> pd.DataFrame:
    """Post-bye effects and how they vary with bye week.

    ``by="slope"``: terms ``first_after``, ``first_after_x_week`` (change per bye week later),
    ``post``, ``post_x_week``. ``by="bucket"``: ``first_after`` and ``post`` per early/mid/late.
    """
    out = []
    for pos in _positions(panel):
        g = panel[panel["position"] == pos].copy()
        if by == "slope":
            c = g["bye"] - CENTER
            g["first_after_x_week"] = g["first_after"] * c
            g["post_x_week"] = g["post"] * c
            xs = ["first_after", "first_after_x_week", "post", "post_x_week"]
        elif by == "bucket":
            xs = []
            for b in BUCKETS:
                inb = (g["bucket"] == b).astype(int)
                g[f"first_after:{b}"] = g["first_after"] * inb
                g[f"post:{b}"] = g["post"] * inb
                xs += [f"first_after:{b}", f"post:{b}"]
        else:
            raise ValueError(by)
        out += _rows(fe_ols(g, outcome, xs), pos, outcome)
    return pd.DataFrame(out)


def event_study(panel: pd.DataFrame, outcome: str = "pts0", *, window: int = 3) -> pd.DataFrame:
    """Coefficients for games ``-window..+window`` around the bye, relative to games further out."""
    out = []
    rels = [r for r in range(-window, window + 1) if r != 0]
    for pos in _positions(panel):
        g = panel[panel["position"] == pos].copy()
        xs = []
        for r in rels:
            g[f"rel{r:+d}"] = (g["rel"] == r).astype(int)
            xs.append(f"rel{r:+d}")
        out += _rows(fe_ols(g, outcome, xs), pos, outcome)
    res = pd.DataFrame(out)
    res["rel"] = res["term"].str[3:].astype(int)
    return res


def playoff_window(panel: pd.DataFrame, outcome: str = "pts0") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fantasy-playoff PPG minus the player's own fantasy-regular-season PPG.

    Returns ``(per_season, slopes)``. ``per_season`` has one row per player-season with ``diff``
    and ``diff_net`` (net of the position-season mean). ``slopes`` regresses ``diff`` on bye
    week with season fixed effects, per position: the change in the playoff-vs-regular gap per
    week later the bye fell. Byes never fall in the playoff window (latest is week 14, and
    the window starts at 15 once byes reached 14), so the comparison is game-for-game.
    """
    p = panel.copy()
    start = fantasy_playoff_start(p["season"])
    p["window"] = np.select([p["week"] < start, p["week"] < start + 3], ["reg", "playoff"], "")
    p = p[p["window"] != ""]
    per = (p.groupby(["player_id", "player_season", "position", "season", "bye", "bucket"],
                     observed=True)
             .apply(lambda d: pd.Series({
                 "reg": d.loc[d["window"] == "reg", outcome].mean(),
                 "playoff": d.loc[d["window"] == "playoff", outcome].mean()}),
                    include_groups=False)
             .reset_index()
             .dropna(subset=["reg", "playoff"]))
    per["diff"] = per["playoff"] - per["reg"]
    per["diff_net"] = per["diff"] - per.groupby(["position", "season"])["diff"].transform("mean")
    rows = []
    for pos in _positions(panel):
        d = per[per["position"] == pos]
        fit = smf.ols("diff ~ bye + C(season)", d).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d["player_id"])[0]})
        rows.append(dict(position=pos, outcome=outcome, term="playoff_gap_x_week",
                         estimate=fit.params["bye"], se=fit.bse["bye"], p=fit.pvalues["bye"],
                         n=int(fit.nobs)))
    return per, pd.DataFrame(rows)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise), in the input order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj
