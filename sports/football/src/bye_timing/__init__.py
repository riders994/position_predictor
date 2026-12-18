"""Bye timing — does *when* a player's bye falls change how he scores after it?

Also home to the Thursday-game follow-up (:mod:`bye_timing.thursday`): the short week, and the
long week after it, on the same panel and estimator.

Fifth standalone effort in the football project. It reuses the ``position_predictor`` nflverse
caches (``schedules``, ``weekly``) and the canonical team map from :mod:`medstaff.data.teams`.
Nothing here feeds the fantasy ranking models. See ``docs/BYE_TIMING_PLAN.md``.
"""

from bye_timing.byes import fantasy_playoff_start, team_byes
from bye_timing.effects import (
    BUCKETS, event_study, fe_ols, holm, playoff_window, rest_bump,
)
from bye_timing.panel import TOP_N, build_panel, universe

__all__ = [
    "BUCKETS", "TOP_N", "build_panel", "event_study", "fantasy_playoff_start", "fe_ols", "holm",
    "playoff_window", "rest_bump", "team_byes", "universe",
]
