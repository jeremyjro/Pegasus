"""Herta v2 — hook + body composite rubric.

Replaces the trained-LightGBM Herta v1 with a hook-features +
agentic-body-scorer composite, with learned weights via ridge
regression on log10(reactions+10).
"""
