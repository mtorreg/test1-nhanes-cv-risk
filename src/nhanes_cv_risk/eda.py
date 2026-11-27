"""Exploratory summaries shared by notebooks and the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd


def table_one(
    df: pd.DataFrame, group: str, continuous: list[str], binary: list[str]
) -> pd.DataFrame:
    """Baseline characteristics by group: mean (SD) for continuous, n (%) for binary,
    plus the share of missing values per variable."""
    rows = []
    groups = sorted(df[group].dropna().unique())
    for var in continuous:
        row = {"variable": var, "type": "mean (SD)"}
        for g in groups:
            s = df.loc[df[group] == g, var]
            row[str(g)] = f"{s.mean():.1f} ({s.std():.1f})" if s.notna().any() else "–"
        row["missing_%"] = round(df[var].isna().mean() * 100, 1)
        rows.append(row)
    for var in binary:
        row = {"variable": var, "type": "n (%)"}
        for g in groups:
            s = df.loc[df[group] == g, var]
            row[str(g)] = f"{int(s.sum())} ({s.mean() * 100:.1f}%)"
        row["missing_%"] = round(df[var].isna().mean() * 100, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def cumulative_incidence(
    df: pd.DataFrame, event_col: str, days_col: str, horizon_days: int, step: int = 30
) -> pd.DataFrame:
    """Share of the cohort with the event by each day since index (censored patients
    are already excluded by the cohort design, so a simple cumulative share is valid)."""
    days = np.arange(0, horizon_days + step, step)
    times = df.loc[df[event_col] == 1, days_col].to_numpy()
    n = len(df)
    cum = [(times <= d).sum() / n if n else 0.0 for d in days]
    return pd.DataFrame({"days": days, "years": days / 365.25, "cumulative_incidence": cum})


def prevalence_by_group(df: pd.DataFrame, group: str, flags: list[str]) -> pd.DataFrame:
    """Long table: share of patients with each binary flag, per group."""
    out = (
        df.groupby(group)[flags]
        .mean()
        .reset_index()
        .melt(id_vars=group, var_name="condition", value_name="prevalence")
    )
    return out
