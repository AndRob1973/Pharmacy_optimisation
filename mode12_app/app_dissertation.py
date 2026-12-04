"""Streamlit app for the final dissertation 20-trial scheduling evaluation."""

from __future__ import annotations

import io
import zipfile
import re
import hashlib
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import data_utils_dissertation as du
import solver_dissertation as sv
import evaluation as ev

BUILD = "2026-08-21-v26-FAST-ROBUSTNESS"
ANCHOR = pd.Timestamp("2026-06-29")  # Monday

_RAW_FIGURE_TO_PNG = ev.figure_to_png_bytes

def _figure_png_close(fig):
    """Convert a Matplotlib figure to PNG bytes, then release its memory."""
    try:
        return _RAW_FIGURE_TO_PNG(fig)
    finally:
        try:
            plt.close(fig)
        finally:
            gc.collect()


# Fixed dissertation cohort. The uploaded 20-trial workbook is the primary
# source for the controlled scheduling experiment; this list is retained for
# validation and for matching the same studies back to the broad CTIMP history.
FINAL20_TRIALS = [
    "PEAK-1 (ARCUS Peak-1)",
    "PASenger (KLK2-PASenger)",
    "NuTide:701",
    "PREVAIL (299_IG_301)",
    "BRISOTE",
    "ARTEMIDE-Lung02",
    "Orion-BC (R39_21_01)",
    "ELEGANT",
    "BNT327-03",
    "BNT327-06",
    "SARD-ILD",
    "HIGHLIGHT-1",
    "MOLI",
    "TROPION-Lung10",
    "Mobilize",
    "BNT327-01",
    "BALLOON",
    "EASi-KIDNEY",
    "BNT113-01 (AHEAD-MERIT)",
    "DyNAMIc",
]

# -----------------------------------------------------------------------------
# Dissertation-analysis helpers
# -----------------------------------------------------------------------------
def _norm_header_app(x):
    return " ".join(str(x).replace("\n", " ").strip().lower().split())


def _norm_trial_app(x):
    s = str(x).strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    return re.sub(r"[^a-z0-9]+", "", s)


def _find_col_app(df, candidates):
    actual = {_norm_header_app(c): c for c in df.columns}
    for candidate in candidates:
        hit = actual.get(_norm_header_app(candidate))
        if hit is not None:
            return hit
    return None


def _nonblank(series):
    return series.notna() & series.astype(str).str.strip().ne("")


def _stable_placeholder_priority(trial_name):
    """
    Reproducible pseudo-random placeholder in [25, 35].
    A cryptographic digest is used instead of Python's built-in hash so the
    same study receives the same placeholder across reruns and deployments.
    """
    token = ("LTHTR-DISSERTATION-PRIORITY-V1|" + _norm_trial_app(trial_name)).encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return float(25 + (int.from_bytes(digest[:4], "big") % 11))


def _phase_complexity_suggestion(value):
    """
    Exploratory suggestion only, never an observed complexity label.
    Based on the stakeholder hypothesis that earlier-phase work tends to be
    more complex / resource intensive. It is NOT automatically applied to the
    primary model.
    """
    if pd.isna(value) or str(value).strip() == "":
        return "Unavailable"
    s = str(value).strip().lower()
    m = re.search(r"([123])", s)
    if not m:
        return "Unavailable"
    phase = int(m.group(1))
    return {1: "Complex", 2: "Moderate", 3: "Simple"}[phase]


def _prepare_20_trial_workbook(raw20):
    """
    Keep the uploaded 20-trial sheet as the controlled-cohort source.
    Missing priority scores receive deterministic 25–35 placeholders only so
    the scheduling implementation can run before the requested scores return.
    """
    d = raw20.copy()

    trial_col = _find_col_app(d, ["Trial", "Study", "Project Short title"])
    priority_col = _find_col_app(
        d,
        ["Stage 2 priority score (estimates pre-filled)", "Stage 2 priority score", "Priority score"],
    )
    phase_col = _find_col_app(d, ["Trial phase (1, 2 or 3) MUST HAVE", "Trial phase", "Phase"])
    site_confirmed_col = _find_col_app(
        d, ["Date site confirmed (EDGE) MUST HAVE", "Date site confirmed", "Site confirmed"]
    )
    setup_start_col = _find_col_app(
        d, ["Pharmacy set-up start (great to have)", "Pharmacy set-up start", "Pharmacy setup start"]
    )
    q4b_col = _find_col_app(
        d,
        ["Q4b pharmacy & aseptics burden (great to have)", "Q4b pharmacy & aseptics burden", "Q4b"],
    )
    notes_col = _find_col_app(d, ["Notes"])

    if trial_col is None:
        raise ValueError("The uploaded 20-trial workbook does not contain a recognisable Trial column.")

    # Ensure a priority column exists using the exact candidate name understood by
    # data_utils_dissertation.py.
    if priority_col is None:
        priority_col = "Stage 2 priority score\n(estimates pre-filled)"
        d[priority_col] = np.nan

    original_priority = pd.to_numeric(d[priority_col], errors="coerce")
    missing_priority = original_priority.isna() | (original_priority <= 0)

    used_priority = original_priority.astype(float).copy()
    for idx in d.index[missing_priority]:
        used_priority.loc[idx] = _stable_placeholder_priority(d.at[idx, trial_col])
    d[priority_col] = used_priority

    # Evidence labels are carried outside the source workbook so they cannot be
    # confused with stakeholder-provided values.
    evidence = []
    for idx in d.index:
        if bool(missing_priority.loc[idx]):
            evidence.append("seeded placeholder 25–35 (not observed)")
        else:
            notes = str(d.at[idx, notes_col]) if notes_col is not None and pd.notna(d.at[idx, notes_col]) else ""
            if "estimate" in notes.lower():
                evidence.append("stakeholder recall estimate")
            else:
                evidence.append("20-trial workbook supplied score")
    d["_priority_evidence_app"] = evidence
    d["_priority_was_placeholder_app"] = missing_priority.astype(bool).values

    d["_trial_phase_app"] = d[phase_col] if phase_col is not None else pd.NA
    d["_phase_complexity_suggestion_app"] = d["_trial_phase_app"].map(_phase_complexity_suggestion)
    d["_site_confirmed_app"] = (
        pd.to_datetime(d[site_confirmed_col], errors="coerce", dayfirst=True)
        if site_confirmed_col is not None else pd.NaT
    )
    d["_pharmacy_setup_start_app"] = (
        pd.to_datetime(d[setup_start_col], errors="coerce", dayfirst=True)
        if setup_start_col is not None else pd.NaT
    )
    d["_q4b_app"] = d[q4b_col] if q4b_col is not None else pd.NA
    d["_notes_app"] = d[notes_col] if notes_col is not None else pd.NA

    metadata = {
        "trial_col": trial_col,
        "priority_col": priority_col,
        "phase_col": phase_col,
        "site_confirmed_col": site_confirmed_col,
        "setup_start_col": setup_start_col,
        "q4b_col": q4b_col,
        "notes_col": notes_col,
        "n_priority_provided": int((~missing_priority).sum()),
        "n_priority_placeholder": int(missing_priority.sum()),
        "n_phase": int(_nonblank(d["_trial_phase_app"]).sum()),
        "n_site_confirmed": int(pd.Series(d["_site_confirmed_app"]).notna().sum()),
        "n_setup_start": int(pd.Series(d["_pharmacy_setup_start_app"]).notna().sum()),
        "n_q4b": int(_nonblank(pd.Series(d["_q4b_app"])).sum()),
    }
    return d, metadata


def _enrich_base_with_20_fields(base_df, cohort_model_df, meta20):
    out = base_df.copy()
    trial_col = meta20["trial_col"]

    lookup = {}
    for _, r in cohort_model_df.iterrows():
        lookup[_norm_trial_app(r[trial_col])] = r

    phase_vals, phase_suggestions = [], []
    site_confirmed, setup_start, q4b_vals, notes_vals = [], [], [], []
    priority_evidence, placeholder_flags = [], []

    for _, r in out.iterrows():
        source = lookup.get(_norm_trial_app(r["trial_id"]))
        if source is None:
            phase_vals.append(pd.NA)
            phase_suggestions.append("Unavailable")
            site_confirmed.append(pd.NaT)
            setup_start.append(pd.NaT)
            q4b_vals.append(pd.NA)
            notes_vals.append(pd.NA)
            priority_evidence.append(str(r.get("priority_score_source", "unknown")))
            placeholder_flags.append(False)
            continue

        phase_vals.append(source.get("_trial_phase_app", pd.NA))
        phase_suggestions.append(source.get("_phase_complexity_suggestion_app", "Unavailable"))
        site_confirmed.append(source.get("_site_confirmed_app", pd.NaT))
        setup_start.append(source.get("_pharmacy_setup_start_app", pd.NaT))
        q4b_vals.append(source.get("_q4b_app", pd.NA))
        notes_vals.append(source.get("_notes_app", pd.NA))
        priority_evidence.append(source.get("_priority_evidence_app", "unknown"))
        placeholder_flags.append(bool(source.get("_priority_was_placeholder_app", False)))

    out["trial_phase"] = phase_vals
    out["phase_complexity_suggestion"] = phase_suggestions
    out["site_confirmed_date"] = pd.to_datetime(site_confirmed, errors="coerce")
    out["pharmacy_setup_start_date"] = pd.to_datetime(setup_start, errors="coerce")
    out["q4b_pharmacy_aseptic_burden"] = q4b_vals
    out["cohort_notes"] = notes_vals
    out["priority_score_source"] = priority_evidence
    out["priority_is_seeded_placeholder"] = placeholder_flags
    return out


def _safe_pct(num, den):
    return round(100.0 * num / den, 1) if den else np.nan


def _route_label(row):
    asp = bool(row.get("needs_aseptic", False))
    ep = bool(row.get("needs_epma", False))
    if asp and ep:
        return "CT + Aseptic + ePMA"
    if asp:
        return "CT + Aseptic"
    if ep:
        return "CT + ePMA"
    return "CT only"


def _model_metric_snapshot(df):
    if df is None or len(df) == 0:
        return {}
    return {
        "n": int(len(df)),
        "on_time": int(df["on_time_rec"].astype(bool).sum()),
        "on_time_pct": _safe_pct(int(df["on_time_rec"].astype(bool).sum()), len(df)),
        "total_tard_calendar": int(df["tardiness_days_rec"].astype(float).sum()),
        "total_tard_business": int(df["tardiness_bdays_rec"].astype(float).sum()),
        "median_tard_calendar": float(df["tardiness_days_rec"].astype(float).median()),
        "max_tard_calendar": int(df["tardiness_days_rec"].astype(float).max()),
        "weighted_tardiness": float((df["priority_weight"].astype(float) * df["tardiness_bdays_rec"].astype(float)).sum()),
    }


def _analysis_profile(model_df, handoff_bdays, cap_ct, cap_aseptic, cap_epma):
    """Descriptive model-input profile; no optimisation is performed here."""
    d = model_df.loc[model_df["model_ready"].fillna(False).astype(bool)].copy()
    if d.empty:
        return {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    d["route_group"] = d.apply(_route_label, axis=1)
    d["notification_minus_clock_days"] = (
        pd.to_datetime(d["pharmacy_notified"]) - pd.to_datetime(d["clock_start"])
    ).dt.days
    d["pre_ready_calendar_loss"] = d["notification_minus_clock_days"].clip(lower=0)

    intrinsic_rows = []
    for _, r in d.iterrows():
        span = int(r["p_ct_total"])
        if bool(r["needs_aseptic"]):
            span = max(span, int(handoff_bdays) + int(r["p_aseptic"]))
        if bool(r["needs_epma"]):
            span = max(span, int(handoff_bdays) + int(r["p_epma"]))
        due_budget = sv.calendar_due_to_latest_bday_index(ANCHOR.date(), pd.Timestamp(r["model_due_date"]).date())
        intrinsic_rows.append({
            "trial_id": r["trial_id"],
            "route": r["route_group"],
            "historical_slack_calendar_days": int(r["historical_slack_days_at_scheduling_ready_point"]),
            "available_business_days_to_due": int(due_budget),
            "minimum_elapsed_business_days_if_alone": int(span),
            "individually_on_time_feasible": bool(span <= due_budget),
            "business_day_margin_if_alone": int(due_budget - span),
        })
    intrinsic = pd.DataFrame(intrinsic_rows).sort_values(
        ["individually_on_time_feasible", "business_day_margin_if_alone", "trial_id"]
    ).reset_index(drop=True)

    workload_rows = [
        {
            "Workstream": "CT",
            "Trials requiring workstream": int(len(d)),
            "Total assumed work (business days)": int(d["p_ct_total"].sum()),
            "Baseline capacity": int(cap_ct),
            "Capacity-adjusted load index": round(float(d["p_ct_total"].sum()) / max(1, int(cap_ct)), 1),
        },
        {
            "Workstream": "Aseptic",
            "Trials requiring workstream": int(d["needs_aseptic"].astype(bool).sum()),
            "Total assumed work (business days)": int(d.loc[d["needs_aseptic"].astype(bool), "p_aseptic"].sum()),
            "Baseline capacity": int(cap_aseptic),
            "Capacity-adjusted load index": round(float(d.loc[d["needs_aseptic"].astype(bool), "p_aseptic"].sum()) / max(1, int(cap_aseptic)), 1),
        },
        {
            "Workstream": "ePMA",
            "Trials requiring workstream": int(d["needs_epma"].astype(bool).sum()),
            "Total assumed work (business days)": int(d.loc[d["needs_epma"].astype(bool), "p_epma"].sum()),
            "Baseline capacity": int(cap_epma),
            "Capacity-adjusted load index": round(float(d.loc[d["needs_epma"].astype(bool), "p_epma"].sum()) / max(1, int(cap_epma)), 1),
        },
    ]
    workload = pd.DataFrame(workload_rows)

    route = (
        d.groupby("route_group", dropna=False)
        .size().rename("Trials").reset_index().rename(columns={"route_group": "Route"})
        .sort_values("Trials", ascending=False).reset_index(drop=True)
    )

    profile = {
        "median_slack": float(d["historical_slack_days_at_scheduling_ready_point"].median()),
        "min_slack": int(d["historical_slack_days_at_scheduling_ready_point"].min()),
        "max_slack": int(d["historical_slack_days_at_scheduling_ready_point"].max()),
        "already_overdue": int((d["historical_slack_days_at_scheduling_ready_point"] < 0).sum()),
        "full_55_days": int((d["historical_slack_days_at_scheduling_ready_point"] == 55).sum()),
        "median_notification_delay": float(d["notification_minus_clock_days"].median()),
        "mean_pre_ready_loss": float(d["pre_ready_calendar_loss"].mean()),
        "median_pre_ready_loss": float(d["pre_ready_calendar_loss"].median()),
        "mean_pre_ready_loss_delayed_only": float(d.loc[d["pre_ready_calendar_loss"] > 0, "pre_ready_calendar_loss"].mean()) if (d["pre_ready_calendar_loss"] > 0).any() else 0.0,
        "median_pre_ready_loss_delayed_only": float(d.loc[d["pre_ready_calendar_loss"] > 0, "pre_ready_calendar_loss"].median()) if (d["pre_ready_calendar_loss"] > 0).any() else 0.0,
        "notified_after_clock": int((d["notification_minus_clock_days"] > 0).sum()),
        "notified_on_or_before_clock": int((d["notification_minus_clock_days"] <= 0).sum()),
        "intrinsically_feasible": int(intrinsic["individually_on_time_feasible"].sum()),
        "intrinsically_impossible": int((~intrinsic["individually_on_time_feasible"]).sum()),
    }
    return profile, d, intrinsic, workload, route


def _plot_notification_delay(d):
    p = d.sort_values("notification_minus_clock_days", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(9.4, max(5.0, 0.32 * len(p) + 1.7)))
    vals = p["notification_minus_clock_days"].astype(float).to_numpy()
    y = np.arange(len(p))
    colors = ["#4C78A8" if v <= 0 else "#E45756" for v in vals]
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0, color="#222222", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(p["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Calendar days: formal clock start → Pharmacy notified")
    ax.set_title("When Pharmacy entered the 55-day clock", loc="left", fontweight="bold")
    ax.text(0, 1.01, "Positive = Pharmacy was notified after the formal clock had already started; negative = notified earlier.",
            transform=ax.transAxes, fontsize=8.5, va="bottom")
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_intrinsic_feasibility(intrinsic):
    p = intrinsic.sort_values("business_day_margin_if_alone", ascending=True).copy()
    fig, ax = plt.subplots(figsize=(9.4, max(5.0, 0.34 * len(p) + 1.8)))
    y = np.arange(len(p))
    ax.scatter(p["available_business_days_to_due"], y, s=45, label="Available to due", color="#4C78A8", zorder=3)
    ax.scatter(p["minimum_elapsed_business_days_if_alone"], y, s=45, label="Minimum elapsed work span", color="#F58518", zorder=3)
    for pos, (_, r) in zip(y, p.iterrows()):
        ax.plot([r["available_business_days_to_due"], r["minimum_elapsed_business_days_if_alone"]], [pos, pos], color="#B8B8B8", linewidth=1.1, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(p["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Business days from common Day 0")
    ax.set_title("Individual deadline feasibility before shared-capacity competition", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_workload(workload):
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.bar(workload["Workstream"], workload["Total assumed work (business days)"], color=["#4C78A8", "#F58518", "#54A24B"])
    for x, (_, r) in enumerate(workload.iterrows()):
        ax.text(x, r["Total assumed work (business days)"] + 1, f"{int(r['Total assumed work (business days)'])}d\n(n={int(r['Trials requiring workstream'])})", ha="center", fontsize=8.5)
    ax.set_ylabel("Total assumed work (business days)")
    ax.set_title("Workload represented in the controlled cohort", loc="left", fontweight="bold")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    return fig


def _plot_route_mix(route):
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars = ax.bar(route["Route"], route["Trials"], color="#4C78A8", alpha=0.9)
    for b, val in zip(bars, route["Trials"]):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.1, str(int(val)), ha="center", fontsize=9)
    ax.set_ylabel("Number of trials")
    ax.set_title("Specialist-workstream routing in the model-ready cohort", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    return fig


def _plot_step_dumbbell(step1, step2):
    a = step1[["trial_id", "tardiness_days_rec"]].rename(columns={"tardiness_days_rec": "Step 1"})
    b = step2[["trial_id", "tardiness_days_rec"]].rename(columns={"tardiness_days_rec": "Step 2"})
    p = a.merge(b, on="trial_id")
    p["improvement"] = p["Step 1"] - p["Step 2"]
    p = p.sort_values("improvement", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.4, max(5.0, 0.34 * len(p) + 1.8)))
    y = np.arange(len(p))
    for pos, (_, r) in zip(y, p.iterrows()):
        ax.plot([r["Step 1"], r["Step 2"]], [pos, pos], color="#B8B8B8", linewidth=1.1)
    ax.scatter(p["Step 1"], y, color="#F58518", s=38, label="Step 1")
    ax.scatter(p["Step 2"], y, color="#4C78A8", s=38, label="Step 1 + Step 2")
    ax.set_yticks(y); ax.set_yticklabels(p["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Calendar days late")
    ax.set_title("How Step 2 redistributes lateness while preserving the Step-1 optimum", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_slack_vs_tardiness(model_used, step2):
    p = model_used[["trial_id", "historical_slack_days_at_scheduling_ready_point"]].merge(
        step2[["trial_id", "tardiness_days_rec", "on_time_rec"]], on="trial_id"
    )
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    colors = ["#59A14F" if bool(v) else "#E45756" for v in p["on_time_rec"]]
    ax.scatter(p["historical_slack_days_at_scheduling_ready_point"], p["tardiness_days_rec"], s=52, c=colors, alpha=0.9)
    for _, r in p.iterrows():
        if r["historical_slack_days_at_scheduling_ready_point"] < 0 or r["tardiness_days_rec"] >= p["tardiness_days_rec"].quantile(0.75):
            ax.annotate(str(r["trial_id"]), (r["historical_slack_days_at_scheduling_ready_point"], r["tardiness_days_rec"]), xytext=(3,3), textcoords="offset points", fontsize=6.5)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=1)
    ax.set_xlabel("Historical slack at scheduling-ready (calendar days)")
    ax.set_ylabel("Final calendar-day tardiness")
    ax.set_title("Historical deadline pressure versus final scheduled lateness", loc="left", fontweight="bold")
    ax.grid(alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_route_outcomes(model_used, step2):
    p = model_used[["trial_id", "needs_aseptic", "needs_epma"]].copy()
    p["Route"] = p.apply(_route_label, axis=1)
    p = p.merge(step2[["trial_id", "on_time_rec", "tardiness_days_rec"]], on="trial_id")
    g = p.groupby("Route").agg(
        Trials=("trial_id", "size"),
        On_time=("on_time_rec", "sum"),
        Median_tardiness=("tardiness_days_rec", "median"),
    ).reset_index()
    g["On-time %"] = 100.0 * g["On_time"] / g["Trials"]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(g["Route"], g["On-time %"], color="#4C78A8", alpha=0.9)
    for b, (_, r) in zip(bars, g.iterrows()):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+2, f"{r['On-time %']:.0f}%\n{int(r['On_time'])}/{int(r['Trials'])}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 105); ax.set_ylabel("On-time rate (%)")
    ax.set_title("Outcome by required Pharmacy workstream combination", loc="left", fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    return fig, g



def _norm_header_local(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower())


def _find_col_local(df, candidates):
    actual = {_norm_header_local(c): c for c in df.columns}
    for c in candidates:
        hit = actual.get(_norm_header_local(c))
        if hit is not None:
            return hit
    return None


def _norm_trial_local(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).strip().lower()) if pd.notna(x) else ""


def _historical_context_from_tracker(tracker_df, final_names):
    """Build a broad descriptive cohort from the uploaded CTIMP tracker.

    This is deliberately descriptive only. It does not impute complexity or priority and
    therefore is not passed to the scheduling solver.
    """
    trial_col = _find_col_local(tracker_df, ["Project Short title", "Study", "Trial", "Trial ID"])
    hra_col = _find_col_local(tracker_df, ["HRA Approval Date", "HRA approval"])
    site_col = _find_col_local(tracker_df, ["Project site date site selected", "Site selected"])
    open_col = _find_col_local(tracker_df, ["Project site date open to recruitment", "Open to recruitment", "Date open to recruitment"])
    confirmed_col = _find_col_local(
        tracker_df,
        ["Date of C&C", "Date site confirmed (EDGE)", "Date site confirmed", "Site confirmed"],
    )
    notified_col = _find_col_local(tracker_df, ["Pharmacy notified by RSG- start review", "Date pharmacy told to start", "Pharmacy notified", "Pharmacy - start review"])

    if not all([trial_col, hra_col, site_col, open_col]):
        return pd.DataFrame(), pd.DataFrame(), {
            "available": False,
            "reason": "The uploaded tracker does not expose all of HRA approval, Site Selected and Open to Recruitment in the parsed sheet."
        }

    d = tracker_df[
        [c for c in [trial_col, hra_col, site_col, open_col, confirmed_col, notified_col] if c is not None]
    ].copy()
    rename_map = {
        trial_col: "trial_id",
        hra_col: "hra",
        site_col: "site",
        open_col: "open",
    }
    if confirmed_col:
        rename_map[confirmed_col] = "site_confirmed"
    if notified_col:
        rename_map[notified_col] = "notified"
    d = d.rename(columns=rename_map)

    for c in ["hra", "site", "open"] + (["site_confirmed"] if "site_confirmed" in d.columns else []) + (["notified"] if "notified" in d.columns else []):
        d[c] = pd.to_datetime(d[c], errors="coerce", dayfirst=True)

    d["clock_start"] = d[["hra", "site"]].max(axis=1)

    # The broad n≈68 descriptive series uses Open to Recruitment because that is
    # the populated endpoint in the historical tracker. It is explicitly labelled
    # as a proxy, not silently treated as the preferred formal site-confirmed endpoint.
    d["stage2_days"] = (d["open"] - d["clock_start"]).dt.days

    if "site_confirmed" in d.columns:
        d["stage2_site_confirmed_days"] = (d["site_confirmed"] - d["clock_start"]).dt.days
    d = d[d[["hra", "site", "open"]].notna().all(axis=1)].copy()
    # Exclude impossible negative elapsed values from the descriptive duration summary, but keep no other arbitrary truncation.
    d = d[d["stage2_days"] >= 0].copy()
    d["is_final20"] = d["trial_id"].map(_norm_trial_local).isin({_norm_trial_local(x) for x in final_names})
    if "notified" in d.columns:
        d["notification_minus_clock_days"] = (d["notified"] - d["clock_start"]).dt.days
        d["pre_pharmacy_clock_exposure"] = d["notification_minus_clock_days"].clip(lower=0)

    d["within_60_days"] = d["stage2_days"] <= 60
    d["target_status"] = np.where(d["within_60_days"], "Within 60 days", "Breach >60 days")

    final = d[d["is_final20"]].copy()

    notified_valid = (
        d["notified"].notna()
        if "notified" in d.columns
        else pd.Series(False, index=d.index)
    )
    delayed_mask = (
        notified_valid & (d["notification_minus_clock_days"] > 0)
        if "notification_minus_clock_days" in d.columns
        else pd.Series(False, index=d.index)
    )

    broad_on_time_n = int(d["within_60_days"].sum())
    broad_breach_n = int((~d["within_60_days"]).sum())

    if "stage2_site_confirmed_days" in d.columns:
        confirmed_duration = pd.to_numeric(d["stage2_site_confirmed_days"], errors="coerce")
        confirmed_valid = confirmed_duration.notna() & confirmed_duration.ge(0)
        confirmed_vals = confirmed_duration.loc[confirmed_valid]
    else:
        confirmed_valid = pd.Series(False, index=d.index)
        confirmed_vals = pd.Series(dtype=float)

    meta = {
        "available": True,
        "n_broad": int(len(d)),
        "n_final20_with_stage2": int(len(final)),
        "broad_mean_stage2": float(d["stage2_days"].mean()) if len(d) else np.nan,
        "broad_median_stage2": float(d["stage2_days"].median()) if len(d) else np.nan,
        "broad_q1_stage2": float(d["stage2_days"].quantile(0.25)) if len(d) else np.nan,
        "broad_q3_stage2": float(d["stage2_days"].quantile(0.75)) if len(d) else np.nan,
        "broad_on_time_60_n": broad_on_time_n,
        "broad_on_time_60_pct": _safe_pct(broad_on_time_n, len(d)),
        "broad_breach_60_n": broad_breach_n,
        "broad_breach_60_pct": _safe_pct(broad_breach_n, len(d)),
        "n_site_confirmed_endpoint": int(confirmed_valid.sum()),
        "site_confirmed_mean_stage2": float(confirmed_vals.mean()) if len(confirmed_vals) else np.nan,
        "site_confirmed_median_stage2": float(confirmed_vals.median()) if len(confirmed_vals) else np.nan,
        "site_confirmed_within_60_n": int((confirmed_vals <= 60).sum()) if len(confirmed_vals) else 0,
        "site_confirmed_within_60_pct": _safe_pct(int((confirmed_vals <= 60).sum()), len(confirmed_vals)) if len(confirmed_vals) else np.nan,
        "final_median_stage2": float(final["stage2_days"].median()) if len(final) else np.nan,
        "final_breach_60_pct": _safe_pct(int((final["stage2_days"] > 60).sum()), len(final)) if len(final) else np.nan,
        "n_with_pharmacy_notified": int(notified_valid.sum()),
        "n_notified_after_clock": int(delayed_mask.sum()),
        "pct_notified_after_clock_among_observed": _safe_pct(int(delayed_mask.sum()), int(notified_valid.sum())),
        "mean_pre_pharmacy_exposure_observed": (
            float(d.loc[notified_valid, "pre_pharmacy_clock_exposure"].mean())
            if "pre_pharmacy_clock_exposure" in d.columns and int(notified_valid.sum())
            else np.nan
        ),
        "median_pre_pharmacy_exposure_observed": (
            float(d.loc[notified_valid, "pre_pharmacy_clock_exposure"].median())
            if "pre_pharmacy_clock_exposure" in d.columns and int(notified_valid.sum())
            else np.nan
        ),
    }
    return d, final, meta


def _plot_historical_endpoint_proxy_check(broad):
    """
    Compare the preferred C&C/site-confirmed endpoint with the later
    Open-to-Recruitment proxy where both are available.
    """
    if "stage2_site_confirmed_days" not in broad.columns:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.text(0.5, 0.5, "Site-confirmed/C&C endpoint not available", ha="center", va="center")
        ax.axis("off")
        return fig

    p = broad[["stage2_site_confirmed_days", "stage2_days"]].copy()
    p = p.apply(pd.to_numeric, errors="coerce").dropna()
    p = p[(p["stage2_site_confirmed_days"] >= 0) & (p["stage2_days"] >= 0)]

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    if len(p):
        ax.scatter(p["stage2_site_confirmed_days"], p["stage2_days"], s=38, alpha=0.8)
        limit = max(60, float(p.max().max()) * 1.05)
        ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1.1, label="Same elapsed date")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    ax.set_xlabel("Clock → C&C / site-confirmed (calendar days)")
    ax.set_ylabel("Clock → Open to Recruitment (calendar days)")
    ax.set_title("How the historical Open-to-Recruitment proxy differs from C&C", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig



def _plot_historical_stage2_distribution(broad):
    """Distribution of actual historical Stage-2 duration for the broad CTIMP cohort."""
    vals = pd.to_numeric(broad["stage2_days"], errors="coerce").dropna().astype(float)
    fig, ax = plt.subplots(figsize=(8.8, 5.1))
    if len(vals):
        bins = min(18, max(8, int(np.sqrt(len(vals))) + 3))
        ax.hist(vals, bins=bins, edgecolor="white", alpha=0.82)
        ax.axvline(60, linestyle="--", linewidth=1.5, label="60-day target")
        ax.axvline(vals.median(), linestyle=":", linewidth=1.8, label=f"Median = {vals.median():.1f} days")
    ax.set_xlabel("Stage-2 duration (calendar days)")
    ax.set_ylabel("Trials")
    ax.set_title("Historical Stage-2 duration in the broader CTIMP cohort", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_historical_context(broad, selected):
    fig, ax = plt.subplots(figsize=(8.8, 5.1))
    data = [broad["stage2_days"].dropna().astype(float).to_numpy()]
    labels = [f"Broader complete tracker\n(n={len(broad)})"]
    if len(selected):
        data.append(selected["stage2_days"].dropna().astype(float).to_numpy())
        labels.append(f"Selected final-20 records\nwith Stage-2 endpoint (n={len(selected)})")
    try:
        # Matplotlib >=3.9 / 3.14: `labels` was renamed and later removed.
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=True)
    except TypeError:
        # Backwards compatibility for older Matplotlib.
        bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=True)
    for patch in bp["boxes"]:
        patch.set_alpha(0.65)
    ax.axhline(60, linestyle="--", linewidth=1.2, color="#444444", label="60-day target")
    ax.set_ylabel("Calendar days: max(HRA, Site Selected) → Open to Recruitment")
    ax.set_title("Historical Stage-2 context and selected-cohort comparison", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.15)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_pre_ready_distribution(d):
    vals = pd.to_numeric(d["pre_ready_calendar_loss"], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    bins = min(12, max(5, int(np.sqrt(max(1, len(vals)))) + 2))
    ax.hist(vals, bins=bins, edgecolor="white", alpha=0.85)
    if len(vals):
        ax.axvline(vals.mean(), linestyle="--", linewidth=1.5, label=f"Mean = {vals.mean():.1f}d")
        ax.axvline(vals.median(), linestyle=":", linewidth=1.8, label=f"Median = {vals.median():.1f}d")
    ax.set_xlabel("Calendar days of 55-day clock elapsed before Pharmacy notification")
    ax.set_ylabel("Trials")
    ax.set_title("Pre-Pharmacy clock exposure", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_family_sensitivity(view, family):
    p = view.copy()
    p["On-time trials"] = pd.to_numeric(p["On-time trials"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8.8, max(4.4, 0.46 * len(p) + 1.8)))
    y = np.arange(len(p))
    vals = p["On-time trials"].to_numpy(dtype=float)
    ax.barh(y, vals, alpha=0.88)
    ax.set_yticks(y); ax.set_yticklabels(p["Scenario"].astype(str), fontsize=8.5)
    ax.set_xlabel("On-time trials")
    ax.set_title(f"{family} sensitivity: primary objective", loc="left", fontweight="bold")
    if np.isfinite(vals).any():
        ax.set_xlim(0, max(np.nanmax(vals) + 1, 1))
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_priority_rank_shift(equal_df, actual_df):
    a = equal_df[["trial_id", "recommended_order"]].rename(columns={"recommended_order": "Equal priority"})
    b = actual_df[["trial_id", "recommended_order"]].rename(columns={"recommended_order": "Supplied/estimated priority"})
    p = a.merge(b, on="trial_id")
    p["absolute shift"] = (p["Equal priority"] - p["Supplied/estimated priority"]).abs()
    p = p.sort_values(["absolute shift", "trial_id"], ascending=[False, True]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.2, max(5.0, 0.34 * len(p) + 1.8)))
    y = np.arange(len(p))
    for pos, (_, r) in zip(y, p.iterrows()):
        ax.plot([r["Equal priority"], r["Supplied/estimated priority"]], [pos, pos], linewidth=1.1, alpha=0.65)
    ax.scatter(p["Equal priority"], y, s=38, label="Equal priority")
    ax.scatter(p["Supplied/estimated priority"], y, s=38, label="Supplied/estimated priority")
    ax.set_yticks(y); ax.set_yticklabels(p["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Recommended order (1 = first)")
    ax.invert_xaxis()
    ax.set_title("Priority-score effect on recommended sequence", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, p


def _priority_effect_summary(equal_df, actual_df):
    p = equal_df[["trial_id", "recommended_order", "tardiness_bdays_rec", "on_time_rec"]].merge(
        actual_df[["trial_id", "recommended_order", "tardiness_bdays_rec", "on_time_rec", "priority_weight"]],
        on="trial_id", suffixes=("_equal", "_actual")
    )
    p["rank_shift"] = p["recommended_order_equal"] - p["recommended_order_actual"]
    p["abs_rank_shift"] = p["rank_shift"].abs()
    # Evaluate BOTH schedules with the supplied/estimated weights so the objective comparison is on a common scale.
    weighted_equal_under_actual = float((p["tardiness_bdays_rec_equal"].astype(float) * p["priority_weight"].astype(float)).sum())
    weighted_actual = float((p["tardiness_bdays_rec_actual"].astype(float) * p["priority_weight"].astype(float)).sum())
    return {
        "order_changes": int((p["abs_rank_shift"] > 0).sum()),
        "max_rank_shift": int(p["abs_rank_shift"].max()) if len(p) else 0,
        "on_time_identity_changes": int((p["on_time_rec_equal"].astype(bool) != p["on_time_rec_actual"].astype(bool)).sum()),
        "weighted_equal_under_actual": weighted_equal_under_actual,
        "weighted_actual": weighted_actual,
        "weighted_gain": weighted_equal_under_actual - weighted_actual,
    }, p


def _step_change_summary(step1, step2):
    p = step1[["trial_id", "tardiness_days_rec", "on_time_rec"]].merge(
        step2[["trial_id", "tardiness_days_rec", "on_time_rec"]], on="trial_id", suffixes=("_step1", "_step2")
    )
    p["tardiness_change"] = p["tardiness_days_rec_step1"] - p["tardiness_days_rec_step2"]
    return {
        "improved": int((p["tardiness_change"] > 0).sum()),
        "worsened": int((p["tardiness_change"] < 0).sum()),
        "unchanged": int((p["tardiness_change"] == 0).sum()),
        "on_time_identity_changes": int((p["on_time_rec_step1"].astype(bool) != p["on_time_rec_step2"].astype(bool)).sum()),
        "median_change": float(p["tardiness_change"].median()),
    }, p


def _plot_evidence_funnel(uploaded_n, ready_n, intrinsic_n, max_ontime):
    """
    Dual-source dissertation funnel.

    The curated 20-trial workbook is now uploaded directly, so the obsolete
    'Matched in CTIMP' stage from the earlier CTIMP-only design is deliberately
    removed. The funnel now shows only analytically meaningful attrition:
    uploaded cohort -> model-ready -> individually feasible -> max on-time.
    """
    labels = [
        "Uploaded controlled cohort",
        "Model-ready",
        "Individually feasible",
        "Max on-time together",
    ]
    vals = [uploaded_n, ready_n, intrinsic_n, max_ontime]

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    bars = ax.bar(labels, vals, alpha=0.88)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.2,
            str(int(v)),
            ha="center",
            fontsize=9,
        )

    ax.set_ylabel("Number of trials")
    ax.set_title(
        "From uploaded controlled cohort to achievable on-time schedule",
        loc="left",
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    return fig


def _weekday_budget_diagnostic(model_df):
    rows = []
    weekdays = [pd.Timestamp("2026-06-29") + pd.Timedelta(days=i) for i in range(5)]
    d = model_df.loc[model_df["model_ready"].fillna(False).astype(bool)].copy()
    for a in weekdays:
        budgets = []
        for _, r in d.iterrows():
            due = a + pd.Timedelta(days=int(r["historical_slack_days_at_scheduling_ready_point"]))
            budgets.append(sv.calendar_due_to_latest_bday_index(a.date(), due.date()))
        rows.append({
            "Anchor weekday": a.day_name(),
            "Anchor date": a.date(),
            "Mean available business days": round(float(np.mean(budgets)), 2),
            "Median available business days": round(float(np.median(budgets)), 2),
            "Minimum available business days": int(np.min(budgets)),
            "Maximum available business days": int(np.max(budgets)),
        })
    return pd.DataFrame(rows)


def _plot_weekday_budget(weekday_df):
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.plot(weekday_df["Anchor weekday"], weekday_df["Mean available business days"], marker="o", linewidth=2, color="#4C78A8")
    ax.set_ylabel("Mean available business days")
    ax.set_title("Calendar artefact check: common-Day-0 weekday", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _solve_metrics(res):
    s2 = res.get("step2_result")
    info = res.get("info", {})
    m = _model_metric_snapshot(s2) if s2 is not None else {}
    return {
        "On-time trials": m.get("on_time"),
        "On-time %": m.get("on_time_pct"),
        "Total tardiness (calendar days)": m.get("total_tard_calendar"),
        "Maximum tardiness (calendar days)": m.get("max_tard_calendar"),
        "Weighted tardiness": round(m.get("weighted_tardiness"), 2) if m.get("weighted_tardiness") is not None else None,
        "Step1 status": info.get("status1"),
        "Step2 status": info.get("status2"),
        "Step2 gap %": round(info.get("step2_optimality_gap_pct"), 3) if info.get("step2_optimality_gap_pct") is not None else None,
        "Runtime (s)": round(float(info.get("runtime_step1_s") or 0) + float(info.get("runtime_step2_s") or 0), 2),
    }


def _plot_robustness_delta(robust_df, baseline_on_time):
    p = robust_df.copy()
    p = p[p["Scenario family"] != "Baseline"].copy()
    p["Δ on-time trials"] = pd.to_numeric(p["On-time trials"], errors="coerce") - float(baseline_on_time)
    p = p.sort_values("Δ on-time trials")
    fig, ax = plt.subplots(figsize=(9.2, max(5.0, 0.34 * len(p) + 1.5)))
    vals = p["Δ on-time trials"].fillna(0).to_numpy()
    colors = ["#E45756" if v < 0 else ("#59A14F" if v > 0 else "#9D9D9D") for v in vals]
    ax.barh(np.arange(len(p)), vals, color=colors, alpha=0.9)
    ax.axvline(0, color="#222222", linewidth=1)
    ax.set_yticks(np.arange(len(p))); ax.set_yticklabels(p["Scenario"].astype(str), fontsize=8)
    ax.set_xlabel("Change in number of on-time trials versus baseline")
    ax.set_title("Robustness overview: effect on the primary objective", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.15); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig



def _signed_business_day_shift(date_a, date_b):
    """Signed business-day shift from A to B; positive means B is later."""
    if pd.isna(date_a) or pd.isna(date_b):
        return np.nan
    a = np.datetime64(pd.Timestamp(date_a).date(), "D")
    b = np.datetime64(pd.Timestamp(date_b).date(), "D")
    if b >= a:
        return int(np.busday_count(a, b))
    return -int(np.busday_count(b, a))


def _spearman_permutation(rank_a, rank_b):
    """
    Spearman correlation for two complete recommendation permutations.
    No scipy dependency is required because recommended_order has no ties.
    """
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 2:
        return np.nan
    d2 = np.sum((a - b) ** 2)
    return float(1.0 - (6.0 * d2) / (n * (n**2 - 1)))


def _complexity_schedule_comparison(reference_schedule, perturbed_schedule, perturbed_trial, assigned_tier):
    """Compare a same-budget reference schedule against one OAT complexity perturbation."""
    ref = reference_schedule[
        ["trial_id", "recommended_order", "CT_start_rec", "on_time_rec", "tardiness_days_rec"]
    ].copy()
    alt = perturbed_schedule[
        ["trial_id", "recommended_order", "CT_start_rec", "on_time_rec", "tardiness_days_rec"]
    ].copy()

    m = ref.merge(alt, on="trial_id", suffixes=("_baseline", "_perturbed"))
    m["rank_shift"] = (
        pd.to_numeric(m["recommended_order_perturbed"], errors="coerce")
        - pd.to_numeric(m["recommended_order_baseline"], errors="coerce")
    )
    m["abs_rank_shift"] = m["rank_shift"].abs()
    m["CT_start_shift_bdays"] = [
        _signed_business_day_shift(a, b)
        for a, b in zip(m["CT_start_rec_baseline"], m["CT_start_rec_perturbed"])
    ]
    m["abs_CT_start_shift_bdays"] = pd.to_numeric(m["CT_start_shift_bdays"], errors="coerce").abs()
    m["on_time_changed"] = (
        m["on_time_rec_baseline"].astype(bool) != m["on_time_rec_perturbed"].astype(bool)
    )

    base_top5 = set(
        m.nsmallest(min(5, len(m)), "recommended_order_baseline")["trial_id"].astype(str)
    )
    alt_top5 = set(
        m.nsmallest(min(5, len(m)), "recommended_order_perturbed")["trial_id"].astype(str)
    )
    base_on = set(m.loc[m["on_time_rec_baseline"].astype(bool), "trial_id"].astype(str))
    alt_on = set(m.loc[m["on_time_rec_perturbed"].astype(bool), "trial_id"].astype(str))

    own = m[m["trial_id"].astype(str) == str(perturbed_trial)]
    own_rank = float(own["rank_shift"].iloc[0]) if len(own) else np.nan
    own_start = float(own["CT_start_shift_bdays"].iloc[0]) if len(own) else np.nan
    own_on_before = bool(own["on_time_rec_baseline"].iloc[0]) if len(own) else None
    own_on_after = bool(own["on_time_rec_perturbed"].iloc[0]) if len(own) else None

    summary = {
        "Perturbed trial": str(perturbed_trial),
        "Assigned complexity": str(assigned_tier),
        "Own rank shift (+ = later)": own_rank,
        "Own CT-start shift (bdays)": own_start,
        "Own on-time before": own_on_before,
        "Own on-time after": own_on_after,
        "Trials changing rank": int((m["abs_rank_shift"] > 0).sum()),
        "Mean absolute rank change": round(float(m["abs_rank_shift"].mean()), 3),
        "Maximum absolute rank change": int(m["abs_rank_shift"].max()) if len(m) else 0,
        "Spearman rank correlation": round(
            _spearman_permutation(m["recommended_order_baseline"], m["recommended_order_perturbed"]), 4
        ),
        "Top-5 overlap": int(len(base_top5 & alt_top5)),
        "On-time identity changes": int(m["on_time_changed"].sum()),
        "On-time set overlap": int(len(base_on & alt_on)),
        "Mean absolute CT-start shift (bdays)": round(
            float(pd.to_numeric(m["abs_CT_start_shift_bdays"], errors="coerce").mean()), 3
        ),
    }

    ripple = m[["trial_id", "rank_shift", "CT_start_shift_bdays", "on_time_changed"]].copy()
    ripple = ripple.rename(columns={"trial_id": "Affected trial"})
    ripple.insert(0, "Assigned complexity", str(assigned_tier))
    ripple.insert(0, "Perturbed trial", str(perturbed_trial))
    return summary, ripple


def _plot_complexity_own_shift_heatmap(summary_df):
    """18×2 heatmap: how changing each trial itself to Simple/Complex moves that trial's rank."""
    p = summary_df.pivot(
        index="Perturbed trial",
        columns="Assigned complexity",
        values="Own rank shift (+ = later)",
    )
    for col in ("Simple", "Complex"):
        if col not in p.columns:
            p[col] = np.nan
    p = p[["Simple", "Complex"]]
    influence = summary_df.groupby("Perturbed trial")["Mean absolute rank change"].max()
    order = influence.sort_values(ascending=False).index.tolist()
    p = p.reindex(order)

    vals = p.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    bound = max(1.0, float(np.max(np.abs(finite))) if len(finite) else 1.0)

    fig, ax = plt.subplots(figsize=(7.6, max(6.0, 0.38 * len(p) + 2.0)))
    im = ax.imshow(vals, aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
    ax.set_xticks(range(len(p.columns)))
    ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p.index)))
    ax.set_yticklabels(p.index.astype(str), fontsize=8)
    ax.set_xlabel("One-trial complexity perturbation")
    ax.set_ylabel("Trial whose complexity was changed")
    ax.set_title(
        "Own recommendation-rank shift after one-trial complexity perturbation",
        loc="left",
        fontweight="bold",
    )
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{int(vals[i, j]):+d}", ha="center", va="center", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label("Rank shift (+ = later, − = earlier)")
    fig.tight_layout()
    return fig, p


def _plot_complexity_ripple_heatmap(ripple_df, assigned_tier):
    """
    Row = trial whose complexity is changed.
    Column = every trial affected in the recommended sequence.
    Cell = recommendation-rank shift.
    """
    p = ripple_df[ripple_df["Assigned complexity"].astype(str).eq(str(assigned_tier))].pivot(
        index="Perturbed trial",
        columns="Affected trial",
        values="rank_shift",
    )
    if p.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No perturbation results", ha="center", va="center")
        ax.axis("off")
        return fig, p

    row_influence = p.abs().mean(axis=1).sort_values(ascending=False)
    p = p.reindex(row_influence.index)
    vals = p.to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    bound = max(1.0, float(np.max(np.abs(finite))) if len(finite) else 1.0)

    fig, ax = plt.subplots(figsize=(14.5, max(7.0, 0.40 * len(p) + 2.2)))
    im = ax.imshow(vals, aspect="auto", cmap="coolwarm", vmin=-bound, vmax=bound)
    ax.set_xticks(range(len(p.columns)))
    ax.set_xticklabels(p.columns.astype(str), rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(p.index)))
    ax.set_yticklabels(p.index.astype(str), fontsize=7.5)
    ax.set_xlabel("Trial whose recommended rank is affected")
    ax.set_ylabel("Trial whose complexity was changed")
    ax.set_title(
        f"Recommendation ripple from one-trial {assigned_tier} perturbations",
        loc="left",
        fontweight="bold",
    )
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.set_label("Rank shift (+ = later, − = earlier)")
    fig.tight_layout()
    return fig, p


def _plot_complexity_influence(summary_df):
    """
    Per trial, show the largest mean absolute schedule-rank change produced
    by setting that trial to Simple or Complex.
    """
    p = (
        summary_df.groupby("Perturbed trial", as_index=False)
        .agg(
            max_mean_abs_rank_change=("Mean absolute rank change", "max"),
            max_rank_shift=("Maximum absolute rank change", "max"),
            min_spearman=("Spearman rank correlation", "min"),
        )
        .sort_values("max_mean_abs_rank_change", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(9.0, max(5.5, 0.36 * len(p) + 1.8)))
    y = np.arange(len(p))
    ax.barh(y, p["max_mean_abs_rank_change"].astype(float), alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(p["Perturbed trial"].astype(str), fontsize=8)
    ax.set_xlabel("Largest mean absolute rank change across Simple/Complex perturbations")
    ax.set_title(
        "Which missing complexity labels matter most to the recommendation?",
        loc="left",
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig, p


def _build_analysis_zip(files_dict):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files_dict.items():
            zf.writestr(name, content)
    buf.seek(0)
    return buf.getvalue()

st.set_page_config(page_title="LTHTR Dissertation Scheduling Evaluation", layout="wide")

st.title("LTHTR clinical-trial Pharmacy scheduling — final dissertation evaluation")
st.caption(
    "DUAL-SOURCE BUILD · broad CTIMP history + curated 20-trial scheduling cohort · "
    "CT + Aseptic + ePMA · 55-calendar-day internal due date · business-day processing"
)

with st.expander("Core model logic — definitions, equations and why each is used", expanded=True):
    st.markdown(
        r"""
**1. Formal performance clock.** For trial *i*, the model clock starts at the later of HRA approval and Date Site Selected:

\[s_i=\max(HRA_i, SiteSelected_i)\]

This keeps the model aligned to the adopted site-level performance definition rather than redefining Day 0 around Pharmacy activity.

**2. Internal due date.** The model due date is 55 calendar days after the formal clock:

\[d_i=s_i+55\]

The five-day difference from the formal 60-day target is an **internal modelling buffer**, not a claim that the external target is 55 days.

**3. Scheduling availability.** Pharmacy cannot be scheduled before it has been notified, so:

\[a_i=\max(s_i, PharmacyNotified_i)\]

This separates the external performance clock from the first observed date on which the study enters the Pharmacy scheduling problem. Any later waiting caused by limited Pharmacy capacity is left for the optimiser to determine; it is not added as a fixed pre-CT lag.

**4. Historical deadline pressure.** At the scheduling-ready point, calendar-day slack is:

\[r_i=d_i-a_i\]

A negative value means the study was already beyond the 55-day internal deadline when it became scheduling-ready.

**5. Common-Day-0 transformation.** All model-ready studies are released on the same Monday anchor, **29 June 2026**, while preserving each study's historical slack:

\[release'_i=A, \qquad due'_i=A+r_i\]

The purpose is to remove historical arrival spacing so that limited CT/Aseptic/ePMA capacity genuinely creates a sequencing problem, while retaining the deadline pressure each study historically carried into Pharmacy. This is therefore a **historically grounded controlled common-queue experiment**, not a historical replay.

**6. Urgency and Step-2 weight.** Urgency is based on the amount of the 55-day allowance already consumed at release:

\[u_i=\max(0,(55-r_i)/55)\]
\[\omega_i=\pi_i(1+u_i)\]

A study with the full 55 days remaining has urgency 0. Urgency rises as slack falls; an already-overdue study can have urgency above 1 by design. Multiplying by organisational priority preserves the priority signal while allowing deadline pressure to amplify it. When every \(\pi_i\) is identical, the absolute fallback value only scales the objective and does **not** create artificial relative priority.

**7. Business-day processing.** Work durations are working days, while the 55-day due date is a calendar-day quantity. Weekend due dates are rolled back to the preceding business day for the on-time test. The common anchor does not preserve each study's original weekday, so weekday sensitivity is reported separately.
        """
    )

# -----------------------------------------------------------------------------
# 1. Inputs
# -----------------------------------------------------------------------------
st.header("1. Data inputs")
input_left, input_right = st.columns(2)

with input_left:
    tracker_file = st.file_uploader(
        "A. Original CTIMP tracker (.xlsx)",
        type=["xlsx"],
        key="historical_tracker",
        help=(
            "Used for broad historical evidence: Stage-2 duration, 60-day attainment/breach, "
            "Pharmacy-notification timing and representativeness checks. It is NOT the optimisation cohort."
        ),
    )

with input_right:
    cohort_file = st.file_uploader(
        "B. Curated 20-trial workbook (.xlsx)",
        type=["xlsx"],
        key="final20_workbook",
        help=(
            "Used for the controlled scheduling experiment and every sensitivity/effect check. "
            "The app reads the numbered rows in 'Trial data request'."
        ),
    )

st.caption(
    "**Source separation used throughout the dissertation:** the original CTIMP tracker provides the broader historical benchmark; "
    "the curated 20-trial workbook provides the fixed controlled scheduling cohort. "
    "The original tracker is only used as an auditable fallback for fields that the 20-trial sheet explicitly pre-fills from that tracker "
    "or for ePMA routing evidence that the 20-trial request sheet does not contain."
)

if tracker_file is None:
    st.info("Upload the original CTIMP tracker first. Historical Stage-2 evidence will be displayed before the scheduling cohort is processed.")
    st.stop()

try:
    tracker_df = du.load_tracker(tracker_file)
except Exception as exc:
    st.exception(exc)
    st.stop()

st.subheader("How the two cohorts are used")
st.dataframe(
    pd.DataFrame([
        {
            "Cohort": "Broader CTIMP historical cohort",
            "Usable n": "Calculated from the uploaded tracker (expected around 68 complete Stage-2 records)",
            "Role in dissertation": "Historical descriptive evidence only",
            "What it answers": "What actually happened historically: Stage-2 duration, 60-day attainment/breach and timing before Pharmacy notification",
            "Why it is NOT optimised": "Trial-level complexity and reliable priority are not observed consistently; optimising all records would make the result mostly assumption-driven.",
        },
        {
            "Cohort": "Uploaded curated 20-trial workbook",
            "Usable n": "20 selected; model-ready subset determined from source completeness (currently expected around 18)",
            "Role in dissertation": "Primary controlled scheduling experiment",
            "What it answers": "How the two-step scheduling model behaves under common-Day-0 resource competition",
            "Why it is used for every model check": "Keeping the cohort fixed makes capacity, handoff, complexity, duration and priority comparisons attributable to the changed assumption rather than to a changed sample.",
        },
    ]),
    use_container_width=True,
    hide_index=True,
)
st.caption(
    "Design principle: **68-ish complete CTIMP records = breadth / historical context; final model-ready subset from the fixed 20 = depth / optimisation.** "
    "All optimisation, sensitivity and effect checks use the same model-ready final-20 subset."
)

# ------------------------------------------------------------------
# 1A. Broader CTIMP cohort: historical evidence first
# ------------------------------------------------------------------
st.header("1A. Broader CTIMP historical evidence")
broad_hist_df, selected_hist_df, hist_meta = _historical_context_from_tracker(tracker_df, FINAL20_TRIALS)

if hist_meta.get("available"):
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Complete Stage-2 records", hist_meta["n_broad"])
    h2.metric("Median Stage-2 proxy", f"{hist_meta['broad_median_stage2']:.1f} days")
    h3.metric("Within 60 days", f"{hist_meta['broad_on_time_60_n']}/{hist_meta['n_broad']} ({hist_meta['broad_on_time_60_pct']:.1f}%)")
    h4.metric("Breached 60 days", f"{hist_meta['broad_breach_60_n']}/{hist_meta['n_broad']} ({hist_meta['broad_breach_60_pct']:.1f}%)")

    h5, h6, h7, h8 = st.columns(4)
    h5.metric("Mean Stage-2", f"{hist_meta['broad_mean_stage2']:.1f} days")
    h6.metric("Stage-2 IQR", f"{hist_meta['broad_q1_stage2']:.1f}–{hist_meta['broad_q3_stage2']:.1f} days")
    h7.metric("Pharmacy-notified records", hist_meta["n_with_pharmacy_notified"])
    h8.metric(
        "Notified after clock start",
        (
            f"{hist_meta['n_notified_after_clock']}/{hist_meta['n_with_pharmacy_notified']} "
            f"({hist_meta['pct_notified_after_clock_among_observed']:.1f}%)"
            if hist_meta["n_with_pharmacy_notified"]
            else "N/A"
        ),
    )

    st.markdown(
        "**Interpretation.** This larger cohort is the dissertation's historical performance benchmark. "
        "The n≈68 duration series uses **max(HRA, Site Selected) → Open to Recruitment** because that is the populated endpoint in the original tracker. "
        "Open to Recruitment is treated as a historical **proxy**, not silently equated with the preferred C&C/site-confirmed endpoint. "
        "The app separately reports the smaller C&C-complete subset. The broad cohort is deliberately not passed to the optimiser because complexity and reliable priority are not observed consistently."
    )

    broad_display_cols = [
        "trial_id", "hra", "site", "clock_start", "notified", "open",
        "stage2_days", "target_status", "notification_minus_clock_days",
        "pre_pharmacy_clock_exposure", "is_final20",
    ]
    broad_display = broad_hist_df[[c for c in broad_display_cols if c in broad_hist_df.columns]].copy()
    if "stage2_days" in broad_display.columns:
        broad_display = broad_display.rename(columns={"stage2_days": "stage2_open_to_recruitment_proxy_days"})
    st.subheader(f"Broader CTIMP Stage-2 proxy dataset (n={len(broad_display)})")
    st.dataframe(broad_display, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Table: broader CTIMP Stage-2 cohort (CSV)",
        broad_display.to_csv(index=False).encode("utf-8-sig"),
        "Table_Broader_CTIMP_Stage2_Cohort.csv",
        "text/csv",
    )

    c_hist1, c_hist2 = st.columns(2)
    with c_hist1:
        fig_hist_dist = _plot_historical_stage2_distribution(broad_hist_df)
        st.pyplot(fig_hist_dist, use_container_width=True)
        st.download_button(
            "Download Figure: historical Stage-2 distribution (PNG, 400 dpi)",
            _figure_png_close(fig_hist_dist),
            "Fig_Historical_Stage2_Distribution.png",
            "image/png",
        )
    with c_hist2:
        if hist_meta["n_with_pharmacy_notified"]:
            st.metric(
                "Mean pre-Pharmacy clock exposure",
                f"{hist_meta['mean_pre_pharmacy_exposure_observed']:.1f} calendar days",
            )
            st.metric(
                "Median pre-Pharmacy clock exposure",
                f"{hist_meta['median_pre_pharmacy_exposure_observed']:.1f} calendar days",
            )
            st.caption(
                "Calculated only where Pharmacy-notification date is observed. This is **pre-Pharmacy clock exposure**, "
                "not a CT-capacity queue: it measures formal target time consumed before the observed Pharmacy-notification boundary."
            )
        else:
            st.info("Pharmacy-notification timing is not sufficiently populated in the broader Stage-2 cohort to summarise here.")

    st.subheader("Historical endpoint completeness / proxy check")
    e1, e2, e3 = st.columns(3)
    e1.metric("Open-to-recruitment proxy records", hist_meta["n_broad"])
    e2.metric("C&C / site-confirmed endpoint records", hist_meta["n_site_confirmed_endpoint"])
    e3.metric(
        "Within 60 days using C&C endpoint",
        (
            f"{hist_meta['site_confirmed_within_60_n']}/{hist_meta['n_site_confirmed_endpoint']} "
            f"({hist_meta['site_confirmed_within_60_pct']:.1f}%)"
            if hist_meta["n_site_confirmed_endpoint"] else "N/A"
        ),
    )
    st.caption(
        "The broader n≈68 series is useful for context because Open to Recruitment is much more complete, but it is a later operational milestone. "
        "The requested 20-trial workbook therefore asks specifically for **Date site confirmed (EDGE)** so the final evaluation can reduce this endpoint limitation when those yellow fields are returned."
    )
    if hist_meta["n_site_confirmed_endpoint"]:
        fig_endpoint_proxy = _plot_historical_endpoint_proxy_check(broad_hist_df)
        st.pyplot(fig_endpoint_proxy, use_container_width=True)
        st.download_button(
            "Download Figure: historical endpoint proxy check (PNG, 400 dpi)",
            _figure_png_close(fig_endpoint_proxy),
            "Fig_Historical_Endpoint_Proxy_Check.png",
            "image/png",
        )
else:
    st.info(
        "Broader Stage-2 context could not be calculated from the parsed tracker sheet: "
        + str(hist_meta.get("reason", "required columns unavailable"))
    )

# ------------------------------------------------------------------
# 1B. Curated 20-trial scheduling cohort
# ------------------------------------------------------------------
st.header("1B. Curated 20-trial scheduling cohort")

if cohort_file is None:
    st.info(
        "Historical CTIMP results above are available. Upload the curated 20-trial workbook to continue to the "
        "controlled scheduling experiment, sensitivity analysis and effect checks."
    )
    st.stop()

try:
    cohort_raw_df = du.load_final20_workbook(cohort_file)
    cohort_model_df, cohort20_meta = _prepare_20_trial_workbook(cohort_raw_df)

    # Validate that the uploaded workbook still represents the intended fixed cohort.
    uploaded_names = set(cohort_model_df[cohort20_meta["trial_col"]].astype(str).map(_norm_trial_app))
    expected_names = set(map(_norm_trial_app, FINAL20_TRIALS))
    missing_expected = expected_names - uploaded_names
    extra_uploaded = uploaded_names - expected_names
    if missing_expected or extra_uploaded:
        st.warning(
            "The uploaded 20-trial workbook does not exactly match the predefined dissertation cohort. "
            f"Missing expected names: {len(missing_expected)}; unexpected names: {len(extra_uploaded)}. "
            "The uploaded numbered 20 rows are still shown below, but confirm the cohort before interpreting results."
        )

    # The curated workbook is the first source for HRA/site/notified/Aseptic/priority.
    # CTIMP is retained only as an auditable fallback and for ePMA evidence absent from
    # the 20-trial request workbook.
    base_df, inclusion_audit = du.build_final20_controlled_cohort(
        tracker_df,
        cohort_model_df,
        priority_scores={},
        scenario_anchor=ANCHOR,
        target_days=55,
        default_priority=30.0,  # should only be reached if an unexpected parsing gap remains
    )
    base_df = _enrich_base_with_20_fields(base_df, cohort_model_df, cohort20_meta)

    # Propagate the app's evidence labels into the inclusion audit.
    source_map = dict(zip(base_df["trial_id"].astype(str), base_df["priority_score_source"].astype(str)))
    inclusion_audit["priority source"] = inclusion_audit["trial_id"].astype(str).map(source_map).fillna(
        inclusion_audit.get("priority source", "unknown")
    )
except Exception as exc:
    st.exception(exc)
    st.stop()

# Show the uploaded 20-trial request data first.
display20 = cohort_raw_df.copy()
trial_col20 = cohort20_meta["trial_col"]
display20["Priority used by model"] = [
    float(cohort_model_df.loc[idx, cohort20_meta["priority_col"]]) for idx in cohort_model_df.index
]
display20["Priority evidence used by model"] = cohort_model_df["_priority_evidence_app"].values
display20["Phase-informed complexity suggestion"] = cohort_model_df["_phase_complexity_suggestion_app"].values

st.subheader("Uploaded 20-trial workbook")
st.caption(
    "Grey/pre-filled tracker fields and the requested yellow fields are shown as returned. "
    "The additional right-hand columns state exactly what the current model will use for missing priority and what trial phase would suggest "
    "under the exploratory phase→complexity hypothesis. The phase suggestion is **not automatically applied** to the primary model."
)
st.dataframe(display20, use_container_width=True, hide_index=True)
st.download_button(
    "Download Table: uploaded 20-trial cohort with model annotations (CSV)",
    display20.to_csv(index=False).encode("utf-8-sig"),
    "Table_Final20_Uploaded_and_Annotated.csv",
    "text/csv",
)

f1, f2, f3, f4, f5 = st.columns(5)
f1.metric("20-trial rows", len(cohort_raw_df))
f2.metric("Priority supplied", f"{cohort20_meta['n_priority_provided']}/20")
f3.metric("Seeded priority placeholders", f"{cohort20_meta['n_priority_placeholder']}/20")
f4.metric("Trial phase available", f"{cohort20_meta['n_phase']}/20")
f5.metric("Site-confirmed date available", f"{cohort20_meta['n_site_confirmed']}/20")

g1, g2 = st.columns(2)
g1.metric("Pharmacy set-up start available", f"{cohort20_meta['n_setup_start']}/20")
g2.metric("Q4b burden available", f"{cohort20_meta['n_q4b']}/20")

if cohort20_meta["n_priority_placeholder"]:
    st.warning(
        f"{cohort20_meta['n_priority_placeholder']} missing priority score(s) have been assigned **reproducible pseudo-random placeholders from 25 to 35**. "
        "They are seeded by trial name, so rerunning the app does not change the values. "
        "These are implementation placeholders only: any priority-effect result remains exploratory until the requested scores are supplied."
    )
else:
    st.success("No synthetic priority placeholders are required in the uploaded 20-trial workbook.")

if cohort20_meta["n_phase"]:
    st.info(
        "Trial phase is shown as an **exploratory complexity suggestion only**: Phase 1 → Complex, Phase 2 → Moderate, Phase 3 → Simple. "
        "The primary model still defaults unobserved complexity to Moderate. A separate phase-informed robustness scenario is added when phase data exist, "
        "so the dissertation can test whether the stakeholder hypothesis materially changes the schedule before adopting it operationally."
    )

# Make inclusion / exclusion reasons explicit.
audit_view = inclusion_audit.copy()
no_match = audit_view["matched_tracker_row"].isna()
audit_view.loc[no_match, "missing_required_input"] = audit_view.loc[no_match, "missing_required_input"].fillna("")
audit_view.loc[no_match & audit_view["missing_required_input"].eq(""), "missing_required_input"] = (
    "No matching CTIMP tracker row for fallback/ePMA audit"
)
audit_view.loc[audit_view["status"] != "Included", "status"] = "Excluded from solve"

included_n = int(base_df["model_ready"].fillna(False).astype(bool).sum())
excluded_n = len(base_df) - included_n
proxy_n = int(
    base_df["epma_route_source"].astype(str).str.contains("legacy Oncology", case=False, na=False).sum()
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Controlled cohort", f"{len(base_df)}/20")
k2.metric("Model-ready", f"{included_n}/{len(base_df)}")
k3.metric("Excluded before solve", excluded_n)
k4.metric("Priority placeholders", cohort20_meta["n_priority_placeholder"])

# Enriched model-source table.
selected20_view = du.build_model_input_export(base_df)
extra_cols = [
    "trial_id", "trial_phase", "phase_complexity_suggestion", "site_confirmed_date",
    "pharmacy_setup_start_date", "q4b_pharmacy_aseptic_burden", "cohort_notes",
    "priority_is_seeded_placeholder",
]
extra = base_df[[c for c in extra_cols if c in base_df.columns]].copy()
selected20_view = selected20_view.merge(extra, on="trial_id", how="left")
audit_small = audit_view[["trial_id", "status", "missing_required_input"]].copy()
selected20_view = selected20_view.merge(audit_small, on="trial_id", how="left")
front_cols = [
    "trial_id", "status", "missing_required_input", "model_ready", "trial_phase",
    "phase_complexity_suggestion", "priority_score", "priority_score_source",
]
selected20_view = selected20_view[
    [c for c in front_cols if c in selected20_view.columns]
    + [c for c in selected20_view.columns if c not in front_cols]
]

st.subheader("Resolved 20-trial model-source table")
st.caption(
    "The 20-trial workbook is the primary scheduling source. Where a grey/pre-filled value is blank, the app may fall back to the original CTIMP tracker and records the source. "
    "Because the request workbook contains no explicit ePMA field, ePMA routing can still use explicit CTIMP prescribing evidence, iQemo milestones or the transparent legacy-Oncology proxy."
)
st.dataframe(selected20_view, use_container_width=True, hide_index=True)
st.download_button(
    "Download Table: resolved final-20 model source (CSV)",
    selected20_view.to_csv(index=False).encode("utf-8-sig"),
    "Table_Final20_Resolved_Model_Source.csv",
    "text/csv",
)

st.subheader("20-trial inclusion / exclusion audit")
st.dataframe(
    audit_view[[
        "trial_id", "status", "missing_required_input", "matched_tracker_row",
        "Aseptic route source", "ePMA route source", "priority source"
    ]],
    use_container_width=True,
    hide_index=True,
)

not_ready = audit_view[audit_view["status"] != "Included"]
if len(not_ready):
    reasons = "; ".join(
        f"{r['trial_id']}: {r['missing_required_input'] or 'required input missing'}"
        for _, r in not_ready.iterrows()
    )
    st.warning(
        f"{len(not_ready)} trial(s) are excluded until required scheduling inputs are resolved. "
        f"Reason(s): {reasons}."
    )
else:
    st.success("All 20 uploaded trials are model-ready.")

st.info(
    f"The optimiser schedules CT, Aseptic and ePMA. Oncology is not a scheduled workstream. "
    f"The current upload uses the legacy Oncology flag as a transparent temporary ePMA proxy for {proxy_n} trial(s) where stronger prescribing evidence is unavailable."
)

if hist_meta.get("available") and len(selected_hist_df):
    st.subheader("Representativeness check: broad historical cohort vs selected recent trials")
    fig_hist_context = _plot_historical_context(broad_hist_df, selected_hist_df)
    st.pyplot(fig_hist_context, use_container_width=True)
    st.download_button(
        "Download Figure: broad-vs-selected Stage-2 comparison (PNG, 400 dpi)",
        _figure_png_close(fig_hist_context),
        "Fig_Broad_vs_Selected_Stage2.png",
        "image/png",
    )
    st.caption(
        "This is a representativeness check only. The 20-trial cohort was selected for recency/completeness rather than random sampling, "
        "so differences from the broader historical distribution are reported as possible selection effects."
    )

with st.expander("Show full source/matching audit", expanded=False):
    st.dataframe(audit_view, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# 2. Review routes, priority, complexity and duration assumptions
# -----------------------------------------------------------------------------
st.header("2. Review final-20 model inputs")
st.write(
    "The table below is the last review point before solving. The curated 20-trial workbook is the primary source; CTIMP is used only for auditable fallback fields. "
    "Priority, routing and complexity remain reviewable before the model is solved."
)

editor_df = du.build_editor_table(base_df)
editor_df["trial_phase"] = base_df["trial_phase"].values
editor_df["phase_complexity_suggestion"] = base_df["phase_complexity_suggestion"].values
editor_df["priority_evidence"] = base_df["priority_score_source"].astype(str).values
edited = st.data_editor(
    editor_df,
    use_container_width=True,
    hide_index=True,
    disabled=["trial_id", "trial_phase", "phase_complexity_suggestion"],
    column_config={
        "Aseptic route": st.column_config.SelectboxColumn("Aseptic route", options=["Y", "N", "Unknown"]),
        "ePMA route": st.column_config.SelectboxColumn("ePMA / e-prescription route", options=["Y", "N", "Unknown"]),
        "priority_score": st.column_config.NumberColumn("Priority score π", min_value=0.1, max_value=100.0, step=0.5),
        "trial_phase": st.column_config.TextColumn(
            "Trial phase",
            help="Read from the uploaded 20-trial workbook. It is not automatically treated as complexity."
        ),
        "phase_complexity_suggestion": st.column_config.TextColumn(
            "Phase-informed complexity suggestion",
            help="Exploratory only: Phase 1→Complex, Phase 2→Moderate, Phase 3→Simple. Primary complexity remains editable and defaults to Moderate."
        ),
        "priority_evidence": st.column_config.SelectboxColumn(
            "Priority evidence",
            options=[
                "seeded placeholder 25–35 (not observed)",
                "stakeholder recall estimate",
                "20-trial workbook supplied score",
                "confirmed prioritisation-tool score",
            ],
            help="Seeded placeholders keep the implementation runnable but are not empirical priority evidence."
        ),
        "CT_complexity": st.column_config.SelectboxColumn("CT complexity", options=["Simple", "Moderate", "Complex"]),
        "Aseptic_complexity": st.column_config.SelectboxColumn("Aseptic complexity", options=["N/A", "Simple", "Moderate", "Complex"]),
        "ePMA_complexity": st.column_config.SelectboxColumn("ePMA complexity", options=["N/A", "Simple", "Moderate", "Complex"]),
    },
    key="final20_editor",
)

st.subheader("Work-duration ranges")
st.caption(
    "Default point values are the **upper bound of each range** (conservative setting). CT ranges are stakeholder-confirmed; "
    "Aseptic/ePMA ranges remain provisional and should be replaced when Pharmacy confirms them."
)

range_rows = []
for team, tiers in du.DURATION_RANGES.items():
    for tier, (lo, hi) in tiers.items():
        range_rows.append({"Workstream": team, "Complexity": tier, "Lower (working days)": lo, "Upper (working days)": hi})
range_df = pd.DataFrame(range_rows)
range_edit = st.data_editor(
    range_df, use_container_width=True, hide_index=True,
    disabled=["Workstream", "Complexity"],
    column_config={
        "Lower (working days)": st.column_config.NumberColumn(min_value=1, max_value=120, step=1),
        "Upper (working days)": st.column_config.NumberColumn(min_value=1, max_value=120, step=1),
    },
    key="duration_range_editor",
)

custom_ranges = {"CT": {}, "Aseptic": {}, "ePMA": {}}
range_error = False
for _, r in range_edit.iterrows():
    lo, hi = int(r["Lower (working days)"]), int(r["Upper (working days)"])
    if lo > hi:
        range_error = True
    custom_ranges[str(r["Workstream"])][str(r["Complexity"])] = (lo, hi)
if range_error:
    st.error("Every duration range must have Lower ≤ Upper.")
    st.stop()

resolution = st.radio(
    "Deterministic duration used by the optimiser",
    options=["upper", "midpoint", "lower"],
    index=0,
    format_func=lambda x: {
        "upper": "Upper bound (default; conservative)",
        "midpoint": "Midpoint (alternative scenario)",
        "lower": "Lower bound (optimistic scenario)",
    }[x],
    horizontal=True,
)

try:
    model_df = du.apply_manual_edits_and_durations(
        base_df, edited, duration_ranges=custom_ranges, duration_resolution=resolution
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()

# Carry explicit evidence quality for priority values. If a score is changed but the
# evidence selector is left at the fallback label, conservatively treat it as a recall estimate.
if "priority_evidence" in edited.columns:
    model_df["priority_score_source"] = edited["priority_evidence"].astype(str).values
for i in model_df.index:
    if float(model_df.at[i, "priority_score"]) != float(base_df.at[i, "priority_score"]):
        if str(model_df.at[i, "priority_score_source"]) == "seeded placeholder 25–35 (not observed)":
            model_df.at[i, "priority_score_source"] = "stakeholder recall estimate"

# Keep the requested yellow-field evidence attached to the model rows. These are
# diagnostics / future validation fields, not hidden optimisation inputs.
for _col in [
    "trial_phase", "phase_complexity_suggestion", "site_confirmed_date",
    "pharmacy_setup_start_date", "q4b_pharmacy_aseptic_burden", "cohort_notes",
    "priority_is_seeded_placeholder",
]:
    if _col in base_df.columns:
        model_df[_col] = base_df[_col].values

# Show resolved points.
points = du.duration_points_from_ranges(custom_ranges, resolution)
point_table = []
for team, tiers in points.items():
    for tier, val in tiers.items():
        lo, hi = custom_ranges[team][tier]
        point_table.append({"Workstream": team, "Complexity": tier, "Range": f"{lo}–{hi}", "Model value": val})
st.dataframe(pd.DataFrame(point_table), use_container_width=True, hide_index=True)

st.subheader("How unknown trial complexity is handled")
st.markdown(
    """
- **Observed limitation:** a reliable retrospective Simple/Moderate/Complex label is not available for each historical trial. The model therefore does **not** pretend that complexity was observed.
- **Primary baseline:** an unclassified trial is assigned **Moderate**, the middle tier. Within that tier, the baseline uses the **upper bound** of the elicited duration range. This is conservative **within the Moderate tier**, but it is not equivalent to assuming every unknown trial is Complex.
- **Why this is defensible:** Moderate avoids systematically classifying unobserved studies as either easiest or hardest, while the upper-bound duration avoids choosing the optimistic edge of that middle tier.
- **How uncertainty is exposed:** the robustness suite separately runs **all-Simple / all-Moderate / all-Complex** scenarios at the upper-bound duration. This brackets the consequence of the missing complexity labels instead of hiding it inside a single imputation.
- **Trial phase is kept separate from observed complexity:** when Phase 1/2/3 is supplied, the app shows an exploratory suggestion (1→Complex, 2→Moderate, 3→Simple) because stakeholders expect earlier phases to tend to require more intensive set-up. This suggestion is **not automatically imposed on the primary model**.
- **How phase can be used:** the robustness suite adds a phase-informed proxy scenario when phase data are available. If that scenario or the one-trial perturbation analysis materially changes the recommendation, prospective recording of complexity becomes a concrete operational recommendation.
- **Important reporting rule:** all-Simple/all-Complex and phase-informed cases are sensitivity scenarios, not claims about the true historical case mix.
    """
)

with st.expander("Show final 20-trial model input before exclusion", expanded=False):
    st.dataframe(du.build_model_input_export(model_df), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# 3. Clock / Day-0 audit and descriptive diagnostics
# -----------------------------------------------------------------------------
st.header("3. Clock, common-Day-0 and workload diagnostics")

# These diagnostics describe the model input before optimisation and are useful
# dissertation evidence in their own right.
input_profile, descriptive_df, intrinsic_df, workload_df, route_df = _analysis_profile(
    model_df, handoff_bdays=2, cap_ct=3, cap_aseptic=2, cap_epma=1
)
st.caption("The descriptive workload/individual-feasibility diagnostics in this section use the dissertation default assumptions CT=3, Aseptic=2, ePMA=1 and 2-working-day handoff. The active primary-run assumptions are shown in Section 4 and are recomputed for the structural decomposition after a solve.")

if input_profile:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Median historical slack", f"{input_profile['median_slack']:.0f} calendar days")
    d2.metric("Already overdue when ready", f"{input_profile['already_overdue']}/{len(descriptive_df)}")
    d3.metric("Individually feasible by due", f"{input_profile['intrinsically_feasible']}/{len(descriptive_df)}")
    d4.metric("Mean pre-Pharmacy clock exposure", f"{input_profile['mean_pre_ready_loss']:.1f} calendar days")

    st.caption(
        "‘Individually feasible’ asks whether a trial could meet its transformed due date if it were processed alone, "
        "using the current work-duration and handoff assumptions but ignoring competition for shared capacity. "
        "It is therefore a structural diagnostic, not an alternative schedule."
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Route composition")
        st.dataframe(route_df, use_container_width=True, hide_index=True)
        fig_route = _plot_route_mix(route_df)
        st.pyplot(fig_route, use_container_width=True)
        st.download_button("Download Figure: route composition (PNG, 400 dpi)", _figure_png_close(fig_route), "Fig_Route_Composition.png", "image/png")
    with c_right:
        st.subheader("Resource-workload summary")
        st.dataframe(workload_df, use_container_width=True, hide_index=True)
        st.caption("The capacity-adjusted load index is a descriptive workload/capacity ratio only; it is not a predicted makespan because workstreams overlap and CT may remain occupied continuously.")
        fig_work = _plot_workload(workload_df)
        st.pyplot(fig_work, use_container_width=True)
        st.download_button("Download Figure: represented workload (PNG, 400 dpi)", _figure_png_close(fig_work), "Fig_Resource_Workload.png", "image/png")

    st.subheader("Pharmacy notification relative to the formal clock")
    st.write(
        f"In this model-ready cohort, Pharmacy was notified after the formal clock had started for **{input_profile['notified_after_clock']}** trial(s), "
        f"and on/before the clock for **{input_profile['notified_on_or_before_clock']}** trial(s). Across **all** model-ready studies, the mean amount of the 55-day clock already elapsed before Pharmacy notification is "
        f"**{input_profile['mean_pre_ready_loss']:.1f} calendar days** (median **{input_profile['median_pre_ready_loss']:.1f}**). Among only studies notified after the clock started, the mean is "
        f"**{input_profile['mean_pre_ready_loss_delayed_only']:.1f} days** (median **{input_profile['median_pre_ready_loss_delayed_only']:.1f}**)."
    )
    st.caption(
        "This is best described as **pre-Pharmacy clock exposure**, not a Pharmacy capacity queue. It measures target time consumed before the observed Pharmacy-notification boundary. "
        "Any waiting after release caused by limited CT capacity is generated endogenously by the scheduling model."
    )
    ncol1, ncol2 = st.columns(2)
    with ncol1:
        fig_notify = _plot_notification_delay(descriptive_df)
        st.pyplot(fig_notify, use_container_width=True)
        st.download_button("Download Figure: Pharmacy-notification timing (PNG, 400 dpi)", _figure_png_close(fig_notify), "Fig_Pharmacy_Notification_vs_Clock.png", "image/png")
    with ncol2:
        fig_pre = _plot_pre_ready_distribution(descriptive_df)
        st.pyplot(fig_pre, use_container_width=True)
        st.download_button("Download Figure: pre-Pharmacy clock exposure distribution (PNG, 400 dpi)", _figure_png_close(fig_pre), "Fig_PrePharmacy_Clock_Exposure.png", "image/png")
    pre_ready_table = descriptive_df[["trial_id", "clock_start", "pharmacy_notified", "notification_minus_clock_days", "pre_ready_calendar_loss"]].copy()
    st.download_button("Download Table: pre-Pharmacy clock exposure (CSV)", pre_ready_table.to_csv(index=False).encode("utf-8-sig"), "Table_PrePharmacy_Clock_Exposure.csv", "text/csv")

    st.subheader("Individual deadline-feasibility diagnostic")
    st.dataframe(intrinsic_df, use_container_width=True, hide_index=True)
    fig_intrinsic = _plot_intrinsic_feasibility(intrinsic_df)
    st.pyplot(fig_intrinsic, use_container_width=True)
    st.download_button("Download Figure: individual feasibility (PNG, 400 dpi)", _figure_png_close(fig_intrinsic), "Fig_Individual_Deadline_Feasibility.png", "image/png")

st.subheader("Clock and common-Day-0 audit")
audit = du.validate_controlled_alignment(model_df, anchor=ANCHOR, target_days=55)
st.dataframe(audit, use_container_width=True, hide_index=True)

ready_mask = model_df["model_ready"].fillna(False).astype(bool)
ready_df = model_df.loc[ready_mask].copy().reset_index(drop=True)
ready_audit = audit.loc[audit["model_ready"]].copy()
clock_ok = bool(
    len(ready_df)
    and ready_audit["clock=max(HRA,Site)?"].all()
    and ready_audit["due-clock days"].eq(55).all()
    and ready_audit["ready=max(clock,notified)?"].all()
    and ready_audit["translation_preserves_slack?"].all()
    and ready_audit["common release is anchor?"].all()
)
if clock_ok:
    st.success(
        "Audit passed for every model-ready trial: formal clock, Pharmacy-notified readiness, 55-day due date and preserved Day-0 slack are internally consistent."
    )
else:
    st.error("Clock/alignment audit failed for at least one model-ready trial. Do not interpret the solve until corrected.")

clock_table = ev.build_clock_urgency_audit(model_df)
st.subheader("Urgency-weight construction")
st.latex(r"u_i=\max\left(0,\frac{55-r_i}{55}\right),\qquad \omega_i=\pi_i(1+u_i)")
st.caption(
    "Rationale: urgency is zero when the full 55-day allowance remains, rises smoothly as the deadline approaches, and is intentionally allowed to exceed 1 for studies already overdue. "
    "The multiplicative form retains organisational priority while amplifying it when time pressure is high. If priority scores cluster narrowly (for example 25–35), urgency may explain more of the variation in ω than the raw priority score; the app reports that transparently rather than claiming strong priority discrimination."
)
with st.expander("Show urgency and weight calculation", expanded=False):
    st.dataframe(clock_table, use_container_width=True, hide_index=True)

fig_slack = ev.plot_slack_profile(model_df)
st.pyplot(fig_slack, use_container_width=True)
st.download_button(
    "Download Figure: common-Day-0 slack profile (PNG, 400 dpi)",
    _figure_png_close(fig_slack), "Fig_CommonDay0_Slack_Profile.png", "image/png"
)

# -----------------------------------------------------------------------------
# 4. Solver assumptions and primary run
# -----------------------------------------------------------------------------
st.header("4. Primary two-step optimisation on the model-ready final-20 subset")
with st.sidebar:
    st.header("Solver assumptions")
    cap_ct = st.slider("CT concurrent capacity", 1, 8, 3)
    cap_aseptic = st.slider("Aseptic concurrent capacity", 1, 4, 2)
    cap_epma = st.slider("ePMA concurrent capacity", 1, 4, 1)
    handoff = st.slider("CT → specialist handoff (working days)", 0, 10, 2)
    ct_mode_label = st.selectbox(
        "CT capacity interpretation",
        ["Continuous CT occupancy to Pharmacy completion", "CT own-duration only"], index=0,
    )
    ct_mode = "continuous" if ct_mode_label.startswith("Continuous") else "ct_own_duration_only"
    time_limit = st.number_input("Primary solve time per stage (seconds)", min_value=30, max_value=1800, value=900, step=30, help="900 seconds is the dissertation default. A longer limit can reduce the Step-2 optimality gap, but no particular gap can be guaranteed in advance.")
    reporting_gap_target = st.number_input("Preferred Step-2 reporting gap (%)", min_value=1.0, max_value=20.0, value=5.0, step=0.5, help="This is a reporting target only. The solver is never relabelled as optimal merely because it is close to this value.")

st.write(
    f"Primary baseline: CT capacity **{cap_ct}**, Aseptic **{cap_aseptic}**, ePMA **{cap_epma}**, "
    f"handoff **{handoff} working days**, duration point **{resolution}**."
)


baseline_assumptions_table = pd.DataFrame([
    {"Component": "Primary cohort", "Current rule / value": f"{len(ready_df)} model-ready trials from uploaded curated 20", "Evidence status": "Selection / complete-case design", "Why this rule is used": "Keeps every optimisation and sensitivity check on one fixed recent cohort with the richest scheduling evidence", "How challenged": "Compared descriptively with the broader CTIMP Stage-2 cohort", "Main limitation": "Possible selection bias; not all historical CTIMPs"},
    {"Component": "Formal clock start", "Current rule / value": "max(HRA approval, Site Selected)", "Evidence status": "Adopted performance definition", "Why this rule is used": "Keeps the model clock separate from internal Pharmacy milestones", "How challenged": "Clock audit for every included study", "Main limitation": "Depends on source-date accuracy"},
    {"Component": "Internal deadline", "Current rule / value": "clock + 55 calendar days", "Evidence status": "Modelling assumption", "Why this rule is used": "Creates a 5-day internal buffer inside the 60-day target", "How challenged": "50/55/60-day sensitivity", "Main limitation": "55 days is not an external policy target"},
    {"Component": "Scheduling-ready boundary", "Current rule / value": "max(clock, Pharmacy notified)", "Evidence status": "Observed-date modelling rule", "Why this rule is used": "Prevents work being scheduled before Pharmacy is notified while retaining the formal performance clock", "How challenged": "Pre-Pharmacy exposure diagnostic", "Main limitation": "Notification may precede genuinely actionable work if documents are missing"},
    {"Component": "Common Day 0", "Current rule / value": str(ANCHOR.date()) + " (Monday)", "Evidence status": "Controlled-experiment design", "Why this rule is used": "Creates simultaneous resource competition while preserving historical deadline slack", "How challenged": "Monday–Friday anchor sensitivity", "Main limitation": "Does not preserve original weekday or historical arrival spacing"},
    {"Component": "Complexity", "Current rule / value": "Moderate when unknown", "Evidence status": "Explicit imputation / assumption", "Why this rule is used": "Uses the middle tier rather than fabricating easy/hard classifications", "How challenged": "All-Simple / all-Moderate / all-Complex, trial-level perturbation, and optional phase-informed proxy", "Main limitation": "True retrospective complexity is unobserved; phase is only a candidate predictor"},
    {"Component": "Duration point", "Current rule / value": resolution, "Evidence status": "Deterministic modelling assumption", "Why this rule is used": "Upper bound is conservative within the assigned tier", "How challenged": "Lower / midpoint / upper sensitivity", "Main limitation": "Deterministic duration omits stochastic/rework variation"},
    {"Component": "CT duration ranges", "Current rule / value": "Simple/Moderate/Complex stakeholder ranges", "Evidence status": "Stakeholder-informed / relatively strongest duration evidence", "Why this rule is used": "Represents reported variation in CT workload", "How challenged": "Duration and complexity sensitivity", "Main limitation": "Not estimated as empirical distributions"},
    {"Component": "Aseptic/ePMA duration ranges", "Current rule / value": "Editable provisional ranges", "Evidence status": "Provisional assumption", "Why this rule is used": "Solver requires specialist resource-occupation durations", "How challenged": "Duration and complexity sensitivity", "Main limitation": "Must be replaced if Pharmacy provides better estimates"},
    {"Component": "CT capacity", "Current rule / value": cap_ct, "Evidence status": "Concurrent-slot assumption", "Why this rule is used": "Represents effective trial-set-up capacity, not headcount", "How challenged": "CT 2–6 OAT sensitivity", "Main limitation": "Routine workload/staffing changes are simplified"},
    {"Component": "Aseptic capacity", "Current rule / value": cap_aseptic, "Evidence status": "Concurrent-slot assumption", "Why this rule is used": "Represents limited specialist throughput", "How challenged": "Aseptic 1–2 OAT sensitivity", "Main limitation": "Actual flexible capacity may vary"},
    {"Component": "ePMA capacity", "Current rule / value": cap_epma, "Evidence status": "Working assumption", "Why this rule is used": "Represents the shared electronic-prescribing workstream", "How challenged": "Held fixed at baseline in the main capacity sensitivity; CT-occupancy/routing checks remain separate", "Main limitation": "Capacity estimate may need stakeholder confirmation"},
    {"Component": "CT→specialist handoff", "Current rule / value": f"{handoff} working days", "Evidence status": "Modelling assumption", "Why this rule is used": "Allows minimal internal preparation before specialist work begins", "How challenged": "0 / 2 / 5-day sensitivity", "Main limitation": "May vary by study/workstream"},
    {"Component": "CT capacity occupancy", "Current rule / value": ct_mode_label, "Evidence status": "Structural assumption", "Why this rule is used": "Baseline reflects continuing CT oversight until Pharmacy completion", "How challenged": "CT own-duration-only alternative", "Main limitation": "True resource occupancy may sit between interpretations"},
    {"Component": "Priority score", "Current rule / value": "20-trial supplied score where available; otherwise reproducible seeded placeholder 25–35", "Evidence status": "Mixed: supplied/recall estimate/synthetic placeholder", "Why this rule is used": "Keeps the implementation runnable before the requested scores return while making synthetic values fully auditable and reproducible", "How challenged": "Equal-priority versus supplied/placeholder-priority solve; rerun when real scores arrive", "Main limitation": "Any priority-effect result is exploratory while placeholders remain; narrow 25–35 values may provide weak discrimination"},
    {"Component": "Urgency", "Current rule / value": "max(0,(55-slack)/55)", "Evidence status": "Model design", "Why this rule is used": "Raises weight as deadline slack is consumed and retains overdue severity", "How challenged": "Weight audit and priority-effect analysis", "Main limitation": "Functional form is a modelling choice"},
    {"Component": "Step 1", "Current rule / value": "Maximise number on time", "Evidence status": "Primary optimisation objective", "Why this rule is used": "Protects the service-level objective before considering secondary trade-offs", "How challenged": "Solver optimality status / capacity and duration tests", "Main limitation": "Binary on-time objective does not distinguish lateness magnitude"},
    {"Component": "Step 2", "Current rule / value": "Fix Step-1 optimum; minimise weighted tardiness", "Evidence status": "Secondary optimisation objective", "Why this rule is used": "Reduces lateness/priority burden without sacrificing the maximum on-time count", "How challenged": "Step1→Step2 comparison and solver gap", "Main limitation": "May remain FEASIBLE rather than globally optimal"},
    {"Component": "Primary solver precision", "Current rule / value": f"{int(time_limit)} s per stage; preferred gap {reporting_gap_target:.1f}%", "Evidence status": "Computational setting", "Why this rule is used": "Gives Step 2 substantial search time; any equal-priority counterfactual uses the same limit for a fair comparison", "How challenged": "Report status, runtime, best bound and gap for both formulations", "Main limitation": "A ~5% gap is not proof of exact optimality"},
])
with st.expander("Full assumption, logic and justification register", expanded=True):
    st.dataframe(baseline_assumptions_table, use_container_width=True, hide_index=True)
    st.download_button("Download assumption/logic register (CSV)", baseline_assumptions_table.to_csv(index=False).encode("utf-8-sig"), "Table_Assumption_Logic_Register.csv", "text/csv")

if len(ready_df) < 20:
    st.warning(
        f"The uploaded CTIMP tracker makes {len(ready_df)} of the selected 20 trials model-ready. "
        "Only those trials are solved. The extraction audit above states exactly why each excluded trial is not used."
    )

# Signature invalidates stale results when editable assumptions change.
sig_cols = [
    "trial_id", "needs_aseptic", "needs_epma", "priority_score", "CT_complexity",
    "Aseptic_complexity", "ePMA_complexity", "p_ct_total", "p_aseptic", "p_epma",
    "historical_slack_days_at_scheduling_ready_point",
]
signature = str(pd.util.hash_pandas_object(ready_df[sig_cols], index=True).sum()) + f"|{cap_ct}|{cap_aseptic}|{cap_epma}|{handoff}|{ct_mode}|{resolution}"
if st.session_state.get("model_signature") != signature:
    for key in ["primary_result", "equal_result", "sensitivity_df", "sensitivity_completed_for_signature", "robustness_df", "robustness_signature", "complexity_perturb_summary", "complexity_perturb_ripple", "complexity_perturb_reference", "complexity_perturb_signature", "analysis_pack_bytes", "analysis_pack_signature", "model_used"]:
        st.session_state.pop(key, None)
    st.session_state["model_signature"] = signature

run_disabled = (len(ready_df) == 0) or (not clock_ok)
if st.button("Run final two-step schedule", type="primary", use_container_width=True, disabled=run_disabled):
    with st.spinner(
        f"Solving the dissertation baseline (up to {int(time_limit)} seconds per stage). "
        "Step 1 usually proves quickly; most time is available to improve/prove Step 2..."
    ):
        primary = sv.solve_schedule_dissertation(
            ready_df,
            today=ANCHOR,
            specialist_handoff_bdays=handoff,
            cap_ct=cap_ct,
            cap_aseptic=cap_aseptic,
            cap_epma=cap_epma,
            horizon_bdays=300,
            time_limit_s=int(time_limit),
            target_days=55,
            ct_capacity_mode=ct_mode,
            diagnose_step1_ambiguity=False,
        )

        # A separate equal-priority solve is informative only when study-level
        # priority scores actually differ. When it is run, it receives the SAME
        # per-stage time limit as the supplied-priority solve so the priority-effect
        # comparison is computationally fair (apples-to-apples).
        if ready_df["priority_score"].astype(float).nunique() > 1:
            equal_df = ready_df.copy()
            equal_df["priority_score"] = 1.0
            equal = sv.solve_schedule_dissertation(
                equal_df,
                today=ANCHOR,
                specialist_handoff_bdays=handoff,
                cap_ct=cap_ct,
                cap_aseptic=cap_aseptic,
                cap_epma=cap_epma,
                horizon_bdays=300,
                time_limit_s=int(time_limit),
                target_days=55,
                ct_capacity_mode=ct_mode,
                diagnose_step1_ambiguity=False,
            )
        else:
            equal = None
    st.session_state["primary_result"] = primary
    st.session_state["equal_result"] = equal
    st.session_state["model_used"] = ready_df

if "primary_result" in st.session_state:
    result = st.session_state["primary_result"]
    equal = st.session_state.get("equal_result")
    model_used = st.session_state["model_used"]
    step1, step2 = result.get("step1_result"), result.get("step2_result")

    st.subheader("Primary solver result")
    st.dataframe(ev.build_solver_summary(result), use_container_width=True, hide_index=True)

    info = result.get("info", {})
    if info.get("status1") == "OPTIMAL":
        st.success(f"Step 1 proved the maximum number of on-time studies: u* = {info.get('objective_step1')}.")
    else:
        st.warning("Step 1 was not proven optimal within the chosen time limit; do not present u* as a proven maximum.")
    if info.get("status2") == "OPTIMAL":
        st.success("Step 2 was proven optimal while preserving the Step-1 on-time optimum.")
    elif info.get("status2") == "FEASIBLE":
        gap = info.get("step2_optimality_gap_pct")
        gap_txt = f" Gap to the best bound: {gap:.2f}%." if gap is not None else ""
        if gap is not None and gap <= float(reporting_gap_target):
            st.info(
                "Step 2 is FEASIBLE rather than proven globally optimal, but the incumbent is within "
                f"the selected dissertation reporting target ({reporting_gap_target:.1f}%)." + gap_txt
            )
        else:
            st.warning(
                "Step 2 returned a feasible incumbent but secondary global optimality was not proven." + gap_txt +
                f" The selected reporting target is {reporting_gap_target:.1f}%; increase the time limit and rerun if a smaller gap is required."
            )

    temporary_n = int(model_used["priority_score_source"].astype(str).str.contains("temporary default", case=False).sum())
    estimate_n = int(model_used["priority_score_source"].astype(str).str.contains("estimate", case=False).sum())
    if temporary_n or estimate_n:
        st.warning(
            f"Priority evidence is still provisional: {temporary_n} trial(s) use temporary score 30 and {estimate_n} use pre-filled stakeholder estimates. "
            "Use Step 1 as structural evidence; describe priority-sensitive Step-2 findings as provisional until scores are confirmed."
        )

    if step1 is not None and step2 is not None:
        st.subheader("Step 1 → Step 2 comparison")
        st.dataframe(ev.build_step_comparison_table(step1, step2), use_container_width=True, hide_index=True)
        step_change, step_change_df = _step_change_summary(step1, step2)
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Trials with lower tardiness in Step 2", step_change["improved"])
        sc2.metric("Trials with higher tardiness in Step 2", step_change["worsened"])
        sc3.metric("Unchanged tardiness", step_change["unchanged"])
        sc4.metric("On-time identity changes", step_change["on_time_identity_changes"])
        st.caption(
            "Step 2 is allowed to redistribute which studies are on time as long as the **maximum count** established in Step 1 is preserved. "
            "The identity-change metric makes that trade-off visible rather than reporting only aggregate tardiness."
        )

        if equal is not None:
            eq2 = equal.get("step2_result")
            if eq2 is not None:
                st.subheader("Priority effect check")
                _placeholder_n_current = int(
                    model_used.get("priority_is_seeded_placeholder", pd.Series(False, index=model_used.index))
                    .fillna(False).astype(bool).sum()
                )
                if _placeholder_n_current:
                    st.warning(
                        f"{_placeholder_n_current} trial(s) still use seeded 25–35 priority placeholders. "
                        "The equal-vs-supplied priority comparison is therefore an **implementation sensitivity check**, "
                        "not empirical evidence that the real LTHTR priority process changes the schedule. "
                        "Re-run after the requested scores are returned."
                    )
                else:
                    st.info(
                        "No seeded priority placeholders remain. Interpret the priority comparison according to the evidence label attached to each score "
                        "(for example stakeholder recall estimate versus confirmed score)."
                    )
                st.caption(
                    f"Fair-comparison rule: both the supplied-priority solve and the equal-priority counterfactual use the same "
                    f"**{int(time_limit)} seconds per solver stage**. Differences are therefore not created by giving one formulation more search time."
                )
                st.dataframe(ev.build_priority_effect_table(eq2, step2), use_container_width=True, hide_index=True)
                pe, pe_df = _priority_effect_summary(eq2, step2)
                pc1, pc2, pc3, pc4 = st.columns(4)
                pc1.metric("Trials changing sequence position", pe["order_changes"])
                pc2.metric("Largest rank shift", pe["max_rank_shift"])
                pc3.metric("On-time identity changes", pe["on_time_identity_changes"])
                pc4.metric("Weighted-tardiness gain under same supplied weights", f"{pe['weighted_gain']:,.1f}")
                fig_prank, priority_rank_df = _plot_priority_rank_shift(eq2, step2)
                st.pyplot(fig_prank, use_container_width=True)
                st.download_button("Download Figure: priority rank shifts (PNG, 400 dpi)", _figure_png_close(fig_prank), "Fig_Priority_Rank_Shifts.png", "image/png")
                st.download_button("Download Table: priority rank shifts (CSV)", priority_rank_df.to_csv(index=False).encode("utf-8-sig"), "Table_Priority_Rank_Shifts.csv", "text/csv")
                score_min = float(model_used["priority_score"].min()); score_max = float(model_used["priority_score"].max())
                score_cv = float(model_used["priority_score"].std(ddof=0) / model_used["priority_score"].mean()) if float(model_used["priority_score"].mean()) else np.nan
                recall_n = int(model_used["priority_score_source"].astype(str).str.contains("recall", case=False).sum())
                confirmed_n = int(model_used["priority_score_source"].astype(str).str.contains("confirmed", case=False).sum())
                st.caption(
                    f"Priority-score range in this run: **{score_min:.1f}–{score_max:.1f}** (coefficient of variation **{score_cv:.3f}**). "
                    f"Evidence quality: **{confirmed_n} confirmed**, **{recall_n} stakeholder-recall estimate(s)**. A narrow score range can legitimately produce only small sequence changes; that is a finding about the available priority signal, not proof that priority is operationally irrelevant."
                )
        else:
            st.subheader("Priority-score analysis")
            st.info(
                "Priority effects are not empirically identifiable in this run because every included trial currently has the same provisional score (30). "
                "The model therefore differentiates studies through deadline urgency only. This should not be reported as evidence that organisational priority has no effect."
            )

        st.subheader("Recommended schedule")
        display_cols = [
            "recommended_order", "trial_id", "priority_score", "priority_weight",
            "CT_start_rec", "CT_end_rec", "Aseptic_start_rec", "Aseptic_end_rec",
            "ePMA_start_rec", "ePMA_end_rec", "completion_rec", "due_date_rec",
            "on_time_rec", "tardiness_days_rec", "margin_days",
        ]
        st.dataframe(step2[display_cols], use_container_width=True, hide_index=True)

        fig_gantt = ev.plot_gantt(step2)
        st.pyplot(fig_gantt, use_container_width=True)
        st.download_button("Download Figure: recommended Gantt (PNG, 400 dpi)", _figure_png_close(fig_gantt), "Fig_Recommended_Schedule_Gantt.png", "image/png")

        fig_tard = ev.plot_tardiness(step2)
        st.pyplot(fig_tard, use_container_width=True)
        st.download_button("Download Figure: trial-level tardiness (PNG, 400 dpi)", _figure_png_close(fig_tard), "Fig_Trial_Tardiness.png", "image/png")

        fig_weight = ev.plot_priority_urgency(model_used)
        st.pyplot(fig_weight, use_container_width=True)
        st.download_button("Download Figure: priority–urgency weights (PNG, 400 dpi)", _figure_png_close(fig_weight), "Fig_Priority_Urgency_Weights.png", "image/png")


        # Additional dissertation diagnostics from the final schedule.
        m1 = _model_metric_snapshot(step1)
        m2 = _model_metric_snapshot(step2)
        _active_profile, _active_desc, active_intrinsic_df, _active_workload, _active_route = _analysis_profile(
            model_used, handoff_bdays=handoff, cap_ct=cap_ct, cap_aseptic=cap_aseptic, cap_epma=cap_epma
        )
        intrinsic_n = int(active_intrinsic_df["individually_on_time_feasible"].sum()) if len(active_intrinsic_df) else None

        st.subheader("What the two-step objective changes")
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("On-time trials retained", f"{m2['on_time']}/{m2['n']}")
        q2.metric("Calendar tardiness reduction", f"{m1['total_tard_calendar'] - m2['total_tard_calendar']:,} days", delta=f"{_safe_pct(m1['total_tard_calendar'] - m2['total_tard_calendar'], m1['total_tard_calendar']):.1f}%")
        q3.metric("Maximum lateness reduction", f"{m1['max_tard_calendar'] - m2['max_tard_calendar']:,} days", delta=f"{_safe_pct(m1['max_tard_calendar'] - m2['max_tard_calendar'], m1['max_tard_calendar']):.1f}%")
        q4.metric("Weighted tardiness reduction", f"{m1['weighted_tardiness'] - m2['weighted_tardiness']:,.0f}", delta=f"{_safe_pct(m1['weighted_tardiness'] - m2['weighted_tardiness'], m1['weighted_tardiness']):.1f}%")

        if intrinsic_n is not None:
            structurally_impossible = len(model_used) - intrinsic_n
            competition_loss = max(0, intrinsic_n - int(info.get("objective_step1") or 0))
            st.markdown(
                f"**Structural decomposition.** Under the current deterministic work-duration and handoff assumptions, "
                f"**{intrinsic_n}/{len(model_used)}** studies are individually capable of meeting their transformed due date if processed alone, while "
                f"**{structurally_impossible}** are already impossible before considering shared-capacity competition. Step 1 proves that at most "
                f"**{int(info.get('objective_step1') or 0)}** can be on time simultaneously; therefore up to **{competition_loss}** additional individually-feasible studies are lost through resource competition/sequencing in this controlled queue."
            )

        fig_funnel = _plot_evidence_funnel(
            len(base_df),
            len(model_used),
            intrinsic_n if intrinsic_n is not None else len(model_used),
            int(info.get("objective_step1") or 0),
        )
        st.pyplot(fig_funnel, use_container_width=True)
        st.download_button("Download Figure: cohort-to-achievable funnel (PNG, 400 dpi)", _figure_png_close(fig_funnel), "Fig_Cohort_to_Achievable_Funnel.png", "image/png")

        fig_dumbbell = _plot_step_dumbbell(step1, step2)
        st.pyplot(fig_dumbbell, use_container_width=True)
        st.download_button("Download Figure: Step1–Step2 tardiness shifts (PNG, 400 dpi)", _figure_png_close(fig_dumbbell), "Fig_Step1_Step2_Tardiness_Shifts.png", "image/png")

        fig_slack_tard = _plot_slack_vs_tardiness(model_used, step2)
        st.pyplot(fig_slack_tard, use_container_width=True)
        st.download_button("Download Figure: slack vs tardiness (PNG, 400 dpi)", _figure_png_close(fig_slack_tard), "Fig_Slack_vs_Tardiness.png", "image/png")

        fig_route_out, route_outcomes = _plot_route_outcomes(model_used, step2)
        st.dataframe(route_outcomes, use_container_width=True, hide_index=True)
        st.caption("Route-level rates are descriptive only because subgroup sizes are small and routing is partly proxy-derived; they are not causal estimates of the effect of Aseptic/ePMA involvement.")
        st.pyplot(fig_route_out, use_container_width=True)
        st.download_button("Download Figure: outcomes by route (PNG, 400 dpi)", _figure_png_close(fig_route_out), "Fig_Outcomes_by_Route.png", "image/png")

        # Dissertation-ready data exports.
        st.subheader("Download dissertation tables")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Model input CSV", du.build_model_input_export(model_used).to_csv(index=False).encode("utf-8-sig"), "Table_Final20_Model_Input.csv", "text/csv")
        c2.download_button("Recommended schedule CSV", step2.to_csv(index=False).encode("utf-8-sig"), "Table_Final20_Recommended_Schedule.csv", "text/csv")
        c3.download_button("Clock/urgency audit CSV", ev.build_clock_urgency_audit(model_used).to_csv(index=False).encode("utf-8-sig"), "Table_Final20_Clock_Urgency_Audit.csv", "text/csv")

# -----------------------------------------------------------------------------
# 5. Dissertation robustness suite
# -----------------------------------------------------------------------------
st.header("5. Final-20 robustness and sensitivity suite")
st.write(
    "Every scenario below uses the **same model-ready subset extracted from the fixed recent 20 trials**. "
    "Only the named modelling assumption changes. This keeps sensitivity results attributable to capacity, **unobserved complexity**, duration choice, handoff or calendar assumptions rather than to a changing sample."
)

ROBUSTNESS_TIME_LIMIT_S = st.select_slider(
    "Robustness-suite solver time per stage",
    options=[2, 3, 5, 10, 15, 30],
    value=3,
    help=(
        "FAST default = 3 seconds. The robustness suite is mainly testing whether the Step-1 maximum "
        "on-time count changes when one assumption changes. In this cohort Step 1 normally solves in a "
        "fraction of a second, so a long Step-2 search is not needed for the primary sensitivity conclusion. "
        "Use 10–30 seconds only when you specifically want more stable secondary tardiness values."
    ),
)
st.caption(
    f"**Fast structural mode:** up to {ROBUSTNESS_TIME_LIMIT_S} seconds per solver stage. "
    "Interpret the robustness suite primarily through **Step-1 status and on-time count**. "
    "The 900-second primary solve remains the dissertation headline result; sensitivity Step-2 tardiness "
    "is secondary/descriptive unless that scenario also reaches OPTIMAL."
)

weekday_diag = _weekday_budget_diagnostic(model_df)
with st.expander("Common-Day-0 weekday artefact diagnostic (no optimisation required)", expanded=False):
    st.dataframe(weekday_diag, use_container_width=True, hide_index=True)
    weekday_spread = float(weekday_diag["Mean available business days"].max() - weekday_diag["Mean available business days"].min())
    st.write(
        f"Across Monday–Friday anchors, the mean business-day opportunity differs by **{weekday_spread:.2f} day(s)** in this cohort. "
        "This directly quantifies the calendar artefact created by preserving calendar-day slack while standardising the release weekday."
    )
    fig_weekday = _plot_weekday_budget(weekday_diag)
    st.pyplot(fig_weekday, use_container_width=True)
    st.download_button("Download Figure: weekday alignment diagnostic (PNG, 400 dpi)", _figure_png_close(fig_weekday), "Fig_Weekday_Alignment_Diagnostic.png", "image/png")


def _run_robustness_suite():
    rows = []

    # Build scenarios as (family, label, df, anchor, handoff, capacities, mode, target_days).
    scenarios = []
    scenarios.append(("Baseline", "Baseline", ready_df.copy(), ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, 55))

    # A. Capacity OAT.
    for v in (2, 3, 4, 5, 6):
        if v != int(cap_ct):
            scenarios.append(("Capacity", f"CT capacity = {v}", ready_df.copy(), ANCHOR, handoff, v, cap_aseptic, cap_epma, ct_mode, 55))
    for v in (1, 2):
        if v != int(cap_aseptic):
            scenarios.append(("Capacity", f"Aseptic capacity = {v}", ready_df.copy(), ANCHOR, handoff, cap_ct, v, cap_epma, ct_mode, 55))
    # ePMA is held fixed at the selected baseline (default 1) in the main capacity sensitivity.
    # This keeps the capacity experiment aligned with the current operational assumption rather than inventing an unsupported range.

    # B. Complexity uncertainty: all tiers are unobserved retrospectively, so bracket the result
    # with global Simple / Moderate / Complex stress tests while keeping the conservative upper-bound duration rule.
    for tier in ("Simple", "Moderate", "Complex"):
        edit_tier = edited.copy()
        edit_tier["CT_complexity"] = tier
        edit_tier.loc[edit_tier["Aseptic route"].eq("Y"), "Aseptic_complexity"] = tier
        edit_tier.loc[~edit_tier["Aseptic route"].eq("Y"), "Aseptic_complexity"] = "N/A"
        edit_tier.loc[edit_tier["ePMA route"].eq("Y"), "ePMA_complexity"] = tier
        edit_tier.loc[~edit_tier["ePMA route"].eq("Y"), "ePMA_complexity"] = "N/A"
        alt = du.apply_manual_edits_and_durations(
            base_df, edit_tier, duration_ranges=custom_ranges, duration_resolution="upper"
        )
        alt = alt.loc[alt["model_ready"].fillna(False).astype(bool)].copy().reset_index(drop=True)
        is_same = (tier == "Moderate" and resolution == "upper" and
                   ready_df["CT_complexity"].astype(str).eq("Moderate").all())
        if not is_same:
            scenarios.append(("Complexity", f"All required workstreams = {tier} complexity (upper-bound durations)", alt, ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, 55))

    # C. Duration resolution: lower/midpoint/upper within the currently assigned complexity tiers.
    for res_name in ("lower", "midpoint", "upper"):
        if res_name == resolution:
            continue
        alt = du.apply_manual_edits_and_durations(
            base_df, edited, duration_ranges=custom_ranges, duration_resolution=res_name
        )
        alt = alt.loc[alt["model_ready"].fillna(False).astype(bool)].copy().reset_index(drop=True)
        scenarios.append(("Duration", f"All durations = {res_name}", alt, ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, 55))

    # D. Exploratory phase-informed complexity proxy.
    # This is NOT the primary baseline and is created only when phase is observed.
    if "phase_complexity_suggestion" in ready_df.columns:
        valid_phase = ready_df["phase_complexity_suggestion"].isin(["Simple", "Moderate", "Complex"])
        if valid_phase.any():
            edit_phase = edited.copy()
            base_phase_lookup = dict(
                zip(base_df["trial_id"].astype(str), base_df["phase_complexity_suggestion"].astype(str))
            )
            for ridx in edit_phase.index:
                tr_name = str(edit_phase.at[ridx, "trial_id"])
                suggested = base_phase_lookup.get(tr_name, "Unavailable")
                if suggested not in {"Simple", "Moderate", "Complex"}:
                    continue
                edit_phase.at[ridx, "CT_complexity"] = suggested
                if str(edit_phase.at[ridx, "Aseptic route"]) == "Y":
                    edit_phase.at[ridx, "Aseptic_complexity"] = suggested
                if str(edit_phase.at[ridx, "ePMA route"]) == "Y":
                    edit_phase.at[ridx, "ePMA_complexity"] = suggested

            alt_phase = du.apply_manual_edits_and_durations(
                base_df, edit_phase, duration_ranges=custom_ranges, duration_resolution=resolution
            )
            alt_phase = alt_phase.loc[
                alt_phase["model_ready"].fillna(False).astype(bool)
            ].copy().reset_index(drop=True)
            scenarios.append((
                "Phase proxy",
                f"Phase-informed provisional complexity ({int(valid_phase.sum())}/{len(ready_df)} model-ready trials with phase)",
                alt_phase, ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, 55
            ))

    # E. Handoff.
    for h in (0, 2, 5):
        if h != int(handoff):
            scenarios.append(("Handoff", f"CT→specialist handoff = {h}d", ready_df.copy(), ANCHOR, h, cap_ct, cap_aseptic, cap_epma, ct_mode, 55))

    # F. Structural interpretation of CT capacity occupancy.
    other_mode = "ct_own_duration_only" if ct_mode == "continuous" else "continuous"
    other_label = "CT own-duration only" if other_mode == "ct_own_duration_only" else "Continuous CT occupancy"
    scenarios.append(("CT occupancy", other_label, ready_df.copy(), ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, other_mode, 55))

    # G. Common-Day-0 weekday sensitivity: preserve each trial's calendar slack but change the common weekday.
    for shift in (1, 2, 3, 4):  # Tuesday-Friday; Monday is baseline.
        a = ANCHOR + pd.Timedelta(days=shift)
        alt = ready_df.copy()
        alt["release_date"] = a
        alt["model_due_date"] = [a + pd.Timedelta(days=int(x)) for x in alt["historical_slack_days_at_scheduling_ready_point"]]
        scenarios.append(("Anchor weekday", f"Common Day 0 = {a.day_name()}", alt, a, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, 55))

    # H. Internal target/buffer sensitivity. 55 is the baseline; 60 removes the five-day buffer,
    # while 50 is an exploratory stricter stress-test. Historical ready position is recomputed consistently.
    for target in (50, 60):
        alt = ready_df.copy()
        delta = int(target - 55)
        alt["model_due_date"] = [
            ANCHOR + pd.Timedelta(days=int(x) + delta)
            for x in alt["historical_slack_days_at_scheduling_ready_point"]
        ]
        scenarios.append(("Internal target", f"Internal target = {target} calendar days", alt, ANCHOR, handoff, cap_ct, cap_aseptic, cap_epma, ct_mode, target))

    progress = st.progress(0, text="Preparing robustness scenarios...")
    status = st.empty()
    for idx, (family, label, df_s, anchor_s, h_s, cct, casp, cep, mode_s, target_s) in enumerate(scenarios, start=1):
        status.info(f"Scenario {idx}/{len(scenarios)} · {family}: {label}")
        try:
            res = sv.solve_schedule_dissertation(
                df_s,
                today=anchor_s,
                specialist_handoff_bdays=int(h_s),
                cap_ct=int(cct), cap_aseptic=int(casp), cap_epma=int(cep),
                horizon_bdays=300,
                time_limit_s=ROBUSTNESS_TIME_LIMIT_S,
                target_days=int(target_s),
                ct_capacity_mode=mode_s,
                num_search_workers=2,
                diagnose_step1_ambiguity=False,
            )
            met = _solve_metrics(res)
            rows.append({
                "Scenario family": family,
                "Scenario": label,
                "CT capacity": int(cct), "Aseptic capacity": int(casp), "ePMA capacity": int(cep),
                "Handoff (bdays)": int(h_s), "CT occupancy": mode_s, "Target days": int(target_s),
                **met,
                "Error": "",
            })
        except Exception as exc:
            rows.append({
                "Scenario family": family, "Scenario": label,
                "CT capacity": int(cct), "Aseptic capacity": int(casp), "ePMA capacity": int(cep),
                "Handoff (bdays)": int(h_s), "CT occupancy": mode_s, "Target days": int(target_s),
                "On-time trials": None, "On-time %": None, "Total tardiness (calendar days)": None,
                "Maximum tardiness (calendar days)": None, "Weighted tardiness": None,
                "Step1 status": "ERROR", "Step2 status": "ERROR", "Step2 gap %": None,
                "Runtime (s)": None, "Error": str(exc),
            })
        # CP-SAT models can retain substantial native memory until references are
        # released. Drop the scenario result before moving to the next solve.
        try:
            del res
        except Exception:
            pass
        gc.collect()
        progress.progress(idx / len(scenarios), text=f"Completed {idx}/{len(scenarios)} robustness scenarios")
    status.empty(); progress.empty()
    return pd.DataFrame(rows)


with st.expander("What each sensitivity test can tell you", expanded=True):
    st.markdown(
        """
- **Capacity (CT 2–6; Aseptic 1–2; ePMA held at baseline 1):** identifies threshold/bottleneck behaviour. If reducing CT capacity worsens on-time performance but increasing it beyond a point does not help, that suggests a **capacity threshold followed by a plateau** rather than a simple 'more staff always fixes it' relationship. Stability to Aseptic 1–2 suggests Aseptic capacity is not the binding constraint **in this controlled cohort under these duration assumptions**; it is not proof that Aseptic capacity never matters operationally.
- **Handoff (0/2/5 working days):** measures how dependent the result is on internal coordination speed. A stable on-time count suggests the sequencing result is not driven by the exact handoff assumption; deterioration at 5 days quantifies the value of avoiding slow specialist referral.
- **Complexity (all Simple / Moderate / Complex):** directly addresses the fact that retrospective complexity labels are missing. It gives stress-test bounds rather than pretending that the baseline Moderate label is observed truth.
- **Duration point (lower / midpoint / upper):** separates uncertainty **within** an assigned complexity tier from uncertainty about the complexity tier itself.
- **Priority effect:** compares equal organisational priority with the supplied/estimated scores. With a narrow score range (for example 25–35), a small effect is plausible and should be reported as limited discrimination in the available score signal, especially when values rely on stakeholder recall.
- **Step 1 vs Step 2:** asks whether lateness can be reduced **without sacrificing the proven maximum number of on-time trials**. Total, maximum and weighted tardiness plus trial-level dumbbells show where the benefit comes from.
- **Individual feasibility decomposition:** separates studies that are already impossible by their deadline even in isolation from additional losses caused by shared-capacity competition.
- **CT occupancy / weekday / 50–55–60 target checks:** test structural and calendar choices that could otherwise be hidden modelling artefacts.
        """
    )

st.info(
    f"Expected ceiling for the current **19-scenario** robustness screen is roughly "
    f"**{19 * ROBUSTNESS_TIME_LIMIT_S / 60:.1f} minutes of Step-2 search** plus small overhead. "
    "With the 3-second default this should be around a minute, rather than tens of minutes."
)

if st.button("Run full dissertation robustness suite", use_container_width=True, disabled=run_disabled):
    with st.spinner("Running capacity, complexity, duration, handoff, structural, weekday and internal-target checks..."):
        robust = _run_robustness_suite()
        st.session_state["robustness_df"] = robust
        st.session_state["robustness_signature"] = signature

if (
    "robustness_df" in st.session_state
    and st.session_state.get("robustness_signature") == signature
):
    robust = st.session_state["robustness_df"]
    st.success(f"Robustness suite completed: {len(robust)} scenarios.")
    st.caption(
        "Memory-safe mode: only the compact scenario table is kept in session state; Matplotlib figures are closed "
        "immediately after their PNG download bytes are created."
    )
    st.dataframe(robust, use_container_width=True, hide_index=True)

    if robust["Error"].astype(str).str.len().gt(0).any():
        st.warning("At least one scenario returned an error; see the Error column. Other scenario results remain usable.")

    base_row = robust[robust["Scenario family"] == "Baseline"].iloc[0]
    baseline_ot = int(base_row["On-time trials"]) if pd.notna(base_row["On-time trials"]) else 0

    # Capacity figure using the existing dissertation plotting helper.
    cap_view = robust[robust["Scenario family"].isin(["Baseline", "Capacity"])].copy()
    if len(cap_view):
        fig_cap = ev.plot_capacity_sensitivity(cap_view)
        st.pyplot(fig_cap, use_container_width=True)
        st.download_button("Download Figure: capacity sensitivity (PNG, 400 dpi)", _figure_png_close(fig_cap), "Fig_Capacity_Sensitivity.png", "image/png")

    fig_robust = _plot_robustness_delta(robust, baseline_ot)
    st.pyplot(fig_robust, use_container_width=True)
    st.download_button("Download Figure: robustness overview (PNG, 400 dpi)", _figure_png_close(fig_robust), "Fig_Robustness_Overview.png", "image/png")

    # Compact family-specific tables and downloadable figures for Chapter 5.
    for fam in ["Capacity", "Complexity", "Duration", "Handoff", "CT occupancy", "Anchor weekday", "Internal target"]:
        view = robust[robust["Scenario family"].isin(["Baseline", fam])].copy()
        if len(view) > 1:
            st.subheader(f"{fam} sensitivity")
            st.dataframe(
                view[["Scenario", "On-time trials", "On-time %", "Total tardiness (calendar days)", "Maximum tardiness (calendar days)", "Weighted tardiness", "Step1 status", "Step2 status", "Step2 gap %"]],
                use_container_width=True, hide_index=True,
            )
            fig_family = _plot_family_sensitivity(view, fam)
            st.pyplot(fig_family, use_container_width=True)
            safe_fam = fam.replace(" ", "_")
            st.download_button(
                f"Download Figure: {fam} sensitivity (PNG, 400 dpi)",
                _figure_png_close(fig_family),
                f"Fig_{safe_fam}_Sensitivity.png", "image/png", key=f"dl_family_{safe_fam}"
            )
            st.download_button(
                f"Download Table: {fam} sensitivity (CSV)",
                view.to_csv(index=False).encode("utf-8-sig"),
                f"Table_{safe_fam}_Sensitivity.csv", "text/csv", key=f"dl_table_family_{safe_fam}"
            )

    # Auto-generated, cautious dissertation findings.
    st.subheader("Automatically extracted robustness findings")
    findings = []
    cap_only = robust[robust["Scenario family"] == "Capacity"].copy()
    if len(cap_only):
        worse = cap_only[pd.to_numeric(cap_only["On-time trials"], errors="coerce") < baseline_ot]
        same = cap_only[pd.to_numeric(cap_only["On-time trials"], errors="coerce") == baseline_ot]
        better = cap_only[pd.to_numeric(cap_only["On-time trials"], errors="coerce") > baseline_ot]
        if len(worse):
            findings.append("At least one lower/alternative capacity assumption reduces the maximum achievable on-time count, showing that the primary objective is capacity-sensitive in part of the tested range.")
        if len(same):
            findings.append("Several capacity changes leave the on-time count unchanged, indicating a plateau region in which extra nominal capacity does not improve the primary objective under the current deadlines and duration assumptions.")
        if len(better):
            findings.append("At least one tested capacity increase improves the on-time count, identifying a capacity lever with direct primary-objective benefit in this scenario.")

    cpx = robust[robust["Scenario family"] == "Complexity"]
    if len(cpx):
        vals = pd.to_numeric(cpx["On-time trials"], errors="coerce").dropna().tolist() + [baseline_ot]
        if vals and max(vals) != min(vals):
            findings.append(
                "The maximum on-time count changes across the all-Simple / all-Moderate / all-Complex stress tests. Because retrospective complexity is unobserved, complexity classification is therefore a material uncertainty and the baseline Moderate assumption should be interpreted alongside these bounds."
            )
        else:
            findings.append(
                "The maximum on-time count is unchanged across the tested all-Simple / all-Moderate / all-Complex upper-bound scenarios, indicating that the primary objective is structurally robust to the missing complexity labels within these stress-test bounds."
            )

    dur = robust[robust["Scenario family"] == "Duration"]
    if len(dur):
        vals = pd.to_numeric(dur["On-time trials"], errors="coerce").dropna().tolist() + [baseline_ot]
        if vals and max(vals) != min(vals):
            findings.append("The on-time count changes across lower/midpoint/upper duration assumptions, so duration estimation is a material source of model uncertainty and should be reported as such.")
        else:
            findings.append("The on-time count is unchanged across the tested duration-resolution scenarios, supporting robustness of the primary objective to the lower/midpoint/upper point choice within the stated ranges.")

    hdf = robust[robust["Scenario family"] == "Handoff"]
    if len(hdf):
        vals = pd.to_numeric(hdf["On-time trials"], errors="coerce").dropna().tolist() + [baseline_ot]
        findings.append(
            "The primary objective is " + ("sensitive" if vals and max(vals) != min(vals) else "stable") +
            " across the tested 0/2/5-working-day CT-to-specialist handoff assumptions."
        )

    occ = robust[robust["Scenario family"] == "CT occupancy"]
    if len(occ):
        alt_ot = pd.to_numeric(occ["On-time trials"], errors="coerce").dropna()
        if len(alt_ot):
            findings.append(
                "Changing the CT-capacity interpretation from the baseline to the alternative " +
                ("changes" if int(alt_ot.iloc[0]) != baseline_ot else "does not change") +
                " the maximum on-time count."
            )

    wdf = robust[robust["Scenario family"] == "Anchor weekday"]
    if len(wdf):
        vals = pd.to_numeric(wdf["On-time trials"], errors="coerce").dropna().tolist() + [baseline_ot]
        findings.append(
            "Changing only the common Day-0 weekday " +
            ("changes" if vals and max(vals) != min(vals) else "does not change") +
            " the on-time count in the tested Monday–Friday anchors; this quantifies the practical importance of the weekday-alignment limitation."
        )

    for f in findings:
        st.markdown(f"- {f}")

    st.download_button(
        "Download full robustness table (CSV)",
        robust.to_csv(index=False).encode("utf-8-sig"),
        "Table_Full_Robustness_Suite.csv",
        "text/csv",
    )


# -----------------------------------------------------------------------------
# 5B. Trial-level complexity perturbation / recommendation stability
# -----------------------------------------------------------------------------
st.header("5B. Trial-level complexity perturbation: does missing complexity change the recommendation?")
st.markdown(
    """
The global all-Simple/all-Moderate/all-Complex stress test asks whether **overall workload severity** changes the model result.
This analysis asks a different question: **if the complexity classification of just one trial is wrong, how much does the recommended sequence move?**

For each model-ready trial, all other trials are left unchanged and only that trial is reclassified once as **Simple** and once as **Complex**.
For the perturbed trial, the same tier is applied to CT and to any required Aseptic/ePMA workstream. This is intentionally a stress test of the
*trial-level complexity label*, not a claim that every workstream must truly have identical complexity.

The analysis reports both the perturbed trial's own movement and the ripple through the whole recommendation:
- mean / maximum absolute rank change across all trials,
- Spearman rank correlation with the same-budget baseline,
- Top-5 overlap,
- on-time-set identity changes,
- CT-start-date shifts,
- and whether the maximum on-time count changes.

**Why a separate same-budget baseline?** Recommendation order is a Step-2 output. If Step 2 is FEASIBLE rather than proven OPTIMAL,
some rank variation can come from solver search. The perturbation baseline and every perturbation therefore use the **same time limit**
so that complexity scenarios are not compared against a baseline that received a much larger computational budget.
    """
)

COMPLEXITY_PERTURB_TIME_LIMIT_S = st.select_slider(
    "Complexity-perturbation solve time per stage",
    options=[3, 5, 10, 15, 30],
    value=5,
    help=(
        "FAST default = 5 seconds. There are two perturbations per model-ready trial plus one same-budget reference, "
        "so long limits multiply quickly. Use the 5-second run as a screening analysis; if a small number of trials appear "
        "highly influential, re-run with 15–30 seconds to check that their rank shifts are not solver-search noise."
    ),
)
n_cpx_scenarios = 2 * len(ready_df) + 1
st.caption(
    f"This run contains **{n_cpx_scenarios} solves** including the same-budget reference. "
    f"At {COMPLEXITY_PERTURB_TIME_LIMIT_S}s per stage the theoretical Step-2 ceiling is about "
    f"**{(n_cpx_scenarios * COMPLEXITY_PERTURB_TIME_LIMIT_S) / 60:.1f} minutes**, but many solves may finish earlier. "
    "Rank-stability findings remain descriptive whenever Step 2 is FEASIBLE rather than OPTIMAL."
)

def _run_trial_complexity_perturbations():
    # Fair reference: current model input, but solved with the SAME computational
    # budget used by every trial-level perturbation.
    ref_result = sv.solve_schedule_dissertation(
        ready_df.copy(),
        today=ANCHOR,
        specialist_handoff_bdays=int(handoff),
        cap_ct=int(cap_ct),
        cap_aseptic=int(cap_aseptic),
        cap_epma=int(cap_epma),
        horizon_bdays=300,
        time_limit_s=int(COMPLEXITY_PERTURB_TIME_LIMIT_S),
        target_days=55,
        ct_capacity_mode=ct_mode,
        num_search_workers=2,
        diagnose_step1_ambiguity=False,
    )
    ref_schedule = ref_result.get("step2_result")
    if ref_schedule is None:
        raise RuntimeError("The same-budget complexity reference solve did not return a Step-2 schedule.")

    ref_info = ref_result.get("info", {})
    reference_metrics = {
        "Reference Step1 status": ref_info.get("status1"),
        "Reference Step2 status": ref_info.get("status2"),
        "Reference Step2 gap %": ref_info.get("step2_optimality_gap_pct"),
        "Reference on-time trials": int(ref_schedule["on_time_rec"].astype(bool).sum()),
    }

    rows = []
    ripple_frames = []
    trials = ready_df["trial_id"].astype(str).tolist()
    total = len(trials) * 2
    progress = st.progress(0, text="Preparing trial-level complexity perturbations...")
    status = st.empty()
    done = 0

    for trial in trials:
        for tier in ("Simple", "Complex"):
            done += 1
            status.info(f"Complexity perturbation {done}/{total}: {trial} → {tier}")

            edit_alt = edited.copy()
            mask = edit_alt["trial_id"].astype(str).eq(str(trial))
            if not mask.any():
                rows.append({
                    "Perturbed trial": trial,
                    "Assigned complexity": tier,
                    "Error": "Trial not found in editable final-20 table",
                })
                progress.progress(done / total, text=f"Completed {done}/{total}")
                continue

            # Trial-level complexity perturbation: change CT and any required
            # specialist workstreams for THIS trial only.
            edit_alt.loc[mask, "CT_complexity"] = tier

            if str(edit_alt.loc[mask, "Aseptic route"].iloc[0]) == "Y":
                edit_alt.loc[mask, "Aseptic_complexity"] = tier
            else:
                edit_alt.loc[mask, "Aseptic_complexity"] = "N/A"

            if str(edit_alt.loc[mask, "ePMA route"].iloc[0]) == "Y":
                edit_alt.loc[mask, "ePMA_complexity"] = tier
            else:
                edit_alt.loc[mask, "ePMA_complexity"] = "N/A"

            try:
                alt_all = du.apply_manual_edits_and_durations(
                    base_df,
                    edit_alt,
                    duration_ranges=custom_ranges,
                    duration_resolution=resolution,
                )
                alt = alt_all.loc[
                    alt_all["model_ready"].fillna(False).astype(bool)
                ].copy().reset_index(drop=True)

                # The cohort must stay identical. Complexity is not allowed to
                # change inclusion/exclusion; if it does, flag it rather than
                # silently comparing different samples.
                if set(alt["trial_id"].astype(str)) != set(ready_df["trial_id"].astype(str)):
                    raise RuntimeError(
                        "Perturbation changed the model-ready cohort; recommendation stability requires an identical trial set."
                    )

                res = sv.solve_schedule_dissertation(
                    alt,
                    today=ANCHOR,
                    specialist_handoff_bdays=int(handoff),
                    cap_ct=int(cap_ct),
                    cap_aseptic=int(cap_aseptic),
                    cap_epma=int(cap_epma),
                    horizon_bdays=300,
                    time_limit_s=int(COMPLEXITY_PERTURB_TIME_LIMIT_S),
                    target_days=55,
                    ct_capacity_mode=ct_mode,
                    diagnose_step1_ambiguity=False,
                )
                s2 = res.get("step2_result")
                info = res.get("info", {})
                if s2 is None:
                    raise RuntimeError("No Step-2 schedule returned.")

                comp, ripple = _complexity_schedule_comparison(
                    ref_schedule, s2, trial, tier
                )
                scenario_on_time = int(s2["on_time_rec"].astype(bool).sum())
                comp.update({
                    "Δ on-time trials": scenario_on_time - reference_metrics["Reference on-time trials"],
                    "Scenario on-time trials": scenario_on_time,
                    "Step1 status": info.get("status1"),
                    "Step2 status": info.get("status2"),
                    "Step2 gap %": (
                        round(float(info.get("step2_optimality_gap_pct")), 3)
                        if info.get("step2_optimality_gap_pct") is not None
                        else None
                    ),
                    "Runtime (s)": round(
                        float(info.get("runtime_step1_s") or 0.0)
                        + float(info.get("runtime_step2_s") or 0.0),
                        2,
                    ),
                    "Error": "",
                })
                rows.append(comp)
                ripple_frames.append(ripple)

            except Exception as exc:
                rows.append({
                    "Perturbed trial": trial,
                    "Assigned complexity": tier,
                    "Own rank shift (+ = later)": None,
                    "Own CT-start shift (bdays)": None,
                    "Own on-time before": None,
                    "Own on-time after": None,
                    "Trials changing rank": None,
                    "Mean absolute rank change": None,
                    "Maximum absolute rank change": None,
                    "Spearman rank correlation": None,
                    "Top-5 overlap": None,
                    "On-time identity changes": None,
                    "On-time set overlap": None,
                    "Mean absolute CT-start shift (bdays)": None,
                    "Δ on-time trials": None,
                    "Scenario on-time trials": None,
                    "Step1 status": "ERROR",
                    "Step2 status": "ERROR",
                    "Step2 gap %": None,
                    "Runtime (s)": None,
                    "Error": str(exc),
                })

            try:
                del res
            except Exception:
                pass
            gc.collect()
            progress.progress(done / total, text=f"Completed {done}/{total} perturbations")

    status.empty()
    progress.empty()
    summary = pd.DataFrame(rows)
    ripple_all = (
        pd.concat(ripple_frames, ignore_index=True)
        if ripple_frames
        else pd.DataFrame(columns=["Perturbed trial", "Assigned complexity", "Affected trial", "rank_shift", "CT_start_shift_bdays", "on_time_changed"])
    )
    return summary, ripple_all, reference_metrics, ref_schedule


if st.button(
    "Run one-trial-at-a-time complexity perturbation",
    use_container_width=True,
    disabled=run_disabled,
):
    with st.spinner(
        "Re-solving the same final-20 model-ready cohort while changing one trial's complexity at a time..."
    ):
        try:
            cpx_summary, cpx_ripple, cpx_ref_metrics, cpx_ref_schedule = _run_trial_complexity_perturbations()
            st.session_state["complexity_perturb_summary"] = cpx_summary
            st.session_state["complexity_perturb_ripple"] = cpx_ripple
            st.session_state["complexity_perturb_reference"] = {
                "metrics": cpx_ref_metrics,
                "schedule": cpx_ref_schedule,
                "time_limit_s": int(COMPLEXITY_PERTURB_TIME_LIMIT_S),
            }
            st.session_state["complexity_perturb_signature"] = signature
        except Exception as exc:
            st.error(f"Complexity perturbation analysis could not be completed: {exc}")

if (
    "complexity_perturb_summary" in st.session_state
    and st.session_state.get("complexity_perturb_signature") == signature
):
    cpx_summary = st.session_state["complexity_perturb_summary"]
    cpx_ripple = st.session_state.get("complexity_perturb_ripple", pd.DataFrame())
    cpx_ref = st.session_state.get("complexity_perturb_reference", {})
    cpx_ref_metrics = cpx_ref.get("metrics", {})

    st.success(
        f"Trial-level complexity perturbation completed: "
        f"{int(cpx_summary['Error'].astype(str).eq('').sum())}/{len(cpx_summary)} scenarios returned results."
    )
    st.caption(
        f"Same-budget reference: Step 1 **{cpx_ref_metrics.get('Reference Step1 status')}**, "
        f"Step 2 **{cpx_ref_metrics.get('Reference Step2 status')}**, "
        f"gap **{cpx_ref_metrics.get('Reference Step2 gap %') if cpx_ref_metrics.get('Reference Step2 gap %') is not None else 'N/A'}%**, "
        f"on-time **{cpx_ref_metrics.get('Reference on-time trials', 'N/A')}**."
    )

    good_cpx = cpx_summary[cpx_summary["Error"].astype(str).eq("")].copy()
    if len(good_cpx):
        median_rho = float(pd.to_numeric(good_cpx["Spearman rank correlation"], errors="coerce").median())
        median_mar = float(pd.to_numeric(good_cpx["Mean absolute rank change"], errors="coerce").median())
        max_rank = int(pd.to_numeric(good_cpx["Maximum absolute rank change"], errors="coerce").max())
        ontime_changed_n = int((pd.to_numeric(good_cpx["Δ on-time trials"], errors="coerce").fillna(0) != 0).sum())
        median_top5 = float(pd.to_numeric(good_cpx["Top-5 overlap"], errors="coerce").median())

        q1, q2, q3, q4, q5 = st.columns(5)
        q1.metric("Median rank correlation", f"{median_rho:.3f}")
        q2.metric("Median mean |rank shift|", f"{median_mar:.2f}")
        q3.metric("Largest observed rank shift", max_rank)
        q4.metric("Scenarios changing on-time count", f"{ontime_changed_n}/{len(good_cpx)}")
        q5.metric("Median Top-5 overlap", f"{median_top5:.1f}/5")

        st.dataframe(
            good_cpx.sort_values(
                ["Mean absolute rank change", "Maximum absolute rank change"],
                ascending=[False, False],
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download Table: trial-level complexity perturbation summary (CSV)",
            good_cpx.to_csv(index=False).encode("utf-8-sig"),
            "Table_Trial_Level_Complexity_Perturbation.csv",
            "text/csv",
        )

        fig_cpx_own, cpx_own_matrix = _plot_complexity_own_shift_heatmap(good_cpx)
        st.pyplot(fig_cpx_own, use_container_width=True)
        st.download_button(
            "Download Figure: complexity own-rank heatmap (PNG, 400 dpi)",
            _figure_png_close(fig_cpx_own),
            "Fig_Complexity_Own_Rank_Shift_Heatmap.png",
            "image/png",
        )

        fig_cpx_inf, cpx_influence = _plot_complexity_influence(good_cpx)
        st.pyplot(fig_cpx_inf, use_container_width=True)
        st.download_button(
            "Download Figure: complexity influence by trial (PNG, 400 dpi)",
            _figure_png_close(fig_cpx_inf),
            "Fig_Complexity_Influence_by_Trial.png",
            "image/png",
        )
        st.download_button(
            "Download Table: complexity influence by trial (CSV)",
            cpx_influence.to_csv(index=False).encode("utf-8-sig"),
            "Table_Complexity_Influence_by_Trial.csv",
            "text/csv",
        )

        if len(cpx_ripple):
            fig_ripple_s, ripple_s_matrix = _plot_complexity_ripple_heatmap(cpx_ripple, "Simple")
            st.pyplot(fig_ripple_s, use_container_width=True)
            st.download_button(
                "Download Figure: Simple perturbation ripple heatmap (PNG, 400 dpi)",
                _figure_png_close(fig_ripple_s),
                "Fig_Complexity_Simple_Ripple_Heatmap.png",
                "image/png",
            )

            fig_ripple_c, ripple_c_matrix = _plot_complexity_ripple_heatmap(cpx_ripple, "Complex")
            st.pyplot(fig_ripple_c, use_container_width=True)
            st.download_button(
                "Download Figure: Complex perturbation ripple heatmap (PNG, 400 dpi)",
                _figure_png_close(fig_ripple_c),
                "Fig_Complexity_Complex_Ripple_Heatmap.png",
                "image/png",
            )
            st.download_button(
                "Download Table: full complexity recommendation ripple (CSV)",
                cpx_ripple.to_csv(index=False).encode("utf-8-sig"),
                "Table_Complexity_Recommendation_Ripple.csv",
                "text/csv",
            )

        st.subheader("How to interpret this in the dissertation")
        if ontime_changed_n == 0:
            st.markdown(
                f"Across the **{len(good_cpx)}** successful one-trial perturbations, none changed the maximum on-time count. "
                f"The median recommendation-rank correlation was **{median_rho:.3f}**, while the median mean absolute rank movement was **{median_mar:.2f} positions**. "
                "This supports robustness of the **primary service-level result** to trial-level complexity uncertainty, while any visible rank movement should still be reported as uncertainty in the detailed sequence."
            )
        else:
            st.markdown(
                f"**{ontime_changed_n}/{len(good_cpx)}** successful one-trial complexity perturbations changed the on-time count, "
                f"and the largest observed rank movement was **{max_rank} positions**. "
                "Under the tested assumptions, the missing complexity label is therefore capable of changing not only the detailed order but also the primary schedule outcome."
            )

        most_influential = cpx_influence.sort_values(
            "max_mean_abs_rank_change", ascending=False
        ).head(5)["Perturbed trial"].astype(str).tolist()
        st.markdown(
            "**Operational implication.** If the heatmaps show material movement, that does not invalidate the model; it identifies an input that should be captured more reliably before operational use. "
            "A practical recommendation would be to introduce a lightweight prospective complexity field (for example Simple/Moderate/Complex with a short definition) at study handover, "
            "especially for trials whose perturbations create the largest recommendation changes. "
            f"In this run the highest-sensitivity trials are: **{', '.join(most_influential)}**."
        )
        st.info(
            "**Trial phase as a future proxy:** Phase 1/2/3 is not automatically converted to complexity in the current model. "
            "If phase data become available, use them first as an exploratory validation variable: test whether earlier-phase studies actually show longer Pharmacy work durations, more specialist routing, or higher stakeholder-assessed complexity in this dataset. "
            "If that relationship is supported and stakeholders agree, phase could become one input to a prospective complexity rule. "
            "Early phase and complexity are related concepts, but they are not synonymous, so an automatic Phase 1 = Complex mapping would be too strong without validation."
        )

# -----------------------------------------------------------------------------
# 6. Dissertation-ready interpretation
# -----------------------------------------------------------------------------
st.header("6. Dissertation-ready interpretation")

if "primary_result" in st.session_state:
    result = st.session_state["primary_result"]
    step2 = result.get("step2_result")
    info = result.get("info", {})
    if step2 is not None:
        m = _model_metric_snapshot(step2)
        _prof_now, _desc_now, _intr_now, _work_now, _route_now = _analysis_profile(
            st.session_state["model_used"], handoff_bdays=handoff, cap_ct=cap_ct, cap_aseptic=cap_aseptic, cap_epma=cap_epma
        )
        intrinsic_n = int(_intr_now["individually_on_time_feasible"].sum()) if len(_intr_now) else 0
        impossible_n = len(ready_df) - intrinsic_n
        competition_n = max(0, intrinsic_n - int(info.get("objective_step1") or 0))
        st.markdown(
            f"**Headline result.** In the controlled common-queue experiment, Step 1 scheduled **{int(info.get('objective_step1') or 0)}/{len(step2)}** "
            f"studies on time ({m['on_time_pct']:.1f}%). Step 1 status was **{info.get('status1')}**. "
            f"Step 2 preserved that on-time count and returned a weighted tardiness of **{m['weighted_tardiness']:,.2f}** "
            f"with solver status **{info.get('status2')}** and an observed best-bound gap of "
            f"**{info.get('step2_optimality_gap_pct'):.2f}%**."
        )
        st.markdown(
            f"**Why trials miss the deadline.** Under the current deterministic assumptions, **{impossible_n}** model-ready trial(s) are individually unable to meet their transformed due date even with no resource competition. "
            f"Among the **{intrinsic_n}** individually-feasible studies, the shared-capacity schedule can place at most **{int(info.get('objective_step1') or 0)}** on time, leaving an additional **{competition_n}** potential misses attributable to competition/sequencing in this experiment."
        )
        if ready_df["priority_score"].astype(float).nunique() == 1:
            st.markdown(
                "**Priority interpretation.** All currently included trials carry the same provisional priority score of 30. Therefore, variation in Step-2 weights comes from historical deadline urgency, not from empirically observed organisational priority differences."
            )
else:
    st.info("Run the primary optimisation to generate dynamic dissertation-ready findings here.")

# -----------------------------------------------------------------------------
# 7. Methodological justification
# -----------------------------------------------------------------------------
st.header("7. Methodological justification")
st.markdown(
    """
- **Why a common Day 0?** The historical studies occurred at different calendar dates. Leaving them on their original dates would create little simultaneous resource competition and would not meaningfully test the sequencing mechanism. The controlled experiment therefore standardises the release opportunity while preserving each study's historical calendar-day slack at the point it became scheduling-ready.
- **Why `ready = max(clock, Pharmacy notified)`?** The formal 55-day model clock remains anchored to the later of HRA approval and site selection, but the optimiser should not schedule Pharmacy work before Pharmacy has been notified. This keeps the performance clock and scheduling availability conceptually separate.
- **Why 55 rather than 60 days?** The model uses a five-calendar-day internal buffer inside the formal 60-day site target. The 55-day quantity is a modelling deadline, not a claim that national policy uses 55 days.
- **Why Moderate complexity when the historical label is missing?** Moderate is the middle tier and therefore avoids silently classifying every unobserved trial as either easiest or hardest. The upper bound is then used within that tier. Because this is only conservative *within Moderate*, the model separately runs all-Simple and all-Complex upper-bound stress tests so the consequence of missing complexity is visible.
- **Why one-trial-at-a-time complexity perturbation?** The global Simple/Moderate/Complex scenarios test the overall severity assumption, but they do not show whether uncertainty in a particular study changes the recommended order. The OAT perturbation changes one trial at a time while holding the cohort, capacities, deadlines, priority and all other complexity labels fixed. Rank correlation, Top-5 overlap, on-time-set changes and rank/start-date shifts therefore quantify recommendation robustness to the missing trial-level complexity field.
- **Why upper-bound work durations?** The dissertation baseline deliberately resolves each elicited range at its upper bound to provide a conservative deterministic point **within the assigned complexity tier**. Lower and midpoint resolutions are tested separately so conclusions are not based on that point choice alone.
- **Why two lexicographic steps?** Step 1 protects the service objective of maximising the number of trials completed on time. Step 2 can then improve lateness/priority performance only among schedules that preserve the Step-1 optimum; it cannot sacrifice an on-time study merely to improve the secondary score.
- **Why OAT sensitivity plus structural checks?** One-at-a-time changes make the effect of each assumption interpretable. Duration, handoff, CT-occupancy, common-weekday and internal-target checks address distinct modelling uncertainties rather than searching for a favourable configuration.
- **Why no artificial priority differentiation?** Where study-level R&I scores are not confirmed, all studies receive the same temporary score 30. A constant fallback creates no relative priority differences; it merely scales the Step-2 objective. When reconstructed scores are entered, the app records whether they are stakeholder-recall estimates or confirmed values and treats recall-based priority findings as exploratory.
- **Why weekend rollback?** A calendar deadline falling on Saturday/Sunday is converted to the preceding business day for the business-day solver, preventing a Monday completion from being incorrectly classified as on time against a weekend calendar due date.
    """
)

# -----------------------------------------------------------------------------
# 8. Limitations and reporting guardrails
# -----------------------------------------------------------------------------
st.header("8. Limitations and reporting guardrails")
st.markdown(
    f"""
- This is a **historically grounded controlled common-queue experiment**, not a historical replay and not a forecast of the literal queue that existed on 29 June 2026.
- The common-Day-0 transformation preserves **calendar-day slack**, not each trial's original weekday. The weekday diagnostic above should be used to quantify the resulting business-day artefact rather than assuming it is exactly zero.
- `Pharmacy notified` is used as the observed scheduling-availability boundary. If studies are often notified before prerequisite documents are available, an unmeasured **notification → genuinely actionable CT** gap may remain. Capacity-driven queue waiting after release should not be added as a fixed lag because the optimiser is intended to determine that waiting endogenously.
- The model uses deterministic work durations. **CT ranges are stakeholder-informed/confirmed in the current project record; Aseptic and ePMA ranges remain provisional** until directly confirmed. The upper-bound baseline is intentionally conservative, not an empirical estimate of mean duration.
- Historical per-trial complexity labels are not available reliably; trials therefore default to **Moderate** unless manually reviewed in the app. This is an explicit imputation, not observed data. The model separates **complexity-tier uncertainty** (global and one-trial perturbation tests) from **within-tier duration uncertainty** (lower / midpoint / upper point choice). Trial phase, when returned, is retained as a candidate explanatory variable rather than silently treated as observed complexity.
- Trial-level complexity perturbation can reveal sensitivity of the recommendation to this missing field, but Step-2 rank changes remain partly computational when the solver is only `FEASIBLE`. The app therefore uses a same-budget reference and reports solver status/gap rather than treating every rank difference as a pure causal complexity effect.
- Trial phase is **not** currently used as a deterministic proxy for complexity. If Phase 1/2/3 becomes available, its association with observed setup duration, specialist routing and stakeholder-assessed complexity should be tested before any phase-informed classification rule is adopted.
- **ePMA replaces Oncology as the scheduled specialist workstream.** Where no explicit e-prescription field exists, historical Oncology/iQemo evidence is only a transparent routing proxy. This can misclassify non-oncology ePMA work or oncology studies without an e-prescription requirement.
- Priority evidence is mixed. A score of **30 is a neutral implementation placeholder** where no study-level score is entered; stakeholder-recall scores are informative but not fully auditable contemporaneous measurements. If supplied scores cluster narrowly (e.g. 25–35), weak schedule differentiation is expected and should not be over-interpreted. Identical scores mean any weight differences are urgency-driven.
- Only **{included_n}/20** target studies are currently model-ready. Excluded studies are not imputed; the extraction table records why each is omitted. Results therefore describe the complete-case controlled cohort, not all 20 target trials.
- Capacity values are simplified **concurrent-slot assumptions**, not direct headcounts or guaranteed staff availability. Routine workload, leave, interruptions and changing daily staffing are not explicitly simulated.
- Business-day processing excludes weekends but does not explicitly model every NHS bank holiday, staff absence, rework cycle or sponsor-document interruption.
- The experiment is static: all selected studies are released together. It does not reproduce stochastic future arrivals or a rolling operational queue. Those would require a separate simulation/rolling-horizon evaluation.
- Route-level outcome differences are descriptive because subgroup sizes are small and routing is not random; they should not be interpreted causally.
- Report Step-1 `OPTIMAL` as a proven maximum only when the status is OPTIMAL. If Step 2 is `FEASIBLE`, report the incumbent objective, runtime and observed best-bound gap. **A gap near 5% is useful precision, but it is not proof of exact global optimality.**
    """
)

# -----------------------------------------------------------------------------
# 9. Dissertation analysis pack
# -----------------------------------------------------------------------------
st.header("9. Dissertation analysis pack")
st.write(
    "The ZIP is now generated **only when requested**. This avoids rebuilding many 400-dpi figures on every Streamlit rerun, "
    "which previously caused the Community Cloud process to exceed its RAM limit after a long robustness run."
)

def _make_dissertation_analysis_pack():
    pack = {
        "Table_20Trial_Inclusion_Audit.csv": audit_view.to_csv(index=False).encode("utf-8-sig"),
        "Table_Final20_Model_Input.csv": du.build_model_input_export(model_df).to_csv(index=False).encode("utf-8-sig"),
        "Table_Clock_Urgency_Audit.csv": ev.build_clock_urgency_audit(model_df).to_csv(index=False).encode("utf-8-sig"),
        "Table_Individual_Deadline_Feasibility.csv": intrinsic_df.to_csv(index=False).encode("utf-8-sig"),
        "Table_Resource_Workload.csv": workload_df.to_csv(index=False).encode("utf-8-sig"),
        "Table_Route_Composition.csv": route_df.to_csv(index=False).encode("utf-8-sig"),
        "Table_Weekday_Alignment_Diagnostic.csv": weekday_diag.to_csv(index=False).encode("utf-8-sig"),
        "Table_Assumption_Logic_Register.csv": baseline_assumptions_table.to_csv(index=False).encode("utf-8-sig"),
    }

    if hist_meta.get("available"):
        pack["Table_Broader_Historical_Stage2.csv"] = broad_hist_df.to_csv(index=False).encode("utf-8-sig")
        pack["Fig_Historical_Cohort_Context.png"] = _figure_png_close(
            _plot_historical_context(broad_hist_df, selected_hist_df)
        )
        pack["Fig_Historical_Stage2_Distribution.png"] = _figure_png_close(
            _plot_historical_stage2_distribution(broad_hist_df)
        )
        if hist_meta.get("n_site_confirmed_endpoint", 0):
            pack["Fig_Historical_Endpoint_Proxy_Check.png"] = _figure_png_close(
                _plot_historical_endpoint_proxy_check(broad_hist_df)
            )
        pack["Table_Broader_CTIMP_Stage2_Cohort.csv"] = broad_display.to_csv(index=False).encode("utf-8-sig")
        pack["Table_Final20_Resolved_Model_Source.csv"] = selected20_view.to_csv(index=False).encode("utf-8-sig")
        pack["Table_Final20_Uploaded_and_Annotated.csv"] = display20.to_csv(index=False).encode("utf-8-sig")

    if input_profile:
        pack["Table_PrePharmacy_Clock_Exposure.csv"] = descriptive_df[
            ["trial_id", "clock_start", "pharmacy_notified", "notification_minus_clock_days", "pre_ready_calendar_loss"]
        ].to_csv(index=False).encode("utf-8-sig")
        pack["Fig_PrePharmacy_Clock_Exposure.png"] = _figure_png_close(
            _plot_pre_ready_distribution(descriptive_df)
        )

    if "primary_result" in st.session_state:
        _r = st.session_state["primary_result"]
        _s1, _s2 = _r.get("step1_result"), _r.get("step2_result")
        if _s1 is not None:
            pack["Table_Step1_Schedule.csv"] = _s1.to_csv(index=False).encode("utf-8-sig")
        if _s2 is not None:
            pack["Table_Recommended_Schedule.csv"] = _s2.to_csv(index=False).encode("utf-8-sig")
            pack["Table_Step1_Step2_Comparison.csv"] = ev.build_step_comparison_table(
                _s1, _s2
            ).to_csv(index=False).encode("utf-8-sig")
            pack["Fig_Recommended_Schedule_Gantt.png"] = _figure_png_close(ev.plot_gantt(_s2))
            pack["Fig_Trial_Tardiness.png"] = _figure_png_close(ev.plot_tardiness(_s2))
            pack["Fig_Step1_Step2_Tardiness_Shifts.png"] = _figure_png_close(
                _plot_step_dumbbell(_s1, _s2)
            )
            pack["Fig_Slack_vs_Tardiness.png"] = _figure_png_close(
                _plot_slack_vs_tardiness(st.session_state["model_used"], _s2)
            )
            _prof_pack, _desc_pack, _intr_pack, _, _ = _analysis_profile(
                st.session_state["model_used"],
                handoff_bdays=handoff,
                cap_ct=cap_ct,
                cap_aseptic=cap_aseptic,
                cap_epma=cap_epma,
            )
            pack["Fig_Cohort_to_Achievable_Funnel.png"] = _figure_png_close(
                _plot_evidence_funnel(
                    len(base_df),
                    len(st.session_state["model_used"]),
                    int(_intr_pack["individually_on_time_feasible"].sum())
                    if len(_intr_pack)
                    else len(st.session_state["model_used"]),
                    int(_r.get("info", {}).get("objective_step1") or 0),
                )
            )

    if (
        "robustness_df" in st.session_state
        and st.session_state.get("robustness_signature") == signature
    ):
        pack["Table_Full_Robustness_Suite.csv"] = st.session_state[
            "robustness_df"
        ].to_csv(index=False).encode("utf-8-sig")

    if (
        "complexity_perturb_summary" in st.session_state
        and st.session_state.get("complexity_perturb_signature") == signature
    ):
        _cpx_sum = st.session_state["complexity_perturb_summary"]
        _cpx_good = _cpx_sum[_cpx_sum["Error"].astype(str).eq("")].copy()
        _cpx_ripple = st.session_state.get("complexity_perturb_ripple", pd.DataFrame())

        if len(_cpx_good):
            pack["Table_Trial_Level_Complexity_Perturbation.csv"] = _cpx_good.to_csv(
                index=False
            ).encode("utf-8-sig")
            _fig_cpx_own, _ = _plot_complexity_own_shift_heatmap(_cpx_good)
            pack["Fig_Complexity_Own_Rank_Shift_Heatmap.png"] = _figure_png_close(
                _fig_cpx_own
            )
            _fig_cpx_inf, _cpx_inf = _plot_complexity_influence(_cpx_good)
            pack["Fig_Complexity_Influence_by_Trial.png"] = _figure_png_close(
                _fig_cpx_inf
            )
            pack["Table_Complexity_Influence_by_Trial.csv"] = _cpx_inf.to_csv(
                index=False
            ).encode("utf-8-sig")

        if len(_cpx_ripple):
            pack["Table_Complexity_Recommendation_Ripple.csv"] = _cpx_ripple.to_csv(
                index=False
            ).encode("utf-8-sig")
            _fig_cpx_s, _ = _plot_complexity_ripple_heatmap(_cpx_ripple, "Simple")
            _fig_cpx_c, _ = _plot_complexity_ripple_heatmap(_cpx_ripple, "Complex")
            pack["Fig_Complexity_Simple_Ripple_Heatmap.png"] = _figure_png_close(
                _fig_cpx_s
            )
            pack["Fig_Complexity_Complex_Ripple_Heatmap.png"] = _figure_png_close(
                _fig_cpx_c
            )

    # Re-create figures here rather than holding UI Figure objects in memory.
    pack["Fig_CommonDay0_Slack_Profile.png"] = _figure_png_close(
        ev.plot_slack_profile(model_df)
    )
    if input_profile:
        pack["Fig_Pharmacy_Notification_vs_Clock.png"] = _figure_png_close(
            _plot_notification_delay(descriptive_df)
        )
        pack["Fig_Individual_Deadline_Feasibility.png"] = _figure_png_close(
            _plot_intrinsic_feasibility(intrinsic_df)
        )
        pack["Fig_Resource_Workload.png"] = _figure_png_close(_plot_workload(workload_df))
        pack["Fig_Route_Composition.png"] = _figure_png_close(_plot_route_mix(route_df))
    pack["Fig_Weekday_Alignment_Diagnostic.png"] = _figure_png_close(
        _plot_weekday_budget(weekday_diag)
    )

    zip_bytes = _build_analysis_zip(pack)
    pack.clear()
    gc.collect()
    return zip_bytes


if st.button(
    "Prepare dissertation analysis pack (.zip)",
    use_container_width=True,
    key="prepare_analysis_pack",
):
    with st.spinner("Building ZIP on demand and releasing figure memory as each image is written..."):
        try:
            st.session_state["analysis_pack_bytes"] = _make_dissertation_analysis_pack()
            st.session_state["analysis_pack_signature"] = signature
        except Exception as exc:
            st.session_state.pop("analysis_pack_bytes", None)
            st.session_state.pop("analysis_pack_signature", None)
            st.exception(exc)
        finally:
            gc.collect()

if (
    "analysis_pack_bytes" in st.session_state
    and st.session_state.get("analysis_pack_signature") == signature
):
    st.success("Analysis pack prepared. Download it below; you can clear it afterwards to release RAM.")
    st.download_button(
        "Download dissertation analysis pack (.zip)",
        st.session_state["analysis_pack_bytes"],
        "LTHTR_Dissertation_Analysis_Pack.zip",
        "application/zip",
        use_container_width=True,
        key="download_analysis_pack",
    )
    if st.button("Clear prepared ZIP from memory", use_container_width=True):
        st.session_state.pop("analysis_pack_bytes", None)
        st.session_state.pop("analysis_pack_signature", None)
        gc.collect()
        st.rerun()

st.caption(f"Build {BUILD} · data_utils {du.MODULE_VERSION} · solver {sv.MODULE_VERSION} · evaluation {ev.MODULE_VERSION}")
