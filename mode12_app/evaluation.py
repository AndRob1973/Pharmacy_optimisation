"""Evaluation tables and publication-quality figures for the final 20-trial model."""

from __future__ import annotations

import io
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

MODULE_VERSION = "2026-08-21-v16-final20"

# Colour-blind-friendly palette for exported dissertation figures.
PALETTE = {
    "CT": "#4C78A8",
    "Aseptic": "#F58518",
    "ePMA": "#54A24B",
    "OnTime": "#59A14F",
    "Late": "#E45756",
    "Due": "#222222",
    "Neutral": "#9D9D9D",
}


def _metrics(df: pd.DataFrame, external_weight_map=None) -> Dict[str, float]:
    if df is None or len(df) == 0:
        return {}
    n = len(df)
    on = int(df["on_time_rec"].astype(bool).sum())
    if external_weight_map is None:
        weights = df["priority_weight"].astype(float)
    else:
        weights = df["trial_id"].map(external_weight_map).astype(float)
    tard_b = df["tardiness_bdays_rec"].astype(float)
    tard_c = df["tardiness_days_rec"].astype(float)
    return {
        "Trials": n,
        "On-time trials": on,
        "On-time %": round(100.0 * on / n, 1),
        "Total tardiness (calendar days)": int(tard_c.sum()),
        "Total tardiness (business days)": int(tard_b.sum()),
        "Weighted tardiness (business-day basis)": round(float((weights * tard_b).sum()), 2),
        "Maximum tardiness (calendar days)": int(tard_c.max()),
    }


def build_solver_summary(result: dict) -> pd.DataFrame:
    info = result.get("info", {})
    step2 = result.get("step2_result")
    metrics = _metrics(step2) if step2 is not None else {}
    rows = [
        ("Step 1 solver status", info.get("status1")),
        ("Maximum on-time studies, u*", info.get("objective_step1")),
        ("Step 2 solver status", info.get("status2")),
        ("Step 2 weighted tardiness", round(info.get("objective_step2_unscaled", 0), 2) if info.get("objective_step2_unscaled") is not None else None),
        ("Step 2 best-bound gap (%)", round(info.get("step2_optimality_gap_pct"), 3) if info.get("step2_optimality_gap_pct") is not None else None),
        ("On-time rate (%)", metrics.get("On-time %")),
        ("Total calendar tardiness", metrics.get("Total tardiness (calendar days)")),
        ("Maximum calendar tardiness", metrics.get("Maximum tardiness (calendar days)")),
        ("Step 1 runtime (s)", round(info.get("runtime_step1_s", 0), 2) if info.get("runtime_step1_s") is not None else None),
        ("Step 2 runtime (s)", round(info.get("runtime_step2_s", 0), 2) if info.get("runtime_step2_s") is not None else None),
        ("Horizon used (business days)", info.get("horizon_used")),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Result"])


def build_step_comparison_table(step1_df: pd.DataFrame, step2_df: pd.DataFrame) -> pd.DataFrame:
    m1, m2 = _metrics(step1_df), _metrics(step2_df)
    keep = [
        "On-time trials", "On-time %", "Total tardiness (calendar days)",
        "Total tardiness (business days)", "Weighted tardiness (business-day basis)",
        "Maximum tardiness (calendar days)",
    ]
    return pd.DataFrame([{"Metric": k, "Step 1": m1.get(k), "Step 1 + Step 2": m2.get(k)} for k in keep])


def build_priority_effect_table(equal_df: pd.DataFrame, scored_df: pd.DataFrame) -> pd.DataFrame:
    actual_weight_map = scored_df.set_index("trial_id")["priority_weight"].to_dict()
    me = _metrics(equal_df, external_weight_map=actual_weight_map)
    ms = _metrics(scored_df, external_weight_map=actual_weight_map)
    keep = [
        "On-time trials", "On-time %", "Total tardiness (calendar days)",
        "Total tardiness (business days)", "Weighted tardiness (business-day basis)",
        "Maximum tardiness (calendar days)",
    ]
    return pd.DataFrame([
        {"Metric": k, "Equal organisational priority": me.get(k), "Supplied/default priorities": ms.get(k)}
        for k in keep
    ])


def build_clock_urgency_audit(df: pd.DataFrame, target_days=55) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        if not bool(r.get("model_ready", False)):
            continue
        slack = int(r["historical_slack_days_at_scheduling_ready_point"])
        urgency = max(0.0, (target_days - slack) / target_days)
        rows.append({
            "Trial": r["trial_id"],
            "Clock start": pd.Timestamp(r["clock_start"]).date(),
            "Pharmacy notified": pd.Timestamp(r["pharmacy_notified"]).date(),
            "Scheduling-ready": pd.Timestamp(r["scheduling_ready_date"]).date(),
            "Historical 55-day due": pd.Timestamp(r["historical_due_date"]).date(),
            "Slack at ready (calendar days)": slack,
            "Urgency u": round(urgency, 3),
            "Priority π": float(r["priority_score"]),
            "Weight ω=π(1+u)": round(float(r["priority_score"]) * (1.0 + urgency), 2),
        })
    return pd.DataFrame(rows).sort_values(["Slack at ready (calendar days)", "Trial"]).reset_index(drop=True)


def figure_to_png_bytes(fig, dpi=400) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return buf.getvalue()


def _finish_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.15, linewidth=0.7)


def plot_slack_profile(model_df: pd.DataFrame):
    d = model_df.loc[model_df["model_ready"]].copy()
    d = d.sort_values("historical_slack_days_at_scheduling_ready_point", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, max(5.0, 0.32 * len(d) + 1.8)))
    vals = d["historical_slack_days_at_scheduling_ready_point"].astype(float).to_numpy()
    y = np.arange(len(d))
    colors = [PALETTE["Late"] if v < 0 else PALETTE["CT"] for v in vals]
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.axvline(0, color=PALETTE["Due"], linewidth=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(d["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Calendar days remaining to 55-day model due date at Pharmacy scheduling-ready point")
    ax.set_title("Historical deadline position preserved in the common-Day-0 experiment", loc="left", fontweight="bold")
    ax.text(0, 1.01, "Negative values indicate a study was already beyond the internal 55-day due date when scheduling-ready.",
            transform=ax.transAxes, fontsize=8.5, va="bottom")
    _finish_axis(ax)
    fig.tight_layout()
    return fig


def plot_gantt(result_df: pd.DataFrame, title="Recommended Step-2 schedule"):
    d = result_df.sort_values(["CT_start_rec", "recommended_order"]).copy()
    fig, ax = plt.subplots(figsize=(11.2, max(6.0, 0.42 * len(d) + 2.0)))
    y_positions = np.arange(len(d))

    for y, (_, r) in zip(y_positions, d.iterrows()):
        ct_s, ct_e = pd.Timestamp(r["CT_start_rec"]), pd.Timestamp(r["CT_end_rec"])
        ax.barh(y, max(0.8, (ct_e - ct_s).days), left=mdates.date2num(ct_s), height=0.42,
                color=PALETTE["CT"], label="CT Pharmacy" if y == 0 else None)
        if pd.notna(r.get("Aseptic_start_rec")):
            s, e = pd.Timestamp(r["Aseptic_start_rec"]), pd.Timestamp(r["Aseptic_end_rec"])
            ax.barh(y, max(0.8, (e - s).days), left=mdates.date2num(s), height=0.26,
                    color=PALETTE["Aseptic"], label="Aseptic" if y == 0 else None)
        if pd.notna(r.get("ePMA_start_rec")):
            s, e = pd.Timestamp(r["ePMA_start_rec"]), pd.Timestamp(r["ePMA_end_rec"])
            ax.barh(y, max(0.8, (e - s).days), left=mdates.date2num(s), height=0.14,
                    color=PALETTE["ePMA"], label="ePMA / e-prescription" if y == 0 else None)
        due = pd.Timestamp(r["due_date_rec"])
        ax.plot([mdates.date2num(due), mdates.date2num(due)], [y - 0.30, y + 0.30],
                color=PALETTE["Due"], linewidth=1.3, linestyle="--",
                label="Model due date" if y == 0 else None)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(d["trial_id"].astype(str), fontsize=8)
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel("Common-Day-0 scenario date")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, frameon=False, fontsize=8.5)
    ax.grid(axis="x", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plot_tardiness(result_df: pd.DataFrame):
    d = result_df.copy().sort_values(["tardiness_days_rec", "priority_weight"], ascending=[True, False])
    fig, ax = plt.subplots(figsize=(9.2, max(5.0, 0.32 * len(d) + 1.8)))
    y = np.arange(len(d))
    vals = d["tardiness_days_rec"].astype(float).to_numpy()
    colors = [PALETTE["OnTime"] if v <= 0 else PALETTE["Late"] for v in vals]
    ax.barh(y, vals, color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(d["trial_id"].astype(str), fontsize=8)
    ax.set_xlabel("Calendar-day tardiness (0 = on time)")
    ax.set_title("Recommended schedule: trial-level tardiness", loc="left", fontweight="bold")
    _finish_axis(ax)
    fig.tight_layout()
    return fig


def plot_priority_urgency(model_df: pd.DataFrame):
    d = build_clock_urgency_audit(model_df)
    fig, ax = plt.subplots(figsize=(8.4, 5.3))
    if len(d):
        x = d["Slack at ready (calendar days)"].astype(float)
        y = d["Weight ω=π(1+u)"].astype(float)
        ax.scatter(x, y, s=48, alpha=0.85, color=PALETTE["CT"])
        for _, r in d.iterrows():
            ax.annotate(str(r["Trial"]), (r["Slack at ready (calendar days)"], r["Weight ω=π(1+u)"]),
                        xytext=(3, 3), textcoords="offset points", fontsize=6.5, alpha=0.85)
        ax.axvline(0, color=PALETTE["Due"], linewidth=1, linestyle="--")
    ax.set_xlabel("Historical slack at scheduling-ready (calendar days)")
    ax.set_ylabel("Step-2 weight ω")
    ax.set_title("Priority–urgency weighting in the controlled scenario", loc="left", fontweight="bold")
    ax.grid(alpha=0.15)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def capacity_sensitivity(solver_module, model_df, anchor, handoff, ct_values=(2,3,4,5,6), aseptic_values=(1,2), epma_values=(1,2),
                         time_limit_s=60, ct_capacity_mode="continuous") -> pd.DataFrame:
    rows = []
    for ct in ct_values:
        for asp in aseptic_values:
            for ep in epma_values:
                res = solver_module.solve_schedule_dissertation(
                    model_df, today=anchor, specialist_handoff_bdays=handoff,
                    cap_ct=ct, cap_aseptic=asp, cap_epma=ep,
                    time_limit_s=time_limit_s, ct_capacity_mode=ct_capacity_mode,
                    diagnose_step1_ambiguity=False,
                )
                s2 = res.get("step2_result")
                info = res.get("info", {})
                met = _metrics(s2) if s2 is not None else {}
                rows.append({
                    "CT capacity": ct, "Aseptic capacity": asp, "ePMA capacity": ep,
                    "On-time trials": met.get("On-time trials"), "On-time %": met.get("On-time %"),
                    "Weighted tardiness": met.get("Weighted tardiness (business-day basis)"),
                    "Step1 status": info.get("status1"), "Step2 status": info.get("status2"),
                    "Step2 gap %": info.get("step2_optimality_gap_pct"),
                })
    return pd.DataFrame(rows)


def plot_capacity_sensitivity(sens_df: pd.DataFrame):
    # For the main dissertation visual, hold specialist capacities at their baseline
    # where possible and show the CT-capacity response clearly rather than crowding.
    d = sens_df.copy()
    if len(d) == 0:
        return plt.figure(figsize=(7,4))
    baseline_asp = 2 if 2 in d["Aseptic capacity"].unique() else d["Aseptic capacity"].iloc[0]
    baseline_ep = 1 if 1 in d["ePMA capacity"].unique() else d["ePMA capacity"].iloc[0]
    d = d[(d["Aseptic capacity"] == baseline_asp) & (d["ePMA capacity"] == baseline_ep)].sort_values("CT capacity")
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(d["CT capacity"], d["On-time %"], marker="o", linewidth=2, color=PALETTE["CT"])
    for _, r in d.iterrows():
        if pd.notna(r["On-time %"]):
            ax.annotate(f"{r['On-time %']:.0f}%", (r["CT capacity"], r["On-time %"]), xytext=(0,7), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xlabel("CT concurrent-capacity assumption")
    ax.set_ylabel("On-time rate (%)")
    ax.set_title(f"Capacity sensitivity (Aseptic={baseline_asp}, ePMA={baseline_ep})", loc="left", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.15)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig
