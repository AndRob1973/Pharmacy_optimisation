"""Final data preparation for the dissertation 20-trial controlled scheduling evaluation.

Key methodological rules
------------------------
1. Formal clock start = max(HRA approval, Date Site Selected).
2. Historical model due = clock start + 55 calendar days.
3. Scheduling-ready date = max(clock start, Pharmacy notified).
   Pharmacy notification does NOT reset the formal clock.
4. Common-Day-0 experiment preserves each trial's calendar-day slack at the
   scheduling-ready point, while aligning all model releases to one Monday anchor.
5. Missing priority scores temporarily default to 30 and are explicitly labelled.
6. Historical Oncology/iQemo information is used only as a transparent proxy for
   e-prescription/ePMA routing when an explicit e-prescription field is unavailable.

This module intentionally refuses to invent missing HRA/site/notified dates or an
unknown Aseptic route. Such trials are flagged for correction before interpretation.
"""

from __future__ import annotations

import io
import os
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

MODULE_VERSION = "2026-08-21-v16-final20"
DEFAULT_ANCHOR = pd.Timestamp("2026-06-29")  # Monday
DEFAULT_PRIORITY = 30.0
TARGET_DAYS = 55

# Ranges carried forward from the current implementation. CT ranges were directly
# stakeholder-confirmed. Aseptic/ePMA ranges remain provisional until separately
# confirmed; the final UI labels them as such. The default point is the UPPER bound.
DURATION_RANGES = {
    "CT": {
        "Simple": (1, 5),
        "Moderate": (10, 15),
        "Complex": (20, 30),
    },
    "Aseptic": {
        "Simple": (4, 6),
        "Moderate": (8, 14),
        "Complex": (18, 28),
    },
    "ePMA": {
        "Simple": (4, 6),
        "Moderate": (7, 14),
        "Complex": (18, 28),
    },
}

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

TRACKER_CANDIDATES = {
    "trial_id": ["Project Short title", "Study", "Trial", "Trial ID"],
    "hra_approval": ["HRA Approval Date", "HRA approval"],
    "site_selected": ["Project site date site selected", "Site selected"],
    "pharmacy_notified": [
        "Pharmacy notified by RSG- start review",
        "Date pharmacy told to start",
        "Pharmacy notified",
    ],
    "aseptic_flag": ["Aseptic Trial", "Aseptic", "Aseptic (your tracker)"],
    "aseptic_notified": ["Pharmacy CT notify Aseptic Services"],
    "bmr_authorised": ["Date Aseptic BMR Authorised", "Aseptic BMR authorised"],
    "explicit_epma_flag": [
        "Electronic prescription needed",
        "E-prescription needed",
        "ePMA needed",
        "Electronic prescription",
    ],
    "prescribing_system": ["Prescribing system"],
    "legacy_oncology_flag": ["Oncology trial", "Oncology Trial"],
    "iqemo_setup": ["iQemo Template set up", "Iqemo Template set up"],
    "iqemo_authorised": ["iQemo template authorised", "Iqemo template authorised"],
    "pharmacy_greenlight": ["Pharmacy Greenlight Approval", "Pharmacy green light"],
}

COHORT_CANDIDATES = {
    "trial_id": ["Trial", "Study", "Project Short title"],
    "aseptic_flag": ["Aseptic (your tracker)", "Aseptic Trial", "Aseptic"],
    "hra_approval": ["HRA approval", "HRA Approval Date"],
    "site_selected": ["Site selected", "Project site date site selected"],
    "pharmacy_notified": ["Pharmacy notified", "Pharmacy notified by RSG- start review"],
    "pharmacy_greenlight": ["Pharmacy green light", "Pharmacy Greenlight Approval"],
    "pharmacy_setup_start": ["Pharmacy set-up start\n(great to have)", "Pharmacy set-up start"],
    "priority_score": ["Stage 2 priority score\n(estimates pre-filled)", "Stage 2 priority score", "Priority score"],
    "notes": ["Notes"],
    "explicit_epma_flag": ["Electronic prescription needed", "E-prescription needed", "ePMA needed"],
    "prescribing_system": ["Prescribing system"],
}


def _norm_header(x) -> str:
    return " ".join(str(x).replace("\n", " ").strip().lower().split())


def _norm_trial(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s


def _short_trial(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    # Retain the useful alias before long descriptive parenthetical text.
    s = re.sub(r"\s*\([^)]{25,}\)\s*$", "", s)
    return _norm_trial(s)


def resolve_columns(df: pd.DataFrame, candidates: Dict[str, list]) -> Dict[str, Optional[str]]:
    actual = {_norm_header(c): c for c in df.columns}
    out = {}
    for key, opts in candidates.items():
        out[key] = next((actual.get(_norm_header(o)) for o in opts if actual.get(_norm_header(o))), None)
    return out


def _parse_yn(value) -> Optional[bool]:
    if pd.isna(value) or value is None:
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    if s in {"y", "yes", "true", "1", "required", "needed"}:
        return True
    if s in {"n", "no", "false", "0", "none", "not required", "not needed"}:
        return False
    return None


def _parse_date(value):
    if pd.isna(value) or value is None or str(value).strip() == "":
        return pd.NaT
    return pd.to_datetime(value, errors="coerce", dayfirst=True)


def _rewind(file_obj):
    if hasattr(file_obj, "seek"):
        try:
            file_obj.seek(0)
        except Exception:
            pass


def load_tracker(file_obj, sheet_name="Report", header_row=5) -> pd.DataFrame:
    """Load the CTIMP tracker, accepting either a path or uploaded file object."""
    _rewind(file_obj)
    try:
        df = pd.read_excel(file_obj, sheet_name=sheet_name, header=0)
        resolved = resolve_columns(df, TRACKER_CANDIDATES)
        if resolved.get("trial_id"):
            return df
    except Exception:
        pass
    _rewind(file_obj)
    return pd.read_excel(file_obj, sheet_name=sheet_name, header=header_row)


def load_final20_workbook(file_obj) -> pd.DataFrame:
    """Load the 20-trial request sheet and return exactly the numbered cohort rows."""
    _rewind(file_obj)
    df = pd.read_excel(file_obj, sheet_name="Trial data request", header=8)
    if "#" not in df.columns:
        raise ValueError("Could not find the numbered 20-trial table in sheet 'Trial data request'.")
    nums = pd.to_numeric(df["#"], errors="coerce")
    df = df.loc[nums.notna()].copy()
    df["#"] = nums.loc[nums.notna()].astype(int)
    df = df.loc[df["#"].between(1, 20)].sort_values("#").reset_index(drop=True)
    if len(df) != 20:
        raise ValueError(f"Expected 20 numbered trials, found {len(df)}.")
    return df


def _best_tracker_match(tracker_df: pd.DataFrame, target_name: str, resolved: Dict[str, Optional[str]]):
    name_col = resolved.get("trial_id")
    if not name_col:
        return None
    tnorm = _norm_trial(target_name)
    tshort = _short_trial(target_name)
    names = tracker_df[name_col].astype(str)
    norms = names.map(_norm_trial)
    shorts = names.map(_short_trial)

    mask = norms.eq(tnorm) | shorts.eq(tnorm) | norms.eq(tshort) | shorts.eq(tshort)
    if not mask.any():
        # Conservative prefix fallback for aliases such as BNT327-03 plus description.
        mask = norms.map(lambda x: bool(x) and bool(tnorm) and (x.startswith(tnorm) or tnorm.startswith(x)))
    matches = tracker_df.loc[mask].copy()
    if matches.empty:
        return None

    def completeness(row):
        score = 0
        for key in ["hra_approval", "site_selected", "pharmacy_notified", "aseptic_flag", "pharmacy_greenlight"]:
            col = resolved.get(key)
            if col and pd.notna(row.get(col)) and str(row.get(col)).strip() != "":
                score += 1
        return score

    scores = matches.apply(completeness, axis=1)
    return matches.loc[scores.idxmax()]


def extract_priority_scores(file_obj) -> Dict[str, float]:
    """Extract final Stage-2 scores from Prioritisation Tool study tabs.

    The v1.6 workbook stores the study name beside 'Study name:' and the total score
    beside 'Score:' near row 68. Unknown/non-study sheets are ignored.
    """
    if file_obj is None:
        return {}
    _rewind(file_obj)
    xls = pd.ExcelFile(file_obj)
    excluded = {"stage 1 lookup", "stage 2 lookup", "instructions", "summary", "stage 1 and 2 template"}
    scores = {}
    for sheet in xls.sheet_names:
        if sheet.strip().lower() in excluded:
            continue
        try:
            raw = pd.read_excel(xls, sheet_name=sheet, header=None)
        except Exception:
            continue
        study_name = None
        total_score = None
        for r in range(len(raw)):
            for c in range(raw.shape[1]):
                val = raw.iat[r, c]
                sval = str(val).strip().lower() if pd.notna(val) else ""
                if sval == "study name:" and c + 1 < raw.shape[1]:
                    study_name = raw.iat[r, c + 1]
                if sval == "score:" and c + 1 < raw.shape[1]:
                    total_score = pd.to_numeric(raw.iat[r, c + 1], errors="coerce")
        if study_name is not None and pd.notna(total_score) and float(total_score) > 0:
            scores[_norm_trial(study_name)] = float(total_score)
    return scores


def _get(row, resolved, key):
    col = resolved.get(key)
    if col is None or row is None:
        return pd.NA
    return row.get(col, pd.NA)


def _priority_for_trial(master_row, cohort_resolved, priority_map, trial_name, default_priority):
    raw = _get(master_row, cohort_resolved, "priority_score")
    score = pd.to_numeric(raw, errors="coerce")
    notes = str(_get(master_row, cohort_resolved, "notes")) if cohort_resolved.get("notes") else ""
    if pd.notna(score) and float(score) > 0:
        source = "20-trial workbook"
        if "estimate" in notes.lower():
            source = "20-trial workbook: pre-filled stakeholder estimate"
        return float(score), source
    p = priority_map.get(_norm_trial(trial_name))
    if p is not None and p > 0:
        return float(p), "Prioritisation Tool"
    return float(default_priority), f"temporary default {default_priority:g}"


def _route_aseptic(master_row, tracker_row, cr, tr):
    # 1. Curated 20-trial workbook: explicit route
    explicit = _parse_yn(_get(master_row, cr, "aseptic_flag"))
    if explicit is not None:
        return explicit, "20-trial workbook explicit Aseptic flag"

    # 2. CTIMP tracker: explicit static route flag
    explicit = _parse_yn(_get(tracker_row, tr, "aseptic_flag"))
    if explicit is not None:
        return explicit, "CTIMP explicit Aseptic flag"

    # Do NOT infer from Aseptic notified / BMR authorised.
    return None, "unknown: Aseptic route requires confirmation"


def _route_epma(master_row, tracker_row, cr, tr):
    # 1. Explicit e-prescription requirement
    explicit = _parse_yn(_get(master_row, cr, "explicit_epma_flag"))
    if explicit is not None:
        return explicit, "20-trial workbook explicit e-prescription flag"

    # 2. Explicit prescribing system
    ps = _get(master_row, cr, "prescribing_system")
    if pd.notna(ps) and str(ps).strip():
        s = str(ps).strip().lower()
        return (s not in {"none", "n/a", "na", "routine"}), \
               "20-trial workbook prescribing system"

    # 3. Same explicit fields from CTIMP
    explicit = _parse_yn(_get(tracker_row, tr, "explicit_epma_flag"))
    if explicit is not None:
        return explicit, "CTIMP explicit e-prescription flag"

    ps = _get(tracker_row, tr, "prescribing_system")
    if pd.notna(ps) and str(ps).strip():
        s = str(ps).strip().lower()
        return (s not in {"none", "n/a", "na", "routine"}), \
               "CTIMP prescribing system"

    # 4. Legacy Oncology flag may remain as a TRANSPARENT PROXY
    # because it is a trial classification, not a later outcome milestone.
    legacy = _parse_yn(_get(tracker_row, tr, "legacy_oncology_flag"))
    if legacy is not None:
        return legacy, "legacy Oncology flag used as provisional ePMA proxy"

    # Do NOT use iQemo setup / iQemo authorised.
    return None, "unknown: ePMA route requires confirmation"


def duration_points_from_ranges(ranges=None, resolution="upper"):
    ranges = ranges or DURATION_RANGES
    if resolution not in {"upper", "midpoint", "lower"}:
        raise ValueError("resolution must be 'upper', 'midpoint' or 'lower'")
    out = {}
    for team, tiers in ranges.items():
        out[team] = {}
        for tier, (lo, hi) in tiers.items():
            if resolution == "upper":
                val = hi
            elif resolution == "lower":
                val = lo
            else:
                val = int(round((lo + hi) / 2))
            out[team][tier] = int(val)
    return out


def build_final20_controlled_cohort(
    tracker_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    priority_scores: Optional[Dict[str, float]] = None,
    scenario_anchor=DEFAULT_ANCHOR,
    target_days=TARGET_DAYS,
    default_priority=DEFAULT_PRIORITY,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construct the final 20-trial common-Day-0 input and an inclusion audit."""
    anchor = pd.Timestamp(scenario_anchor).normalize()
    tr = resolve_columns(tracker_df, TRACKER_CANDIDATES)
    cr = resolve_columns(cohort_df, COHORT_CANDIDATES)
    if cr.get("trial_id") is None:
        raise ValueError("20-trial workbook does not contain a recognisable Trial column.")
    priority_scores = priority_scores or {}

    rows, audit = [], []
    for _, master_row in cohort_df.iterrows():
        trial = str(master_row[cr["trial_id"]]).strip()
        tracker_row = _best_tracker_match(tracker_df, trial, tr)

        def source_value(key):
            master_val = _get(master_row, cr, key)
            if pd.notna(master_val) and str(master_val).strip() != "":
                return master_val, "20-trial workbook"
            tracker_val = _get(tracker_row, tr, key)
            if pd.notna(tracker_val) and str(tracker_val).strip() != "":
                return tracker_val, "CTIMP tracker"
            return pd.NA, "missing"

        hra_raw, hra_source = source_value("hra_approval")
        site_raw, site_source = source_value("site_selected")
        notified_raw, notif_source = source_value("pharmacy_notified")
        green_raw, green_source = source_value("pharmacy_greenlight")
        hra, site, notified, green = map(_parse_date, [hra_raw, site_raw, notified_raw, green_raw])

        needs_aseptic, aseptic_source = _route_aseptic(master_row, tracker_row, cr, tr)
        needs_epma, epma_source = _route_epma(master_row, tracker_row, cr, tr)
        priority_score, priority_source = _priority_for_trial(
            master_row, cr, priority_scores, trial, default_priority
        )

        missing = []
        if pd.isna(hra):
            missing.append("HRA approval")
        if pd.isna(site):
            missing.append("Site selected")
        if pd.isna(notified):
            missing.append("Pharmacy notified")
        if needs_aseptic is None:
            missing.append("Aseptic Y/N")
        if needs_epma is None:
            missing.append("ePMA Y/N")

        model_ready = not missing
        clock_start = max(hra, site) if pd.notna(hra) and pd.notna(site) else pd.NaT
        historical_due = clock_start + pd.Timedelta(days=int(target_days)) if pd.notna(clock_start) else pd.NaT
        scheduling_ready = max(clock_start, notified) if pd.notna(clock_start) and pd.notna(notified) else pd.NaT
        slack = int((historical_due - scheduling_ready).days) if pd.notna(historical_due) and pd.notna(scheduling_ready) else np.nan
        model_due = anchor + pd.Timedelta(days=int(slack)) if pd.notna(slack) else pd.NaT

        row = {
            "trial_id": trial,
            "tracker_trial_name": str(_get(tracker_row, tr, "trial_id")) if tracker_row is not None else None,
            "model_ready": bool(model_ready),
            "exclusion_reason": "; ".join(missing),
            "hra_date": hra,
            "site_date": site,
            "clock_start": clock_start,
            "pharmacy_notified": notified,
            "pharmacy_greenlight": green,
            "historical_due_date": historical_due,
            "scheduling_ready_date": scheduling_ready,
            "historical_slack_days_at_scheduling_ready_point": slack,
            "release_date": anchor if model_ready else pd.NaT,
            "model_due_date": model_due,
            "scenario_anchor": anchor,
            "needs_aseptic": needs_aseptic,
            "needs_epma": needs_epma,
            "aseptic_route_source": aseptic_source,
            "epma_route_source": epma_source,
            "priority_score": float(priority_score),
            "priority_score_source": priority_source,
            "hra_source": hra_source,
            "site_source": site_source,
            "notified_source": notif_source,
            "greenlight_source": green_source,
            "CT_complexity": "Moderate",
            "Aseptic_complexity": "Moderate" if needs_aseptic is True else ("N/A" if needs_aseptic is False else "Unknown"),
            "ePMA_complexity": (
                "Moderate" if needs_epma is True
                else "N/A" if needs_epma is False
                else "Unknown"
            ),
        }

        row["route"] = (
            "CT"
            + (
                "+ASP"
                if needs_aseptic is True
                else "+ASP?"
                if needs_aseptic is None
                else ""
            )
            + (
                "+ePMA"
                if needs_epma is True
                else "+ePMA?"
                if needs_epma is None
                else ""
            )
        )
        rows.append(row)
        audit.append({
            "trial_id": trial,
            "status": "Included" if model_ready else "Needs correction before solve",
            "missing_required_input": "; ".join(missing),
            "matched_tracker_row": row["tracker_trial_name"],
            "Aseptic route source": aseptic_source,
            "ePMA route source": epma_source,
            "priority source": priority_source,
        })

    return pd.DataFrame(rows), pd.DataFrame(audit)


def apply_manual_edits_and_durations(
    base_df: pd.DataFrame,
    edited_df: pd.DataFrame,
    duration_ranges=None,
    duration_resolution="upper",
) -> pd.DataFrame:
    """Apply user-reviewed routing/priority/complexity edits and resolve work durations."""
    base = base_df.copy().reset_index(drop=True)
    edit = edited_df.copy().reset_index(drop=True)
    if len(base) != len(edit):
        raise ValueError("Edited table does not match the 20-trial cohort length.")

    # Route columns are strings in the editor to preserve Unknown as a third state.
    def route_bool(v):
        s = str(v).strip().upper()
        if s == "Y":
            return True
        if s == "N":
            return False
        return None

    if "Aseptic route" in edit.columns:
        base["needs_aseptic"] = edit["Aseptic route"].map(route_bool)
    if "ePMA route" in edit.columns:
        base["needs_epma"] = edit["ePMA route"].map(route_bool)
    for col in ["priority_score", "CT_complexity", "Aseptic_complexity", "ePMA_complexity"]:
        if col in edit.columns:
            base[col] = edit[col].values

    # If a route is switched on in the review table, give it a neutral Moderate
    # complexity unless the user has already selected a valid tier. If switched off,
    # keep the specialist complexity visibly N/A.
    valid_tiers = {"Simple", "Moderate", "Complex"}
    for idx in base.index:
        if base.at[idx, "needs_aseptic"] is True and str(base.at[idx, "Aseptic_complexity"]) not in valid_tiers:
            base.at[idx, "Aseptic_complexity"] = "Moderate"
        if base.at[idx, "needs_aseptic"] is False:
            base.at[idx, "Aseptic_complexity"] = "N/A"
        if base.at[idx, "needs_epma"] is True and str(base.at[idx, "ePMA_complexity"]) not in valid_tiers:
            base.at[idx, "ePMA_complexity"] = "Moderate"
        if base.at[idx, "needs_epma"] is False:
            base.at[idx, "ePMA_complexity"] = "N/A"

    base["route"] = [
        "CT" + ("+ASP" if a is True else ("+ASP?" if a is None else "")) + ("+ePMA" if e is True else ("+ePMA?" if e is None else ""))
        for a, e in zip(base["needs_aseptic"], base["needs_epma"])
    ]

    # Recompute model-readiness after route edits. This allows an explicitly reviewed
    # SARD-ILD Aseptic route, for example, to become usable without editing code, while
    # still refusing to fabricate missing historical dates such as BALLOON Site Selected.
    base["priority_score"] = pd.to_numeric(base["priority_score"], errors="coerce")
    recomputed_ready = []
    recomputed_reason = []
    for _, r in base.iterrows():
        missing = []
        if pd.isna(r.get("hra_date")):
            missing.append("HRA approval")
        if pd.isna(r.get("site_date")):
            missing.append("Site selected")
        if pd.isna(r.get("pharmacy_notified")):
            missing.append("Pharmacy notified")
        if r.get("needs_aseptic") is None or pd.isna(r.get("needs_aseptic")):
            missing.append("Aseptic Y/N")
        if r.get("needs_epma") is None or pd.isna(r.get("needs_epma")):
            missing.append("ePMA Y/N")
        if pd.isna(r.get("priority_score")) or float(r.get("priority_score")) <= 0:
            missing.append("positive priority score")
        recomputed_ready.append(not missing)
        recomputed_reason.append("; ".join(missing))
    base["model_ready"] = recomputed_ready
    base["exclusion_reason"] = recomputed_reason

    points = duration_points_from_ranges(duration_ranges or DURATION_RANGES, duration_resolution)
    for team_col in ["CT_complexity", "Aseptic_complexity", "ePMA_complexity"]:
        base[team_col] = base[team_col].astype(str)

    def duration(row, team, complexity_col, needed=True):
        if not needed:
            return 0
        tier = str(row[complexity_col])
        if tier not in points[team]:
            raise ValueError(f"{row['trial_id']}: invalid {team} complexity '{tier}'.")
        return int(points[team][tier])

    base["p_ct_total"] = [duration(r, "CT", "CT_complexity", True) for _, r in base.iterrows()]
    base["p_aseptic"] = [
        duration(r, "Aseptic", "Aseptic_complexity", bool(r["needs_aseptic"])) if r["needs_aseptic"] is not None else 0
        for _, r in base.iterrows()
    ]
    base["p_epma"] = [
        duration(r, "ePMA", "ePMA_complexity", bool(r["needs_epma"])) if r["needs_epma"] is not None else 0
        for _, r in base.iterrows()
    ]
    base["duration_resolution"] = duration_resolution
    return base


def build_editor_table(base_df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "trial_id": base_df["trial_id"],
        "Aseptic route": base_df["needs_aseptic"].map({True: "Y", False: "N"}).fillna("Unknown"),
        "ePMA route": base_df["needs_epma"].map({True: "Y", False: "N"}).fillna("Unknown"),
        "priority_score": base_df["priority_score"],
        "CT_complexity": base_df["CT_complexity"],
        "Aseptic_complexity": base_df["Aseptic_complexity"],
        "ePMA_complexity": base_df["ePMA_complexity"],
    })
    return out


def validate_controlled_alignment(df: pd.DataFrame, anchor=DEFAULT_ANCHOR, target_days=TARGET_DAYS) -> pd.DataFrame:
    anchor = pd.Timestamp(anchor).normalize()
    rows = []
    for _, r in df.iterrows():
        hra = pd.Timestamp(r["hra_date"]) if pd.notna(r["hra_date"]) else pd.NaT
        site = pd.Timestamp(r["site_date"]) if pd.notna(r["site_date"]) else pd.NaT
        clock = pd.Timestamp(r["clock_start"]) if pd.notna(r["clock_start"]) else pd.NaT
        notified = pd.Timestamp(r["pharmacy_notified"]) if pd.notna(r["pharmacy_notified"]) else pd.NaT
        ready = pd.Timestamp(r["scheduling_ready_date"]) if pd.notna(r["scheduling_ready_date"]) else pd.NaT
        due = pd.Timestamp(r["historical_due_date"]) if pd.notna(r["historical_due_date"]) else pd.NaT
        model_due = pd.Timestamp(r["model_due_date"]) if pd.notna(r["model_due_date"]) else pd.NaT
        expected_clock = max(hra, site) if pd.notna(hra) and pd.notna(site) else pd.NaT
        expected_ready = max(expected_clock, notified) if pd.notna(expected_clock) and pd.notna(notified) else pd.NaT
        historical_slack = (due - ready).days if pd.notna(due) and pd.notna(ready) else np.nan
        scenario_slack = (model_due - anchor).days if pd.notna(model_due) else np.nan
        rows.append({
            "trial_id": r["trial_id"],
            "model_ready": bool(r.get("model_ready", False)),
            "clock=max(HRA,Site)?": bool(pd.notna(clock) and clock == expected_clock),
            "due-clock days": int((due - clock).days) if pd.notna(due) and pd.notna(clock) else np.nan,
            "ready=max(clock,notified)?": bool(pd.notna(ready) and ready == expected_ready),
            "historical slack (calendar days)": historical_slack,
            "scenario slack (calendar days)": scenario_slack,
            "translation_preserves_slack?": bool(pd.notna(historical_slack) and historical_slack == scenario_slack),
            "common release is anchor?": bool(pd.notna(r.get("release_date")) and pd.Timestamp(r["release_date"]) == anchor),
        })
    return pd.DataFrame(rows)


def build_model_input_export(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "trial_id", "route", "hra_date", "site_date", "clock_start", "pharmacy_notified",
        "scheduling_ready_date", "historical_due_date", "historical_slack_days_at_scheduling_ready_point",
        "release_date", "model_due_date", "priority_score", "priority_score_source",
        "CT_complexity", "p_ct_total", "Aseptic_complexity", "p_aseptic",
        "ePMA_complexity", "p_epma", "aseptic_route_source", "epma_route_source",
        "model_ready", "exclusion_reason",
    ]
    return df[[c for c in cols if c in df.columns]].copy()
