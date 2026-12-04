
from __future__ import annotations

from datetime import datetime
import inspect

import pandas as pd

import nhs_core as core
from solver_dissertation import solve_schedule_dissertation

# [최적화 실행 설정]
# 기본 solver 제한시간은 60초이다.
# 이는 전체 앱 실행시간이 아니라 각 CP-SAT 최적화 단계에 적용되는 시간제한이다.
# solver_dissertation.py 자체의 기본값은 30초이지만,
# 이 파일에서 60초를 전달하므로 운영 앱에서는 60초가 적용될 수 있다.
#
# Search worker를 1개로 제한하는 이유는 실행 결과의 재현성을 높이기 위해서이다.
# 병렬 탐색보다 느릴 수 있지만 동일한 입력에서 결과가 달라지는 현상을 줄여준다.
# 단, 완벽하게 동일한 결과를 보장하는 것은 아니다.
DEFAULT_TIME_LIMIT_SECONDS = 60
REPRODUCIBLE_SEARCH_WORKERS = 1


# ============================================================
# 1. 실제 임상시험 데이터를 최적화 모델의 입력으로 변환
# ============================================================

# [핵심 함수]
# NHS 운영 데이터를 CP-SAT solver가 이해할 수 있는 형태로 변환한다.
# trial_table: 앱에서 관리하는 임상시험 데이터
# assumptions: capacity, processing duration, planning date 등의 설정값
#
# 원본 데이터 전체를 solver에 전달하는 것이 아니라,
# 스케줄링 가능한 시험만 선별하고 필요한 변수들을 생성한다.
def prepare_solver_input(trial_table, assumptions):
    """Build the solver input from the live, real-date operational view."""

    # nhs_core.py에서 임상시험별 운영 상태를 계산한다.
    # 각 시험의 진행 상태, 남은 업무량, 일정 준비 여부 등을 반영한다.
    operational = core.build_operational_view(trial_table, assumptions)

    if operational.empty:
        return pd.DataFrame(), operational

    # Defence in depth for the conservative CT rule. The tracker has a CT start
    # milestone but no dedicated CT-completion milestone, so elapsed time must
    # never be subtracted from CT workload. Every non-completed trial retains
    # the full selected CT duration used for planning.

    # [중요: CT 업무의 남은 작업기간 계산]
    # 기존 NHS tracker에는 CT 업무의 시작 시점은 있지만,
    # CT 업무만의 완료일을 명확하게 기록한 필드가 없다.
    #
    # 따라서 CT가 10일 전에 시작됐다고 해서
    # 30일짜리 CT 업무 중 10일이 완료됐다고 가정하지 않는다.
    #
    # 완료된 trial은 CT 잔여기간을 0으로 설정하고,
    # 완료되지 않은 trial은 설정된 CT 처리기간 전체를 유지한다.
    #
    # 이는 진행률을 과도하게 추정하지 않기 위한 보수적인 가정이다.
    completed_mask = operational.get(
        "effective_trial_status", pd.Series("", index=operational.index)
    ).astype(str).eq(core.STATUS_COMPLETED)

    full_ct = pd.to_numeric(
        operational.get("ct_duration_bdays", pd.Series(0, index=operational.index)),
        errors="coerce",
    ).fillna(0).clip(lower=0).round().astype(int)

    operational["ct_remaining_bdays"] = full_ct.where(~completed_mask, 0)

    # [CT 진행 상태 표시]
    # Pharmacy setup 시작일이 기록되어 있다면 시작된 작업으로 표시한다.
    # 단, CT 완료일을 알 수 없으므로 시작됐다는 사실만으로 완료 처리하지 않는다.
    setup_seen = pd.to_datetime(
        operational.get("observed_pharmacy_setup_start", operational.get("pharmacy_setup_start_date")),
        errors="coerce",
    ).notna()

    operational["ct_progress_status"] = "Not started"
    operational.loc[setup_seen & ~completed_mask, "ct_progress_status"] = "Started / completion not recorded"
    operational.loc[completed_mask, "ct_progress_status"] = "Completed"

    # [스케줄링 대상 선별]
    # model_ready=True인 trial만 최적화 대상에 포함한다.
    # 필수 날짜나 route 정보가 부족한 trial은 solver에 전달하지 않는다.
    # 그러나 원본 operational 데이터에서는 유지되므로 검토할 수 있다.
    ready = operational.loc[
        operational.get("model_ready", pd.Series(False, index=operational.index)).fillna(False).astype(bool)
    ].copy()

    if ready.empty:
        return pd.DataFrame(), operational

    # release_date: 해당 trial이 실제로 스케줄링 가능한 최초 날짜
    # due_date: 해당 trial의 목표 완료일
    # 두 날짜는 서로 다르며, Pharmacy에 늦게 통보되더라도
    # 원래 Stage 2 목표 기한이 자동으로 연장되지는 않는다.
    ready["release_date"] = pd.to_datetime(ready["operational_release_date"], errors="coerce")
    ready["due_date"] = pd.to_datetime(ready["due_date"], errors="coerce")

    # Optimise future planning demand at the planning date. Specialist completion
    # milestones remove completed branches completely. CT is conservative: because
    # there is no CT-completion milestone, a started but unfinished trial retains
    # the full selected CT planning allowance rather than subtracting elapsed time.

    # [완료된 전문 업무 제외]
    # Aseptic과 ePMA는 완료 milestone을 확인할 수 있으므로
    # 해당 업무가 완료됐으면 재스케줄링 대상에서 제외한다.
    #
    # needs_aseptic / needs_epma가 True가 되려면:
    # 1) 해당 업무가 필요한 trial이어야 하고,
    # 2) 남아 있는 작업기간이 0보다 커야 한다.
    #
    # 따라서 완료된 전문 업무를 다시 수행하도록 계획하지 않는다.
    ready["needs_aseptic"] = (
        ready["aseptic_required"].eq("Yes")
        & pd.to_numeric(ready.get("aseptic_remaining_bdays"), errors="coerce").fillna(0).gt(0)
    )

    ready["needs_epma"] = (
        ready["epma_required"].eq("Yes")
        & pd.to_numeric(ready.get("epma_remaining_bdays"), errors="coerce").fillna(0).gt(0)
    )

    # [Solver에 전달할 작업기간]
    # p_ct_total: CT의 남은 처리기간
    # p_aseptic: Aseptic의 남은 처리기간
    # p_epma: ePMA의 남은 처리기간
    #
    # 모두 working days 단위이며 calendar days가 아니다.
    ready["p_ct_total"] = pd.to_numeric(ready["ct_remaining_bdays"], errors="coerce").fillna(0)
    ready["p_aseptic"] = pd.to_numeric(ready["aseptic_remaining_bdays"], errors="coerce").fillna(0)
    ready["p_epma"] = pd.to_numeric(ready["epma_remaining_bdays"], errors="coerce").fillna(0)

    # Missing priorities use the positive-score cohort mean. If there are no
    # scores at all, all trials receive the same fallback weight, which is
    # mathematically equivalent to an equal-priority secondary objective.

    # [Priority 결측값 처리]
    # 우선순위가 없는 trial을 제거하면 실제 약제부 업무량이 과소평가될 수 있다.
    # 따라서 양수 priority가 존재하는 경우 그 평균을 결측값에 적용한다.
    #
    # 모든 trial에 priority 정보가 없다면
    # nhs_core.py에 정의된 DEFAULT_PRIORITY_FALLBACK을 사용한다.
    #
    # 모두 같은 가중치를 받으면 Step 2는 사실상
    # 전체 지연시간을 동일한 중요도로 최소화하는 방식이 된다.
    #
    # 논문에서 사용한 평균 32.5라는 값은 해당 평가 데이터에서 나온 값이며,
    # 이 코드에서는 현재 입력 데이터의 평균을 동적으로 계산한다.
    all_priority = pd.to_numeric(
        trial_table.get("priority_score", pd.Series(dtype=float)), errors="coerce"
    )
    observed = all_priority[all_priority > 0]
    priority_mean = float(observed.mean()) if len(observed) else float(core.DEFAULT_PRIORITY_FALLBACK)
    equal_priority_fallback = len(observed) == 0

    ready["priority_score"] = pd.to_numeric(ready["priority_score"], errors="coerce")
    ready["priority_is_mean_imputed"] = ready["priority_score"].isna() | (ready["priority_score"] <= 0)
    ready["priority_score"] = ready["priority_score"].where(ready["priority_score"] > 0, priority_mean)
    ready["priority_fallback_is_equal"] = equal_priority_fallback

    # [수동 우선순위와 진행 상태]
    # manual_rank는 직원이 직접 지정한 순서이며,
    # priority_score와 달리 solver에서 강제 선후관계로 작동할 수 있다.
    #
    # is_in_progress는 이미 진행 중인 trial인지 나타낸다.
    # 실제 처리 방식은 solver에 전달하는 설정에 따라 달라진다.
    ready["manual_rank"] = pd.to_numeric(ready.get("manual_rank"), errors="coerce")
    ready["is_in_progress"] = ready["effective_trial_status"].eq(core.STATUS_IN_PROGRESS)

    # [입력 데이터 검증]
    # release date, due date, CT duration이 올바른지 확인한다.
    # 유효하지 않은 값이 있으면 해당 trial ID를 포함한 오류를 발생시킨다.
    # 잘못된 날짜로 임의의 스케줄을 생성하는 것을 방지한다.
    bad_release = ready["release_date"].isna()
    bad_due = ready["due_date"].isna()
    bad_ct = ready["p_ct_total"].isna() | (ready["p_ct_total"] < 0)

    if bad_release.any():
        raise ValueError("Missing scheduling-ready date for: " + ", ".join(ready.loc[bad_release, "trial_id"].astype(str)))
    if bad_due.any():
        raise ValueError("Missing due date for: " + ", ".join(ready.loc[bad_due, "trial_id"].astype(str)))
    if bad_ct.any():
        raise ValueError("Invalid remaining CT duration for: " + ", ".join(ready.loc[bad_ct, "trial_id"].astype(str)))

    # CP-SAT는 작업기간을 정수형으로 사용하므로 반올림 후 int로 변환한다.
    # 해당 전문 업무가 필요하지 않다면 처리기간을 0으로 지정한다.
    for col in ["p_ct_total", "p_aseptic", "p_epma"]:
        ready[col] = ready[col].round().astype(int)
    ready.loc[~ready["needs_aseptic"], "p_aseptic"] = 0
    ready.loc[~ready["needs_epma"], "p_epma"] = 0

    # [Python solver와의 데이터 인터페이스]
    # 최적화 엔진에 필요한 컬럼만 선택한다.
    # 따라서 다른 대시보드에서도 동일한 입력 구조를 준비한다면
    # 기존 Python solver를 재사용할 수 있다.
    #
    # 단, 다른 플랫폼에서 사용하려면 Python 실행환경,
    # OR-Tools 설치 및 데이터 전달 방식 등을 별도로 구성해야 한다.
    solver_columns = [
        "trial_id", "release_date", "due_date", "priority_score",
        "priority_is_mean_imputed", "priority_fallback_is_equal", "needs_aseptic", "needs_epma",
        "p_ct_total", "p_aseptic", "p_epma", "manual_rank", "is_in_progress",
    ]

    return ready[solver_columns].copy().reset_index(drop=True), operational


# ============================================================
# 2. 실제 NHS 스케줄링 실행
# ============================================================

# [핵심 함수]
# 운영 데이터를 준비하고 solver_dissertation.py를 호출한 뒤,
# 결과를 실제 대시보드에서 사용할 수 있는 형태로 가공한다.
#
# 즉, nhs_solver.py는 실제 운영 앱과 수학적 최적화 엔진 사이의
# 연결 계층(adapter) 역할을 한다.
def solve_nhs_schedule(trial_table, assumptions, time_limit_seconds=None):

    # [Manual override 검증]
    # 사용자가 Prioritise 페이지를 거치지 않고 데이터를 불러온 경우에도
    # 수동 순위가 유효한지 검사한다.
    # 잘못된 우선순위 설정을 solver에 전달하는 것을 방지한다.
    # Validate imported/app-entered overrides even if the user has not visited
    # the Priorities page before generating the schedule.
    core.validate_manual_ranks(trial_table, assumptions)

    solver_df, operational = prepare_solver_input(trial_table, assumptions)

    if solver_df.empty:
        return {
            "schedule": pd.DataFrame(),
            "operational_view": operational,
            "summary": {"n_scheduled": 0, "n_on_time": 0, "n_late": 0, "average_margin_days": None},
            "technical_info": {"message": "No model-ready trials were available."},
        }

    planning_date = assumptions["planning_date"]

    # [Solver 제한시간 설정]
    # 사용자가 별도로 실행시간을 지정하지 않으면
    # assumptions에 저장된 설정을 사용한다.
    # 그 설정도 없다면 기본값 60초를 사용한다.
    if time_limit_seconds is None:
        time_limit_seconds = float(assumptions.get("solver_time_limit_seconds", DEFAULT_TIME_LIMIT_SECONDS))

    # [최적화 모델에 전달하는 설정값]
    # CT=3, Aseptic=2, ePMA=1은 기본 동시 처리능력이다.
    # 이는 실제 직원 수가 아니라 동시에 처리 가능한 trial 수를 의미한다.
    #
    # specialist_handoff_bdays=0:
    # CT 시작 이후 전문 업무 시작까지 강제 대기기간이 없다는 의미이다.
    #
    # target_days=55:
    # 공식 60일 Stage 2 목표보다 5일 빠른 내부 계획 목표이다.
    # 실제 due date를 어떻게 만드는지는 nhs_core.py에서 처리한다.
    #
    # horizon_bdays=250:
    # solver가 일정을 배정할 기본 시간 범위이며,
    # 필요하면 solver_dissertation.py가 자동으로 확장한다.
    #
    # random_seed=42:
    # 반복 실행의 재현성을 높이기 위한 고정 난수값이다.
    # 숫자 42 자체에 임상적 의미는 없다.
    #
    # enforce_in_progress_precedence=False:
    # 이미 진행 중인 trial을 새 trial보다 반드시 먼저 시작하도록 강제하지 않는다.
    # 기존 업무와 신규 업무를 함께 최적화한다.
    # 단, manual_rank가 있으면 별도 강제 순서가 적용될 수 있다.
    solver_kwargs = dict(
        waiting_df=solver_df,
        today=planning_date,
        specialist_handoff_bdays=int(assumptions.get("specialist_handoff_bdays", 0)),
        cap_ct=int(assumptions.get("cap_ct", 3)),
        cap_aseptic=int(assumptions.get("cap_aseptic", 2)),
        cap_epma=int(assumptions.get("cap_epma", 1)),
        horizon_bdays=int(assumptions.get("horizon_bdays", 250)),
        time_limit_s=float(time_limit_seconds),
        target_days=int(assumptions.get("target_days", 55)),
        ct_capacity_mode=str(assumptions.get("ct_capacity_mode", "continuous")),
        random_seed=42,
        num_search_workers=REPRODUCIBLE_SEARCH_WORKERS,
        diagnose_step1_ambiguity=False,
        capacity_exceptions=assumptions.get("capacity_exceptions", []),
        enforce_in_progress_precedence=False,
    )

    # Deployment-safe reproducible mode. The matching engine in this release
    # supports canonicalise_step2. If Streamlit is temporarily importing an
    # older/cached engine, do not crash: the operational run still uses a fixed
    # seed and one search worker. Canonicalisation switches on automatically as
    # soon as the matching engine is loaded.

    # [코드 버전 호환성]
    # inspect.signature()로 현재 불러온 solver 함수의 매개변수를 확인한다.
    # canonicalise_step2를 지원하는 버전이라면 해당 기능을 활성화한다.
    #
    # 이 기능은 Step 2 목적값이 같은 여러 일정 중에서
    # 가능한 한 일관된 결과를 선택하기 위한 추가 최적화이다.
    #
    # 오래된 solver 파일에는 이 매개변수가 없을 수도 있으므로
    # 지원 여부를 확인하여 버전 충돌을 줄인다.
    engine_params = inspect.signature(solve_schedule_dissertation).parameters
    canonicalisation_supported = "canonicalise_step2" in engine_params

    if canonicalisation_supported:
        solver_kwargs["canonicalise_step2"] = True

    # [최적화 엔진 실행]
    # 이 줄에서 실제 CP-SAT 최적화가 실행된다.
    # 위에서 구성한 입력 데이터와 설정값을 전달한다.
    #
    # Streamlit 자체가 최적화를 하는 것이 아니라,
    # 독립적인 Python 함수가 결과를 계산한다는 점이 중요하다.
    raw_result = solve_schedule_dissertation(**solver_kwargs)

    # [Step 2 결과 우선 사용]
    # 정상적으로 Step 2 결과가 있으면 해당 일정을 사용한다.
    # Step 2 결과가 없으면 Step 1 결과를 대신 사용한다.
    #
    # Step 1은 on-time trial 수 최대화,
    # Step 2는 그 수를 유지하면서 priority-weighted tardiness 최소화이다.
    #
    # 따라서 Step 1 결과만 사용했다면
    # 두 번째 목표까지 성공적으로 적용됐다고 말할 수 없다.
    schedule = raw_result.get("step2_result")
    if schedule is None:
        schedule = raw_result.get("step1_result")
    if schedule is None:
        raise RuntimeError("The scheduling engine could not generate a usable recommendation.")

    schedule = schedule.copy().reset_index(drop=True)

    # [결과에 추가할 운영 정보]
    # Solver가 반환한 것은 주로 계산된 일정이다.
    # 실제 대시보드에는 원본 trial의 상태, 날짜, complexity,
    # priority, milestone 등도 함께 표시해야 한다.
    #
    # 따라서 아래 필드들을 최적화 결과와 연결한다.
    # 이는 스케줄의 수학적 계산을 변경하지 않고
    # 결과의 해석과 운영상 추적 가능성을 높이기 위한 단계이다.
    metadata_cols = [
        "trial_id", "trial_status", "effective_trial_status", "hra_date", "site_date",
        "pharmacy_notified_date", "clock_start", "scheduling_ready_date", "operational_release_date",
        "pharmacy_setup_start_date", "aseptic_notify_date", "aseptic_bmr_authorised_date",
        "iqemo_setup_date", "iqemo_authorised_date", "greenlight_date",
        "observed_pharmacy_setup_start", "observed_aseptic_notify", "observed_aseptic_bmr_authorised",
        "observed_iqemo_setup", "observed_iqemo_authorised", "observed_greenlight",
        "aseptic_required", "epma_required", "prescribing_system", "ct_complexity", "epma_complexity",
        "ct_duration_bdays", "aseptic_duration_bdays", "epma_duration_bdays",
        "ct_remaining_bdays", "aseptic_remaining_bdays", "epma_remaining_bdays",
        "ct_progress_status", "aseptic_progress_status", "epma_progress_status",
        "queue_type", "scheduling_action", "trial_phase",
        "priority_source", "priority_is_mean_imputed", "manual_rank", "final_decision", "pharmacy_note",
        "overdue_days", "escalation_needed",
    ]

    metadata_cols = [c for c in metadata_cols if c in operational.columns]
    schedule = schedule.merge(operational[metadata_cols].copy(), on="trial_id", how="left", suffixes=("", "_meta"))

    # Prefer metadata copies when a field appears in both solver output and metadata.
    for col in ["manual_rank", "priority_is_mean_imputed"]:
        meta = f"{col}_meta"
        if meta in schedule.columns:
            schedule[col] = schedule[meta]
            schedule = schedule.drop(columns=[meta])

    # 날짜 관련 컬럼들을 pandas datetime 형식으로 통일한다.
    # 일정표, 날짜 비교 및 Gantt 차트 등에서 사용하기 위한 처리이다.
    for col in [
        "clock_start", "pharmacy_notified_date", "scheduling_ready_date", "operational_release_date",
        "pharmacy_setup_start_date", "aseptic_notify_date", "aseptic_bmr_authorised_date",
        "iqemo_setup_date", "iqemo_authorised_date", "greenlight_date",
        "observed_pharmacy_setup_start", "observed_aseptic_notify", "observed_aseptic_bmr_authorised",
        "observed_iqemo_setup", "observed_iqemo_authorised", "observed_greenlight",
        "CT_start_rec", "CT_end_rec", "CT_capacity_end_rec", "Aseptic_start_rec", "Aseptic_end_rec",
        "ePMA_start_rec", "ePMA_end_rec", "completion_rec", "due_date_rec",
    ]:
        if col in schedule.columns:
            schedule[col] = pd.to_datetime(schedule[col], errors="coerce")

    # Defensive display guard: a zero-duration branch occupies no workday and
    # must not be rendered as an end date earlier than its start date.

    # [0일 작업의 시각화 오류 방지]
    # 이미 완료된 업무나 필요하지 않은 업무는 남은 기간이 0일일 수 있다.
    # 이런 업무에 시작일과 종료일을 표시하면
    # 실제로 작업을 다시 해야 하는 것처럼 보일 수 있다.
    #
    # 따라서 기간이 0 이하이면 날짜를 NaT(날짜 없음)로 설정한다.
    # 이는 solver 결과 자체를 변경하는 것이 아니라 화면 표시를 위한 처리이다.
    zero_duration_specs = [
        ("ct_remaining_bdays", "CT_start_rec", "CT_end_rec"),
        ("aseptic_remaining_bdays", "Aseptic_start_rec", "Aseptic_end_rec"),
        ("epma_remaining_bdays", "ePMA_start_rec", "ePMA_end_rec"),
    ]

    for duration_col, start_col, end_col in zero_duration_specs:
        if duration_col in schedule.columns:
            zero = pd.to_numeric(schedule[duration_col], errors="coerce").fillna(0).le(0)
            if start_col in schedule.columns:
                schedule.loc[zero, start_col] = pd.NaT
            if end_col in schedule.columns:
                schedule.loc[zero, end_col] = pd.NaT

    # [기존 지연과 추가 지연의 구분]
    # inherited_overdue_days:
    # 계획 기준일 이전에 이미 발생한 지연 일수이다.
    #
    # additional_tardiness_after_snapshot:
    # 추천 스케줄의 전체 지연에서 기존 지연을 제외한 추가 지연이다.
    #
    # max(0, ...) 처리를 통해 추가 지연이 음수가 되지 않도록 한다.
    #
    # 이 구분은 기존에 늦어진 시험과
    # 새 스케줄로 인해 추가로 지연되는 부분을 구분하는 데 유용하다.
    schedule["margin_days"] = pd.to_numeric(schedule.get("margin_days"), errors="coerce")
    schedule["inherited_overdue_days"] = pd.to_numeric(schedule.get("overdue_days"), errors="coerce").fillna(0).astype(int)
    schedule["additional_tardiness_after_snapshot"] = (
        pd.to_numeric(schedule.get("tardiness_days_rec"), errors="coerce").fillna(0)
        - schedule["inherited_overdue_days"]
    ).clip(lower=0).astype(int)

    # [대시보드 상태 분류]
    # margin_days = 목표일까지 남은 여유 일수(달력일 기준).
    #
    # margin < 0: 목표 기한을 넘기므로 Predicted late
    # 0 <= margin <= 14: 목표 기한까지 14일 이하 남아 Attention
    # margin > 14: Within target
    #
    # 14일은 화면에서 주의가 필요한 trial을 강조하기 위한 기준이다.
    # CP-SAT의 수학적 제약조건이나 NHS 공식 목표가 아니다.
    #
    # 따라서 기술 담당자가 왜 14일인지 물으면
    # 운영상 주의 알림을 위한 설정값이라고 설명해야 한다.
    # 이 코드 자체에는 14일을 선정한 실증적 근거가 기록되어 있지 않다.
    def margin_status(value):
        if pd.isna(value):
            return "Unknown"
        value = int(value)
        if value < 0:
            return "Predicted late"
        if value <= 14:
            return "Attention"
        return "Within target"

    schedule["schedule_status"] = schedule["margin_days"].apply(margin_status)

    # Recommended order comes from the actual recalculated solver solution.

    # [최종 표시 순서]
    # 1. CT 시작일이 빠른 trial
    # 2. manual_rank가 앞선 trial
    # 3. priority_score가 높은 trial
    # 4. trial ID
    #
    # final_rank는 계산된 스케줄을 정렬한 화면상 순서이다.
    # 최적화 엔진의 목적함수를 다시 계산하는 것은 아니다.
    #
    # CT capacity가 1보다 크면 여러 trial이 같은 날 시작할 수 있다.
    # 따라서 final_rank가 1, 2, 3이라고 해서
    # 반드시 서로 다른 날짜에 순차적으로 작업한다는 뜻은 아니다.
    schedule = schedule.sort_values(
        ["CT_start_rec", "manual_rank", "priority_score", "trial_id"],
        ascending=[True, True, False, True],
        na_position="last",
    ).reset_index(drop=True)

    schedule["final_rank"] = range(1, len(schedule) + 1)

    # [결과 요약 KPI]
    # n_scheduled: 스케줄링된 trial 수
    # n_on_time: 목표일 이내 완료 예상 trial 수
    # n_late: 목표일 초과 예상 trial 수
    # on_time_pct: 기한 내 완료 예상 비율(%)
    # average_margin_days: 평균 목표일까지의 여유 일수
    #
    # 여기서 완료 예정일은 모델의 가정을 따른 계획상 결과이며,
    # 실제 NHS 운영에서 완료가 보장된다는 뜻이 아니다.
    n = len(schedule)
    n_on = int((schedule["margin_days"] >= 0).sum())
    n_late = int((schedule["margin_days"] < 0).sum())

    summary = {
        "n_scheduled": n,
        "n_on_time": n_on,
        "n_late": n_late,
        "on_time_pct": 100.0 * n_on / n if n else None,
        "average_margin_days": float(schedule["margin_days"].mean()) if n else None,
    }

    # [기술 검토용 정보]
    # 최적화 결과와 함께 solver 상태, 실행시간, optimality gap,
    # 실제 사용된 horizon, capacity exceptions 등을 저장한다.
    #
    # status_step1 / status_step2:
    # OPTIMAL이면 최적성이 증명된 것이고,
    # FEASIBLE이면 가능한 해를 찾았지만 최적성은 증명되지 않은 것이다.
    #
    # step2_gap_pct:
    # 현재 해와 solver가 계산한 최적성 한계 사이의 차이(%).
    #
    # calculated_at:
    # 현재 일정이 계산된 시각.
    #
    # 이 정보는 기술 담당자가 모델 결과의 신뢰성과
    # 계산 과정의 투명성을 검토할 때 유용하다.
    info = raw_result.get("info", {}) or {}

    technical = {
        "status_step1": info.get("status1"),
        "status_step2": info.get("status2"),
        "step1_on_time": info.get("u_star"),
        "step2_gap_pct": info.get("step2_optimality_gap_pct"),
        "runtime_step1_s": info.get("runtime_step1_s"),
        "runtime_step2_s": info.get("runtime_step2_s"),
        "horizon_used": info.get("horizon_used"),
        "horizon_was_extended": info.get("horizon_extended"),
        "capacity_exceptions": assumptions.get("capacity_exceptions", []),
        "existing_and_new_optimised_together": True,
        "reproducible_mode": True,
        "search_workers": REPRODUCIBLE_SEARCH_WORKERS,
        "random_seed": 42,
        "canonicalisation_supported_by_loaded_engine": bool(canonicalisation_supported),
        "canonicalisation_status": info.get("canonicalisation_status"),
        "canonicalisation_runtime_s": info.get("canonicalisation_runtime_s"),
        "calculated_at": datetime.now().isoformat(timespec="seconds"),
    }

    # [다른 대시보드와의 연동 가능성]
    # 결과를 네 부분으로 나누어 반환한다.
    #
    # schedule: 최적화로 계산한 권장 일정
    # operational_view: 원본 데이터에서 계산한 운영 상태
    # summary: 화면 KPI에 사용할 집계값
    # technical_info: solver 실행 및 검증 정보
    #
    # 모두 Python에서 사용할 수 있는 구조이므로,
    # 다른 대시보드 환경에서도 적절한 연동 계층을 구현하면
    # 이 결과를 활용할 수 있다.
    return {
        "schedule": schedule,
        "operational_view": operational,
        "summary": summary,
        "technical_info": technical,
    }
