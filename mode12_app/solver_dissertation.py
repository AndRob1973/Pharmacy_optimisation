
"""CP-SAT scheduling engine used by the Pharmacy planning dashboard.

Workstreams: CT Pharmacy, Aseptic Services and electronic prescribing/ePMA.
The two-stage lexicographic objective is retained from the dissertation model,
while operational options such as manual precedence and temporary capacity
reductions are applied without assuming a fixed portfolio size or workbook layout.
"""

import time
from datetime import date

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

# [버전 표시] 코드 버전을 식별하는 문자열이다. 날짜/버전 번호는 실행 시간이나
# 최적화 파라미터가 아니며, 분석에 사용한 코드 버전을 추적하기 위한 메타데이터이다.
MODULE_VERSION = "2026-08-27-v22-reproducible-operational-canonicalisation"


# [시간축] solver는 날짜 대신 '기준일부터 몇 번째 근무일인가'를 정수로 사용한다.
# np.busday_count는 기본적으로 월~금만 세며 영국 공휴일은 자동 반영하지 않는다.
def date_to_bday_index(base_date, target_date):
    """Convert an activity start date to a business-day start index."""
    base = np.datetime64(base_date, "D")
    target = np.datetime64(target_date, "D")
    return int(np.busday_count(base, target))


# [기한 해석 - 중요] 목표일 자체는 달력 날짜지만, 작업은 근무일 슬롯에 배정된다.
# 목표일이 토/일이면 직전 금요일까지 완료해야 on-time으로 판정한다.
# +1은 종료 경계를 제외하는 [start, end) 표현에서 '해당 마지막 근무일 완료'를 허용하기 위함이다.
# 예: 월요일 시작 5근무일 작업의 종료 경계=5, 금요일 기한도 경계=5.
def calendar_due_to_latest_bday_index(base_date, due_date):
    """Return the inclusive end boundary of the latest on-time business day.

    Processing intervals use the half-open convention [start, end). Therefore a
    five-working-day task starting on Monday occupies business-day slots 0 to 4
    and has end boundary 5. A Friday due date must consequently map to boundary 5
    for that task to be classified as on time. Weekend due dates are rolled back
    to the preceding business day before the boundary is calculated.
    """
    base = np.datetime64(base_date, "D")
    due = np.datetime64(due_date, "D")
    latest_workday = np.busday_offset(due, 0, roll="backward")
    return int(np.busday_count(base, latest_workday)) + 1


def bday_index_to_date(base_date, n):
    """Convert a business-day start index to its calendar workday."""
    base = np.datetime64(base_date, "D")
    result = np.busday_offset(base, int(n), roll="forward")
    return pd.Timestamp(result).date()


# [종료일 표시] solver 종료 인덱스는 실제 마지막 작업일 '다음 경계'이다.
# 그래서 날짜로 표시할 때 n-1을 사용한다. 이는 작업기간을 하루 줄이는 것이 아니다.
def bday_end_index_to_date(base_date, n):
    """Convert a business-day end boundary to the final occupied workday."""
    base = np.datetime64(base_date, "D")
    result = np.busday_offset(base, int(n) - 1, roll="forward")
    return pd.Timestamp(result).date()


# [하위 호환] 현재 Step 2 가중치에 긴급도 점수는 곱하지 않는다.
# 기본 target_days=55는 논문의 '60일 공식 목표 대비 내부 5일 여유'를 뜻한다.
# 이 함수는 이전 코드와의 호환성을 위해 남아 있다.
def urgency_score(days_remaining_calendar, target_days=55):
    """Retained for backwards compatibility; urgency is represented by due dates."""
    return max(0.0, (target_days - days_remaining_calendar) / target_days)


# [우선순위의 정확한 의미] Step 2의 지연 패널티 가중치는 조직 priority_score 그 자체다.
# days_remaining_calendar와 target_days 인수가 있어도 여기서는 사용하지 않는다.
# 마감 임박도가 가중치에 다시 곱해지는 구조가 아니므로 기술 Q&A에서 혼동하지 말 것.
def build_priority_weight(priority_score, days_remaining_calendar=None, target_days=55):
    """Final Step-2 weight: organisational priority only; no urgency multiplier."""
    return float(priority_score)


# [출력 변환] CP-SAT가 계산한 정수 근무일 인덱스를 실제 날짜로 되돌리고,
# 화면/엑셀에서 사용할 결과 DataFrame을 만든다. 이 함수는 최적화를 수행하지 않는다.
def _extract_schedule(
    solver,
    today,
    ids,
    ct_s,
    ct_own_e,
    ct_capacity_e,
    a_s,
    a_e,
    e_s,
    e_e,
    completion,
    due_dates_calendar,
    on_time,
    tardiness,
    needs_aseptic,
    needs_epma,
    priority_score,
    priority_weight,
):
    def to_start_date(v):
        return bday_index_to_date(today, solver.Value(v))

    def to_end_date(v):
        return bday_end_index_to_date(today, solver.Value(v))

        # [0일짜리 작업 방어] 종료와 시작이 같거나 구간이 없으면 표시 날짜를 None으로 둔다.
        # 종료 경계에서 1근무일을 빼는 변환 때문에 '종료일이 시작일보다 빠른' 오류를 막는다.
    def interval_dates(start_var, end_var):
        """Return visible dates for a positive-duration interval only.

        CP-SAT represents activities as half-open intervals [start, end).  A
        zero-duration interval therefore has end == start and occupies no date.
        Returning a display end date via `end - 1 business day` in that case
        would incorrectly make the end appear BEFORE the start.
        """
        if start_var is None or end_var is None:
            return None, None
        s_idx = int(solver.Value(start_var))
        e_idx = int(solver.Value(end_var))
        if e_idx <= s_idx:
            return None, None
        return (
            bday_index_to_date(today, s_idx),
            bday_end_index_to_date(today, e_idx),
        )

    ct_pairs = [interval_dates(sv, ev) for sv, ev in zip(ct_s, ct_own_e)]
    aseptic_pairs = [interval_dates(sv, ev) for sv, ev in zip(a_s, a_e)]
    epma_pairs = [interval_dates(sv, ev) for sv, ev in zip(e_s, e_e)]

    completion_dates = [to_end_date(v) for v in completion]
    rows = {
        "trial_id": ids,
        "needs_aseptic": needs_aseptic,
        "needs_epma": needs_epma,
        "priority_score": priority_score,
        "priority_weight": priority_weight,
        "CT_start_rec": [x[0] for x in ct_pairs],
        "CT_end_rec": [x[1] for x in ct_pairs],
        "CT_capacity_end_rec": [to_end_date(v) for v in ct_capacity_e],
        "Aseptic_start_rec": [x[0] for x in aseptic_pairs],
        "Aseptic_end_rec": [x[1] for x in aseptic_pairs],
        "ePMA_start_rec": [x[0] for x in epma_pairs],
        "ePMA_end_rec": [x[1] for x in epma_pairs],
        "completion_rec": completion_dates,
        "due_date_rec": due_dates_calendar,
        "on_time_rec": [bool(solver.Value(v)) for v in on_time],
                # [지연 단위 구분] tardiness_bdays_rec는 solver가 사용하는 근무일 지연량이다.
                # tardiness_days_rec와 margin_days는 출력용 달력일 기준 수치다.
                # 달력일 결과와 근무일 목적함수 값을 섞어서 성과를 설명하지 말 것.
        "tardiness_bdays_rec": [int(solver.Value(v)) for v in tardiness],
        "tardiness_days_rec": [max(0, (c - d).days) for c, d in zip(completion_dates, due_dates_calendar)],
        "margin_days": [(d - c).days for c, d in zip(completion_dates, due_dates_calendar)],
    }
    out = pd.DataFrame(rows)
        # [화면상 추천 순서] CT 시작일 오름차순 → 가중치 내림차순 → ID 오름차순.
        # recommended_order는 이 정렬 결과의 1부터 시작하는 행 번호이지,
        # '한 번에 시험 하나만 처리'하도록 만드는 제약조건은 아니다.
    out = out.sort_values(
        ["CT_start_rec", "priority_weight", "trial_id"],
        ascending=[True, False, True],
    ).reset_index(drop=True)
    out.insert(0, "recommended_order", range(1, len(out) + 1))
    return out




# [Warm start] Step 1에서 찾은 스케줄의 변수 값을 Step 2에 힌트로 전달한다.
# 가능한 해나 최적화 목표를 바꾸는 제약조건이 아니라 탐색을 돕는 초기 제안이다.
def _add_solution_hint(model, solver, variables):
    """Seed a later solve with a complete incumbent from an earlier solve.

    Hints do not change the feasible region or objective; they only help CP-SAT
    reach a strong incumbent sooner. Duplicate variable references are ignored.
    """
    seen = set()
    for v in variables:
        if v is None:
            continue
        idx = v.Index()
        if idx in seen:
            continue
        seen.add(idx)
        model.AddHint(v, solver.Value(v))


# [솔버 설정] 제한시간(초), 병렬 작업자 수, 난수 시드를 지정한다.
# seed가 같아도 병렬 탐색/시간제한에 따라 매번 동일한 결과가 보장되지는 않는다.
# presolve·symmetry·linearization 설정은 해 탐색/증명에 영향을 주지만 모형 목적은 바꾸지 않는다.
def _configure_solver(solver, time_limit_s, num_search_workers, random_seed):
    """Common CP-SAT settings used for dissertation proof runs."""
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_search_workers)
    solver.parameters.random_seed = int(random_seed)
    # These settings preserve the mathematical model while strengthening proof search.
    solver.parameters.cp_model_presolve = True
    solver.parameters.symmetry_level = 2
    solver.parameters.linearization_level = 2

# [핵심 함수] 시험별 입력, 제약조건, 2단계 CP-SAT 최적화를 통합 실행한다.
# Visual Studio Code는 '코드를 작성/실행하는 편집기'이지 별도의 최적화 엔진이 아니다.
# 이 함수는 Python과 OR-Tools가 설치된 환경에서 다른 프런트엔드에서도 호출할 수 있으나,
# 실제 통합에는 입력 스키마/의존성/실행 환경 확인이 필요하다.
def solve_schedule_dissertation(
    waiting_df,
    today,
        # [기본 가정] 0근무일은 CT 시작 후 Aseptic/ePMA 시작까지 강제 대기기간이 없다는 뜻.
        # 'CT 작업 완료 후'를 뜻하지 않는다. 논문은 5일·10일 지연 민감도도 시험했다.
    specialist_handoff_bdays=0,
        # [기본 capacity] CT=3, Aseptic=2, ePMA=1은 동시 처리 가능한 작업 수이다.
        # 직원 실제 인원 수가 아니며, stakeholder-informed 유효 병행 처리능력 가정이다.
    cap_ct=3,
    cap_aseptic=2,
    cap_epma=1,
        # [탐색 범위] 초기 horizon=250근무일, 여유 버퍼=30근무일.
        # 이는 의사결정 목표인 55일과 다르며, feasible 스케줄을 표현할 시간축의 길이다.
        # 아래 코드에서 시험 수와 결근 예외를 고려해 부족하면 horizon을 자동 확장한다.
    horizon_bdays=250,
    horizon_buffer_bdays=30,
        # [실행시간/목표] solver 단계별 기본 제한시간=30초, 내부 deadline=55달력일.
        # random_seed=42는 반복실험 관리용 임의의 고정 시드로 임상적 의미가 없다.
        # num_search_workers=8은 병렬 탐색 작업자 수로, CPU/환경과 재현성에 영향을 줄 수 있다.
        # 이 값들은 함수의 기본값이며, 다른 호출자가 인자를 전달하면 바뀔 수 있다.
    time_limit_s=30,
    target_days=55,
        # [CT 자원 점유] continuous는 CT 시작~모든 필수 pharmacy 작업 완료까지
        # CT capacity 슬롯 하나를 잡아두는 보수적 기본 가정이다.
        # ct_own_duration_only는 CT 자체 처리시간 동안만 슬롯을 점유하는 비교 설정이다.
    ct_capacity_mode="continuous",
    random_seed=42,
    num_search_workers=8,
    diagnose_step1_ambiguity=False,
    capacity_exceptions=None,
        # [운영 옵션] 기존 진행 중 시험을 아직 시작하지 않은 시험보다 앞세울지 제어한다.
        # 이 함수의 기본값은 True지만 NHS 앱 호출 측에서 False로 지정할 수 있다.
        # manual_rank는 별도로 강제되는 순서 제약이며, 자동 추천 가중치와 다르다.
    enforce_in_progress_precedence=True,
    canonicalise_step2=False,
):
    """
    Solve the two-step lexicographic scheduling model.

    Optional scenario columns:
      release_date   -- scheduling availability date. If absent, clock_start is used.
      model_due_date -- due date used by the optimiser. If absent, due_date is used.

    Keeping these separate lets evaluation scenarios override release/due dates
    without overwriting the operational HRA/site/due-date fields.
    """
    if today is None:
        raise ValueError("An explicit evaluation/scenario reference date is required.")
    today = pd.Timestamp(today).date()

    if canonicalise_step2 and diagnose_step1_ambiguity:
        raise ValueError("canonicalise_step2 and diagnose_step1_ambiguity cannot be enabled together in the same solve.")

    df = waiting_df.reset_index(drop=True).copy()
    n = len(df)
    info_base = {
        "n_trials": n,
        "evaluation_date": today.isoformat(),
        "ct_capacity_mode": ct_capacity_mode,
        "cap_ct": cap_ct,
        "cap_aseptic": cap_aseptic,
        "cap_epma": cap_epma,
        "specialist_handoff_bdays": specialist_handoff_bdays,
        "target_days": target_days,
        "enforce_in_progress_precedence": bool(enforce_in_progress_precedence),
        "canonicalise_step2": bool(canonicalise_step2),
        "calendar_due_policy": (
            "calendar due dates are inclusive through the final eligible business day; "
            "weekend due dates roll back to the previous business day"
        ),
        "random_seed": random_seed,
        "num_search_workers": num_search_workers,
        "proof_strengthening": "tight implied domains + impossible-on-time fixing + Step-1 warm-start hint",
        "capacity_exceptions": capacity_exceptions or [],
    }
    if n == 0:
        return {
            "step1_result": None,
            "step2_result": None,
            "step1_worse_witness": None,
            "info": {**info_base, "u_star": 0, "status1": "no trials", "status2": "no trials", "status_witness": "not attempted"},
        }

    # [입력값 검증] 시나리오용 release_date/model_due_date가 있으면 사용하고,
    # 없으면 운영 원본의 clock_start/due_date를 사용한다.
    # 필수 날짜가 누락되거나 변환 불가능하면 solver로 넘기지 않고 오류를 발생시킨다.
    release_col = "release_date" if "release_date" in df.columns else "clock_start"
    due_col = "model_due_date" if "model_due_date" in df.columns else "due_date"
    release_dates = pd.to_datetime(df[release_col], errors="coerce").dt.date.tolist()
    due_dates_calendar = pd.to_datetime(df[due_col], errors="coerce").dt.date.tolist()
    if any(pd.isna(x) for x in release_dates) or any(pd.isna(x) for x in due_dates_calendar):
        raise ValueError("Every scheduled trial must have a valid release date and model due date.")

    release_bday = [date_to_bday_index(today, d) for d in release_dates]
    due_bday_raw = [calendar_due_to_latest_bday_index(today, d) for d in due_dates_calendar]
    days_remaining_calendar = [(d - today).days for d in due_dates_calendar]

    max_due_needed = max([0] + [d for d in due_bday_raw if d > 0])
    max_release = max([0] + release_bday)

    # Guaranteed-feasible horizon upper bound: imagine processing the trials one at
    # a time. For each trial, its total elapsed span is the longest required branch.
    # Summing those spans is conservative but prevents a large cohort from becoming
    # falsely INFEASIBLE merely because the requested horizon was too short.
    serial_spans = []
    for _, row in df.iterrows():
        span = int(row["p_ct_total"])
        if bool(row["needs_aseptic"]):
            span = max(span, int(specialist_handoff_bdays) + int(row["p_aseptic"]))
        if bool(row["needs_epma"]):
            span = max(span, int(specialist_handoff_bdays) + int(row["p_epma"]))
        serial_spans.append(span)
    serial_upper_bound = max_release + sum(serial_spans) + int(horizon_buffer_bdays)

    # Staff absence / temporary reduced-capacity windows can extend a feasible
    # schedule. Add a conservative business-day allowance so the model is not
    # declared infeasible merely because a long absence falls inside the horizon.
    absence_extension = 0
    for ex in capacity_exceptions or []:
        try:
            start = pd.Timestamp(ex.get("start_date")).date()
            end = pd.Timestamp(ex.get("end_date")).date()
            if end >= start:
                first = np.busday_offset(np.datetime64(start, "D"), 0, roll="forward")
                last = np.busday_offset(np.datetime64(end, "D"), 0, roll="backward")
                if last >= first:
                    absence_extension += int(np.busday_count(first, last)) + 1
        except Exception:
            continue

    # [Horizon 자동 확장] 250일로 고정해서 대규모 포트폴리오를 잘못 infeasible로
    # 판정하지 않도록, 순차 처리 상한과 임시 capacity 감소 기간을 반영해 확장한다.
    # horizon은 '목표 완료일'이 아니라 CP-SAT 시간변수의 탐색 상한이다.
    required_horizon = max(
        max_due_needed + int(horizon_buffer_bdays),
        serial_upper_bound + int(absence_extension),
    )
    horizon = max(int(horizon_bdays), int(required_horizon))
    most_overdue = min([0] + due_bday_raw)
    tardiness_upper_bound = horizon + max(0, -most_overdue) + horizon_buffer_bdays

    # [가중치 입력] priority_score는 반드시 양수여야 한다.
    # 0/음수의 지연 패널티를 허용하면 Step 2의 업무 우선순위 해석이 달라진다.
    # 결측 priority의 기본값 대체 여부는 이 함수에 들어오기 전 데이터 준비 단계에서 처리된다.
    priority_score = df["priority_score"].astype(float).tolist()
    for i, p in enumerate(priority_score):
        if not (p > 0):
            raise ValueError(f"priority_score must be positive for {df.loc[i, 'trial_id']}: {p}")
    weights = [build_priority_weight(p, r, target_days) for p, r in zip(priority_score, days_remaining_calendar)]

    model = cp_model.CpModel()
    ids = df["trial_id"].astype(str).tolist()
    needs_aseptic = df["needs_aseptic"].astype(bool).tolist()
    needs_epma = df["needs_epma"].astype(bool).tolist()

    ct_s, ct_own_e, ct_capacity_e, ct_iv, ct_demands = [], [], [], [], []
    a_s, a_e, a_iv, a_demands = [], [], [], []
    e_s, e_e, e_iv, e_demands = [], [], [], []
    completion, on_time, tardiness = [], [], []

    # [시험별 결정변수] 각 trial마다 CT 시작/종료, 선택적 Aseptic/ePMA 구간,
    # 전체 완료일, on-time 여부(0/1), 지연량을 CP-SAT 변수로 만든다.
    for i, row in df.iterrows():
        p_ct = int(row["p_ct_total"])
        p_a = int(row["p_aseptic"])
        p_e = int(row["p_epma"])
        release = max(0, int(release_bday[i]))

        # Tight per-trial domains. These bounds are implied by the original model,
        # so they improve propagation without changing any feasible schedule.
        min_span = p_ct
        if needs_aseptic[i]:
            min_span = max(min_span, int(specialist_handoff_bdays) + p_a)
        if needs_epma[i]:
            min_span = max(min_span, int(specialist_handoff_bdays) + p_e)
        earliest_completion = release + min_span
        latest_start = horizon - min_span

        # [CT 시작/종료] NewIntVar는 허용 범위 내의 정수 결정변수다.
        # own_e = s + p_ct: CT 자체 작업기간만큼 완료시점이 뒤따르게 하는 제약.
        # 시간 단위는 실제 날짜가 아닌 근무일 인덱스다.
        s = model.NewIntVar(release, latest_start, f"ct_s_{i}")
        own_e = model.NewIntVar(release + p_ct, horizon, f"ct_own_e_{i}")
        model.Add(own_e == s + p_ct)
        stage_ends = [own_e]

        # [Aseptic 조건부 route] 필요한 시험에 대해서만 Aseptic interval을 생성한다.
        # sa >= s + handoff이므로 CT 시작 이후 지정된 handoff만 지켜지면
        # Aseptic은 CT 처리와 겹쳐 진행될 수 있다. CT 완료까지 기다리라는 규칙은 아니다.
        if needs_aseptic[i]:
            sa_lb = release + int(specialist_handoff_bdays)
            sa = model.NewIntVar(sa_lb, horizon - p_a, f"a_s_{i}")
            ea = model.NewIntVar(sa_lb + p_a, horizon, f"a_e_{i}")
            iva = model.NewIntervalVar(sa, p_a, ea, f"a_iv_{i}")
            model.Add(sa >= s + specialist_handoff_bdays)
            a_s.append(sa); a_e.append(ea); a_iv.append(iva); a_demands.append(1)
            stage_ends.append(ea)
        else:
            a_s.append(None); a_e.append(None)

        # [ePMA 조건부 route] ePMA 작업이 필요한 시험만 변수/interval을 만든다.
        # Aseptic과 ePMA 사이에 별도 선후관계는 없으므로 서로 병행 가능하다.
        if needs_epma[i]:
            epma_lb = release + int(specialist_handoff_bdays)
            se = model.NewIntVar(epma_lb, horizon - p_e, f"epma_s_{i}")
            ee = model.NewIntVar(epma_lb + p_e, horizon, f"epma_e_{i}")
            ive = model.NewIntervalVar(se, p_e, ee, f"epma_iv_{i}")
            model.Add(se >= s + specialist_handoff_bdays)
            e_s.append(se); e_e.append(ee); e_iv.append(ive); e_demands.append(1)
            stage_ends.append(ee)
        else:
            e_s.append(None); e_e.append(None)

        # [Pharmacy 완료 기준] 필요한 CT/Aseptic/ePMA 작업 중 가장 늦게 끝나는 날짜가
        # 해당 trial의 전체 Pharmacy 완료일이다. 모든 route가 동시에 종료될 필요는 없다.
        c = model.NewIntVar(earliest_completion, horizon, f"completion_{i}")
        model.AddMaxEquality(c, stage_ends)
        completion.append(c)

        # [CT capacity 두 모드]
        # continuous: CT 시작부터 전체 Pharmacy 완료까지 CT 슬롯을 계속 점유.
        # ct_own_duration_only: 핵심 CT 자체 처리기간에만 슬롯을 점유.
        # 전자는 보수적인 관리/감독 capacity 가정이며, 후자는 민감도 비교용이다.
        if ct_capacity_mode == "ct_own_duration_only":
            cap_e = own_e
            ct_interval = model.NewIntervalVar(s, p_ct, own_e, f"ct_iv_{i}")
        elif ct_capacity_mode == "continuous":
            cap_e = c
            ct_size = model.NewIntVar(0, horizon, f"ct_size_{i}")
            model.Add(ct_size == c - s)
            ct_interval = model.NewIntervalVar(s, ct_size, c, f"ct_iv_{i}")
        else:
            raise ValueError("ct_capacity_mode must be 'continuous' or 'ct_own_duration_only'.")

        ct_s.append(s); ct_own_e.append(own_e); ct_capacity_e.append(cap_e); ct_iv.append(ct_interval); ct_demands.append(1)

        # [기한 충족 여부] d는 달력일 목표를 근무일 종료경계로 바꾼 값이다.
        # earliest_completion이 d보다 늦으면 on_time=0으로 고정해 탐색을 단축한다.
        # 나머지 경우에는 c<=d이면 1, c>d이면 0인 Boolean 제약을 건다.
        d = int(due_bday_raw[i])
        ot = model.NewBoolVar(f"on_time_{i}")
        if d < earliest_completion:
            # Even the earliest possible completion misses the deadline.
            model.Add(ot == 0)
        elif d >= horizon:
            model.Add(ot == 1)
        else:
            model.Add(c <= d).OnlyEnforceIf(ot)
            model.Add(c > d).OnlyEnforceIf(ot.Not())
        on_time.append(ot)

        # [지연량] tardiness=max(0, 완료일-기한)로 음수 지연을 0으로 처리한다.
        # solver 내부 지연량은 '근무일' 기준이며, 화면의 calendar-day 지연과 다르다.
        tard_ub_i = max(0, horizon - d)
        tard = model.NewIntVar(0, tard_ub_i, f"tardiness_{i}")
        if d < earliest_completion:
            # c - d is strictly positive over the entire domain.
            model.Add(tard == c - d)
        elif d >= horizon:
            model.Add(tard == 0)
        else:
            model.AddMaxEquality(tard, [0, c - d])
        tardiness.append(tard)

    # --------------------------------------------------------
    # Operational continuity + manual override constraints
    # --------------------------------------------------------
    # The automatic rule keeps unranked in-progress work ahead of unranked
    # not-started work. A saved manual queue order is an explicit Pharmacy
    # override and therefore takes precedence over that automatic continuity
    # preference. Rank is still a start-precedence relation rather than a
    # one-at-a-time sequence, so capacity >1 can give equal CT start dates.
    in_progress = (
        df.get("is_in_progress", pd.Series([False] * n)).fillna(False).astype(bool).tolist()
    )
    manual_rank = pd.to_numeric(
        df.get("manual_rank", pd.Series([None] * n)), errors="coerce"
    ).tolist()
    ranked = [i for i, r in enumerate(manual_rank) if pd.notna(r) and float(r) > 0]
    ranked_set = set(ranked)

    # [Manual override - 중요] 사용자가 순위를 지정하면 이를 강제 시작 순서로 반영한다.
    # 낮은 manual_rank가 높은 rank보다 늦게 CT를 시작하지 않도록 제약한다.
    # 다만 <=를 쓰므로 CT capacity가 충분하면 같은 날 시작할 수 있다.
    # rank는 독점 실행 순서가 아니라 시작시점의 선후관계이다.
    # Explicit manual ranks override the automatic continuity preference.
    for i in ranked:
        for j in ranked:
            if i != j and float(manual_rank[i]) < float(manual_rank[j]):
                model.Add(ct_s[i] <= ct_s[j])
        for j in range(n):
            if j != i and j not in ranked_set:
                model.Add(ct_s[i] <= ct_s[j])

    # Optional operational-continuity rule.  The dissertation engine keeps this
    # available for backward compatibility, but the NHS rolling-horizon app
    # disables it so that existing residual work and newly arrived work compete
    # in the same lexicographic optimisation.  This lets Step 1 genuinely
    # maximise the number completed on time; explicit manual ranks still act as
    # hard Pharmacy overrides when staff need to protect a particular sequence.
    if enforce_in_progress_precedence:
        for i in range(n):
            if i in ranked_set or not in_progress[i]:
                continue
            for j in range(n):
                if j != i and j not in ranked_set and not in_progress[j]:
                    model.Add(ct_s[i] <= ct_s[j])

    # --------------------------------------------------------
    # Temporary resource reductions (staff absence, training, etc.)
    # --------------------------------------------------------
    # [임시 capacity 감소] 직원 휴가/교육 등으로 특정 기간의 가용 슬롯이 줄면
    # 전체 기본 capacity 자체를 바꾸지 않고 그 기간에만 차단 interval을 추가한다.
    # 예: ePMA 기본 1 → 특정 주 available=0이면 그 주의 ePMA 슬롯 1개를 차단한다.
    def add_capacity_blocks(team, base_capacity, intervals, demands):
        if base_capacity <= 0:
            return
        daily_capacity = [int(base_capacity)] * int(horizon)
        for ex in capacity_exceptions or []:
            if str(ex.get("workstream", "")).strip() != team:
                continue
            try:
                available = int(ex.get("available_capacity"))
                available = max(0, min(int(base_capacity), available))
                start_date = pd.Timestamp(ex.get("start_date")).date()
                end_date = pd.Timestamp(ex.get("end_date")).date()
                if end_date < start_date:
                    continue
                first = np.busday_offset(np.datetime64(start_date, "D"), 0, roll="forward")
                last = np.busday_offset(np.datetime64(end_date, "D"), 0, roll="backward")
                if last < first:
                    continue
                start_idx = max(0, int(np.busday_count(np.datetime64(today, "D"), first)))
                end_idx = min(
                    int(horizon),
                    int(np.busday_count(np.datetime64(today, "D"), last)) + 1,
                )
                for t in range(start_idx, max(start_idx, end_idx)):
                    daily_capacity[t] = min(daily_capacity[t], available)
            except Exception:
                continue

        # Compress consecutive days with the same reduced capacity into one
        # fixed blocking interval. Its demand consumes the unavailable slots.
        t = 0
        block_no = 0
        while t < int(horizon):
            cap = daily_capacity[t]
            if cap >= int(base_capacity):
                t += 1
                continue
            start = t
            while t < int(horizon) and daily_capacity[t] == cap:
                t += 1
            size = t - start
            reduction = int(base_capacity) - int(cap)
            if size > 0 and reduction > 0:
                # Use the long-standing IntervalVar API for broad OR-Tools compatibility.
                iv = model.NewIntervalVar(start, size, start + size, f"{team}_capacity_block_{block_no}")
                intervals.append(iv)
                demands.append(reduction)
                block_no += 1

    add_capacity_blocks("CT", int(cap_ct), ct_iv, ct_demands)
    add_capacity_blocks("Aseptic", int(cap_aseptic), a_iv, a_demands)
    add_capacity_blocks("ePMA", int(cap_epma), e_iv, e_demands)

    # [핵심 자원 제약] AddCumulative는 같은 시점에 진행되는 작업 demand의 합이
    # 팀별 capacity(CT 3/Aseptic 2/ePMA 1 기본값)를 넘지 못하게 한다.
    # 각 시험의 demand=1은 직원 1명을 의미하는 것이 아니라 슬롯 1개 점유를 뜻한다.
    model.AddCumulative(ct_iv, ct_demands, int(cap_ct))
    if a_iv:
        model.AddCumulative(a_iv, a_demands, int(cap_aseptic))
    if e_iv:
        model.AddCumulative(e_iv, e_demands, int(cap_epma))

    # Step 1: maximise number of on-time trials.
    # [Step 1 - 최우선 목표] 모든 시험의 on_time(0 또는 1) 합을 최대화한다.
    # priority_score는 여기서 사용되지 않는다. 먼저 목표기한 내 완료 건수를 확보한다.
    model.Maximize(sum(on_time))
    solver1 = cp_model.CpSolver()
    _configure_solver(solver1, time_limit_s, num_search_workers, random_seed)
    t0 = time.perf_counter()
    status1 = solver1.Solve(model)
    runtime1 = time.perf_counter() - t0

    # [최적성 구분] OPTIMAL은 최대 완료건수의 최적성이 증명됐다는 의미.
    # FEASIBLE은 가능한 해를 찾았지만 더 좋은 해가 없다고 증명하지 못했다는 뜻.
    # 실패하면 Step 2로 진행하지 않고 상태를 반환한다.
    if status1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "step1_result": None,
            "step2_result": None,
            "step1_worse_witness": None,
            "info": {
                **info_base,
                "status1": solver1.StatusName(status1),
                "status2": "not attempted",
                "horizon_used": horizon,
                "horizon_extended": horizon > horizon_bdays,
            },
        }

    u_star = int(round(solver1.ObjectiveValue()))
    step1_result = _extract_schedule(
        solver1, today, ids, ct_s, ct_own_e, ct_capacity_e, a_s, a_e, e_s, e_e,
        completion, due_dates_calendar, on_time, tardiness,
        needs_aseptic, needs_epma, priority_score, weights,
    )

    # Step 2: retain Step-1 optimum and minimise priority-weighted tardiness.
    # [Step 2 - 두 번째 목표] Step 1의 on-time 건수(u_star)를 동등 제약으로 고정한다.
    # 그 조건에서 priority_score × 근무일 지연의 총합을 최소화한다.
    # 따라서 Step 2는 Step 1에서 확보한 on-time 건수를 줄일 수 없다.
    # 단 Step 1이 FEASIBLE이면 u_star가 진짜 전역 최댓값인지는 아직 미증명이다.
    model.Add(sum(on_time) == u_star)
    # [가중치 100배] CP-SAT 목적함수의 계수를 정수로 만들기 위해
    # priority 가중치를 100배 하고 반올림한다. 소수 둘째 자리 정밀도를 보존하는 방식이다.
    # 임상적 가중치를 100배 더 중요하게 본다는 의미가 아니다.
    scaled_weights = [int(round(w * 100)) for w in weights]
    weighted_tardiness_expr = sum(scaled_weights[i] * tardiness[i] for i in range(n))
    model.Minimize(weighted_tardiness_expr)

    # Warm-start Step 2 from the proven Step-1 optimum. This does not constrain
    # Step 2; it simply supplies CP-SAT with a strong feasible incumbent.
    hint_vars = ct_s + ct_own_e + ct_capacity_e + a_s + a_e + e_s + e_e + completion + on_time + tardiness
    _add_solution_hint(model, solver1, hint_vars)

    # [별도 최적화] Step 2는 Step 1과 다른 목적함수를 설정하고 별도 CpSolver로 푼다.
    # Step 1에서 얻은 힌트를 넣지만 새 최적화 탐색을 수행한다.
    solver2 = cp_model.CpSolver()
    _configure_solver(solver2, time_limit_s, num_search_workers, random_seed)
    t0 = time.perf_counter()
    status2 = solver2.Solve(model)
    runtime2 = time.perf_counter() - t0

    if status2 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "step1_result": step1_result,
            "step2_result": None,
            "step1_worse_witness": None,
            "info": {
                **info_base,
                "u_star": u_star,
                "status1": solver1.StatusName(status1),
                "status2": solver2.StatusName(status2),
                "objective_step1": u_star,
                "runtime_step1_s": runtime1,
                "horizon_used": horizon,
                "horizon_extended": horizon > horizon_bdays,
            },
        }

    step2_result = _extract_schedule(
        solver2, today, ids, ct_s, ct_own_e, ct_capacity_e, a_s, a_e, e_s, e_e,
        completion, due_dates_calendar, on_time, tardiness,
        needs_aseptic, needs_epma, priority_score, weights,
    )
    objective_unscaled = float(
        sum(w * t for w, t in zip(weights, step2_result.sort_values("trial_id").set_index("trial_id").loc[ids, "tardiness_bdays_rec"].tolist()))
    )
    # [최적성 검증] ObjectiveValue=찾은 해의 Step 2 목적값,
    # BestObjectiveBound=증명된 한계값. 두 값 차이로 gap(%)을 계산한다.
    # status=FEASIBLE은 해가 존재한다는 뜻이지 전역 최적해 증명은 아니다.
    objective_scaled = float(solver2.ObjectiveValue())
    best_bound_scaled = float(solver2.BestObjectiveBound())
    if abs(objective_scaled) < 1e-9:
        step2_gap_pct = 0.0 if abs(best_bound_scaled) < 1e-9 else None
    else:
        step2_gap_pct = max(0.0, (objective_scaled - best_bound_scaled) / abs(objective_scaled) * 100.0)

    # Optional diagnostic: test whether Step 1 leaves secondary schedule quality
    # under-determined. We deliberately avoid a horizon-maximising "bad" schedule.
    #
    # Stage W1: find the *nearest strictly worse* weighted-tardiness value that still
    # preserves the same Step-1 optimum u*.
    # Stage W2: fix that nearest-worse value and minimise total completion time. This
    # left-shifts the witness and removes gratuitous idling as far as the model can,
    # making the witness more defensible for dissertation interpretation.
    witness_result = None
    status_witness_name = "not attempted"
    status_witness_leftshift_name = "not attempted"
    witness_objective_scaled = None
    witness_objective_unscaled = None
    witness_delta_unscaled = None
    runtime_witness = None
    runtime_witness_leftshift = None
    # [선택적 논문 진단] Step 1 완료건수가 같아도 지연 결과가 달라질 수 있는지 검사.
    # Step 2가 OPTIMAL일 때만 더 나쁜 목적값(+1 정수 단위)의 인접 해를 탐색한다.
    # 일반적인 필수 앱 실행 경로는 아니며, 증명 실패한 진단값은 논문 근거로 쓰지 않는다.
    if bool(diagnose_step1_ambiguity) and status2 == cp_model.OPTIMAL:
        best_scaled = int(round(solver2.ObjectiveValue()))
        model.Add(weighted_tardiness_expr >= best_scaled + 1)
        model.Minimize(weighted_tardiness_expr)

        solver3 = cp_model.CpSolver()
        _configure_solver(solver3, time_limit_s, num_search_workers, random_seed)
        t0 = time.perf_counter()
        status3 = solver3.Solve(model)
        runtime_witness = time.perf_counter() - t0
        status_witness_name = solver3.StatusName(status3)

        if status3 == cp_model.OPTIMAL:
            nearest_worse_scaled = int(round(solver3.ObjectiveValue()))
            model.Add(weighted_tardiness_expr == nearest_worse_scaled)
            model.Minimize(sum(completion))

            solver4 = cp_model.CpSolver()
            _configure_solver(solver4, time_limit_s, num_search_workers, random_seed)
            t0 = time.perf_counter()
            status4 = solver4.Solve(model)
            runtime_witness_leftshift = time.perf_counter() - t0
            status_witness_leftshift_name = solver4.StatusName(status4)

            if status4 == cp_model.OPTIMAL:
                witness_result = _extract_schedule(
                    solver4, today, ids, ct_s, ct_own_e, ct_capacity_e, a_s, a_e, e_s, e_e,
                    completion, due_dates_calendar, on_time, tardiness,
                    needs_aseptic, needs_epma, priority_score, weights,
                )
                witness_objective_scaled = float(nearest_worse_scaled)
                witness_tard = witness_result.set_index("trial_id").loc[ids, "tardiness_bdays_rec"].tolist()
                witness_objective_unscaled = float(sum(w * t for w, t in zip(weights, witness_tard)))
                witness_delta_unscaled = witness_objective_unscaled - objective_unscaled
            elif status4 == cp_model.FEASIBLE:
                status_witness_leftshift_name = "FEASIBLE (left-shift optimum not proved; not used as dissertation evidence)"
        elif status3 == cp_model.FEASIBLE:
            # A feasible but not proven-nearest witness is not used as dissertation
            # evidence. Keep the status so the UI can say the diagnostic is unresolved.
            status_witness_leftshift_name = "not attempted: nearest-worse optimum not proved"

    # --------------------------------------------------------
    # Optional deterministic canonicalisation for the operational app.
    # --------------------------------------------------------
    # Step 2 can legitimately stop at FEASIBLE under a time limit.  In that case
    # several schedules can have exactly the same incumbent Step-2 objective, and
    # a parallel search may return different trial-level dates from run to run.
    # When requested by the operational adapter, freeze the incumbent weighted-
    # tardiness value and select one canonical schedule from that objective level:
    #   1) minimise total completion time (remove gratuitous idling), then
    #   2) use a stable trial-ID-weighted CT-start expression to break residual ties.
    # This NEVER trades away the Step-1 optimum or worsens the Step-2 incumbent
    # objective; it only selects a repeatable representative among schedules with
    # the exact same weighted-tardiness value.
    canonical_status_name = "not requested"
    canonical_runtime_s = None
    canonical_result = None
    canonical_objective = None
    # [결과 일관성] Step 2에서 찾은 동일한 가중 지연 목적값을 고정하고,
    # 총 완료시점 합을 줄인 다음 trial ID 기준으로 남는 동률을 가른다.
    # completion_scale = max_stable_start+1은 완료시점 합의 우선순위를
    # tie-breaker보다 항상 크게 만들기 위한 계산값이지 NHS의 날짜 기준이 아니다.
    # 시간제한 안에 FEASIBLE만 찾으면 완전한 동일 결과 재현까지 증명한 것은 아니다.
    if bool(canonicalise_step2):
        incumbent_scaled = int(round(objective_scaled))
        model.Add(weighted_tardiness_expr == incumbent_scaled)

        # Canonical tie-break.  Total completion time dominates the secondary
        # stable-start term by construction, so the latter is used only when the
        # total completion sum is identical.
        alphabetical = sorted(range(n), key=lambda i: ids[i])
        stable_weight = {idx: n - pos for pos, idx in enumerate(alphabetical)}
        stable_start_expr = sum(int(stable_weight[i]) * ct_s[i] for i in range(n))
        max_stable_start = int(horizon) * sum(int(v) for v in stable_weight.values())
        completion_scale = max_stable_start + 1
        canonical_expr = completion_scale * sum(completion) + stable_start_expr
        model.Minimize(canonical_expr)

        solver_canonical = cp_model.CpSolver()
        _configure_solver(solver_canonical, time_limit_s, num_search_workers, random_seed)
        t0 = time.perf_counter()
        status_canonical = solver_canonical.Solve(model)
        canonical_runtime_s = time.perf_counter() - t0
        canonical_status_name = solver_canonical.StatusName(status_canonical)

        if status_canonical in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            canonical_result = _extract_schedule(
                solver_canonical, today, ids, ct_s, ct_own_e, ct_capacity_e, a_s, a_e, e_s, e_e,
                completion, due_dates_calendar, on_time, tardiness,
                needs_aseptic, needs_epma, priority_score, weights,
            )
            canonical_objective = float(solver_canonical.ObjectiveValue())
            # The equality above guarantees that the operationally reported Step-2
            # objective is unchanged.  Only the representative schedule is replaced.
            step2_result = canonical_result

    # [설명 가능성/기술 검토] solver 상태, 최적성 gap, 실행시간, 실제 사용된 horizon,
    # 입력 파라미터를 info 딕셔너리로 반환한다. 기술 담당자가 성능과 가정을 추적할 수 있다.
    info = {
        **info_base,
        "u_star": u_star,
        "status1": solver1.StatusName(status1),
        "status2": solver2.StatusName(status2),
        "status_witness": status_witness_name,
        "status_witness_leftshift": status_witness_leftshift_name,
        "objective_step1": u_star,
        "objective_step2_scaled": objective_scaled,
        "objective_step2_best_bound_scaled": best_bound_scaled,
        "step2_optimality_gap_pct": step2_gap_pct,
        "objective_step2_unscaled": objective_unscaled,
        "witness_objective_scaled": witness_objective_scaled,
        "witness_objective_unscaled": witness_objective_unscaled,
        "witness_delta_unscaled": witness_delta_unscaled,
        "step1_secondary_ambiguity_proved": witness_result is not None,
        "runtime_step1_s": runtime1,
        "runtime_step2_s": runtime2,
        "canonicalisation_status": canonical_status_name,
        "canonicalisation_runtime_s": canonical_runtime_s,
        "canonicalisation_objective": canonical_objective,
        "runtime_witness_s": runtime_witness,
        "runtime_witness_leftshift_s": runtime_witness_leftshift,
        "horizon_used": horizon,
        "horizon_extended": horizon > horizon_bdays,
        "serial_feasible_upper_bound": serial_upper_bound,
    }
    return {
        "step1_result": step1_result,
        "step2_result": step2_result,
        "step1_worse_witness": witness_result,
        "info": info,
    }
