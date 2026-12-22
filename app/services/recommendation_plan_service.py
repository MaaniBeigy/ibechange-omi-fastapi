"""Make one constrained policy decision for the current selected-content queue."""

import hashlib
import json
import logging
import os
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone
from itertools import combinations
from typing import Callable
from zoneinfo import ZoneInfo

from sqlalchemy import func, or_
from sqlmodel import Session, select

from app.models.artemis import MissionScheduledStep
from app.models.event import Event
from app.models.mission import Mission
from app.models.policy_decision import PolicyDecision
from app.models.recommendation import Recommendation
from app.models.recommendation_plan import RecommendationPlan
from app.models.selected_content import SelectedContent
from app.models.user import User
from app.services.policy_learning_service import prepare_policy, record_next_state
from app.services.rl_observations import observed_history
from app.services.rl_policy import (
    MAX_RECOMMENDATION_CLASS_PER_DAY,
    MAX_REMINDERS_PER_DAY,
    MIN_RECOMMENDATION_CLASS_PER_DAY,
    MIN_REMINDERS_PER_DAY,
    InfeasibleQueueError,
    QueueItem,
    decide_epoch,
    feedback_type,
    load_policy_artifacts,
    policy_kind,
)
from app.services.wearable_observations import wearable_observation
from app.utils.helpers import (
    _aware_utc,
    _iso_to_utc_aware,
    _to_naive_utc,
    policy_timezone,
)

logger = logging.getLogger(__name__)

DeadlineResolver = Callable[[Session, SelectedContent, dict, datetime], datetime | None]


def current_queue(db, user_id, epoch):
    day = _aware_utc(epoch).astimezone(policy_timezone()).date()
    # Once a participant has daily CS plans, a legacy queue must not reappear tomorrow.
    rows = (
        select(SelectedContent)
        .where(
            SelectedContent.user_id == user_id,
            SelectedContent.is_deleted == False,
            or_(
                SelectedContent.delivery_date == None,
                SelectedContent.delivery_date <= day,
            ),
        )
        .order_by(
            SelectedContent.delivery_date.desc().nulls_last(),
            func.coalesce(
                SelectedContent.source_created_at,
                SelectedContent.modified_at,
                SelectedContent.created_at,
            ).desc(),
            SelectedContent.id.desc(),
        )
        .limit(1)
        .execution_options(populate_existing=True)
    )
    selected = db.exec(rows).first()
    return selected if selected and selected.delivery_date in (None, day) else None


def _source_time(value: str) -> datetime | None:
    """Interpret an Artemis interval endpoint in the configured mission zone."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc)
    zone = ZoneInfo(os.getenv("ARTEMIS_SCHEDULE_TIMEZONE", "UTC"))
    first = parsed.replace(tzinfo=zone, fold=0)
    second = parsed.replace(tzinfo=zone, fold=1)
    if first.utcoffset() != second.utcoffset():
        return None
    result = first.astimezone(timezone.utc)
    if result.astimezone(zone).replace(tzinfo=None) != parsed:
        return None
    return result


def resolve_reminder_deadline(
    db: Session, selected: SelectedContent, content: dict, epoch: datetime
) -> datetime | None:
    """Use today's last Artemis step, or the selected mission's global end."""
    zone = policy_timezone()
    day = _aware_utc(epoch).astimezone(zone).date()
    if selected.delivery_date is not None:
        limits = [
            value
            for value in (selected.task_scheduled_for, selected.mission_end_time)
            if value is not None
        ]
        if content.get("latest_time"):
            limits.append(datetime.fromisoformat(content["latest_time"]))
        return min(map(_aware_utc, limits)) if limits else _day_bounds(day, zone)[1]
    steps = db.exec(
        select(MissionScheduledStep).where(
            MissionScheduledStep.user_id == selected.user_id,
            MissionScheduledStep.mission_code == content["mission_id"],
            MissionScheduledStep.is_active == True,
        )
    ).all()
    deadlines = []
    for step in steps:
        if step.end_date_raw is not None:
            raw_end = datetime.fromisoformat(step.end_date_raw)
            deadline = _source_time(step.end_date_raw)
            if deadline is None:
                if raw_end.date() == day:
                    return None
                continue
        elif step.scheduled_for is not None:
            deadline = _aware_utc(step.scheduled_for)
        else:
            continue
        if deadline.astimezone(zone).date() == day:
            deadlines.append(deadline)
    if deadlines:
        return max(deadlines)
    if selected.mission_end_time is not None:
        return _aware_utc(selected.mission_end_time)
    if selected.mission_start_time is not None:
        return _aware_utc(selected.mission_start_time) + timedelta(days=7)
    return None


def _day_bounds(day: date, zone: ZoneInfo) -> tuple[datetime, datetime]:
    """Return UTC bounds for one local calendar day."""
    start = datetime.combine(day, time.min, zone).astimezone(timezone.utc)
    end = datetime.combine(day + timedelta(days=1), time.min, zone).astimezone(
        timezone.utc
    )
    return start, end


def _occurrences(contents: list[dict], day: date) -> list[tuple[int, str, dict]]:
    """Give unchanged queue entries a stable identity across repeated updates."""
    repetitions: Counter[tuple] = Counter()
    result = []
    for index, content in enumerate(contents):
        if content.get("delivery_date") not in (None, day.isoformat()):
            continue
        identity = (
            content.get("id"),
            content.get("type"),
            content.get("mission_id"),
            content.get("mission_process_id"),
        )
        repetitions[identity] += 1
        encoded = json.dumps((identity, repetitions[identity]), separators=(",", ":"))
        key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        result.append((index, key, content))
    return result


def _waking_deadline(quiet_start: int, quiet_end: int) -> int:
    """Return the last local minute before overnight quiet hours."""
    return quiet_start * 60 - 1 if quiet_start > quiet_end else 1439


def _delivery_counts(
    db: Session,
    user_id,
    prior: list[tuple[RecommendationPlan, Recommendation]],
    week_begin: datetime,
    day_end: datetime,
    zone: ZoneInfo,
    epoch: datetime,
) -> tuple[Counter, Counter]:
    """Match planned sends to broker confirmations and count unmatched sends."""
    planned: Counter[tuple] = Counter()
    for plan, recommendation in prior:
        mission = db.get(Mission, plan.mission_id) if plan.mission_id else None
        planned[
            (
                _aware_utc(plan.scheduled_for).astimezone(zone).date(),
                recommendation.content_id,
                feedback_type(plan.content_type or recommendation.content_type),
                mission.mission_id if mission else None,
                plan.mission_process_id,
            )
        ] += 1
    rows = db.exec(
        select(Event).where(
            Event.user_id == user_id,
            Event.event_name == "notification_sent",
            Event.event_start_time >= _to_naive_utc(week_begin),
            Event.event_start_time < _to_naive_utc(day_end),
            Event.event_start_time <= _to_naive_utc(epoch),
            Event.created_at <= epoch,
            Event.is_deleted == False,
            Event.is_virtual == False,
        )
    ).all()
    confirmed: Counter[tuple] = Counter()
    for event in rows:
        properties = event.characteristics or {}
        confirmed[
            (
                _aware_utc(event.event_start_time).astimezone(zone).date(),
                properties.get("content_id"),
                feedback_type(properties.get("content_type")),
                properties.get("mission_id"),
                properties.get("mission_process_id"),
            )
        ] += 1
    return planned, confirmed


def _daily_candidates(items, sent_by_class, remaining_slots):
    """Consider the largest ordered subsets first, breaking ties in CS order.

    The CS contract limits this search to the daily cap (four items on INT).
    Externally sent notifications can consume part of that budget after selection.
    """
    maximum = {
        "recommendation": MAX_RECOMMENDATION_CLASS_PER_DAY,
        "reminder": MAX_REMINDERS_PER_DAY,
    }
    minimum = {
        "recommendation": MIN_RECOMMENDATION_CLASS_PER_DAY,
        "reminder": MIN_REMINDERS_PER_DAY,
    }
    for size in range(min(len(items), remaining_slots), 0, -1):
        for positions in combinations(range(len(items)), size):
            counts = Counter(items[i].kind for i in positions)
            if all(
                minimum[kind] <= sent_by_class[kind] + count <= maximum[kind]
                for kind, count in counts.items()
            ):
                yield positions


def _log_exclusions(
    selected, epoch, occurrences, items, kept, minute, sent_by_class, slots
):
    """Record which original CS entries could not fit at this decision epoch."""
    used = Counter(items[i].kind for i in kept)
    for position, item in enumerate(items):
        if position in kept:
            continue
        index, _, content = occurrences[position]
        limit = (
            MAX_REMINDERS_PER_DAY
            if item.kind == "reminder"
            else MAX_RECOMMENDATION_CLASS_PER_DAY
        )
        if item.deadline_minute < minute:
            reason = "deadline passed"
        elif len(kept) >= slots:
            reason = "daily or weekly notification limit"
        elif sent_by_class[item.kind] + used[item.kind] >= limit:
            reason = "content class limit"
        else:
            reason = "no slot with required spacing, quiet hours and deadlines"
        logger.warning(
            "Excluded from this epoch: plan=%s participant=%s epoch=%s index=%s content=%s reason=%s",
            selected.source_plan_id,
            selected.user_id,
            epoch,
            index,
            content["id"],
            reason,
        )


def generate_recommendation_plan(
    selected: SelectedContent,
    epoch: datetime,
    db: Session,
    deadline_resolver: DeadlineResolver | None = None,
) -> RecommendationPlan | None:
    """Persist one policy decision and its probability for the latest queue epoch."""
    if selected.is_deleted:
        return None
    deadline_resolver = deadline_resolver or resolve_reminder_deadline
    user = db.get(User, selected.user_id)
    if user is None or user.is_deleted:
        return None
    epoch = _aware_utc(epoch)
    observed_at = min(epoch, datetime.now(timezone.utc))
    if db.exec(
        select(PolicyDecision).where(
            PolicyDecision.user_id == selected.user_id,
            PolicyDecision.superseded_by == None,
            PolicyDecision.decided_at >= epoch,
        )
    ).first():
        return None

    zone = policy_timezone()
    local_epoch = epoch.astimezone(zone)
    day = local_epoch.date()
    if selected.delivery_date not in (None, day):
        return None
    day_begin, day_end = _day_bounds(day, zone)
    week_start = day - timedelta(days=day.weekday())
    week_begin, _ = _day_bounds(week_start, zone)
    prior = db.exec(
        select(RecommendationPlan, Recommendation)
        .join(Recommendation, Recommendation.id == RecommendationPlan.recommendation_id)
        .where(
            RecommendationPlan.user_id == selected.user_id,
            RecommendationPlan.scheduled_for >= week_begin,
            RecommendationPlan.scheduled_for < day_end,
            # A revision hides old proposals from dispatch immediately. A due
            # or submitted attempt can still be awaiting its confirmation.
            or_(
                RecommendationPlan.is_deleted == False,
                RecommendationPlan.submitted_at != None,
                RecommendationPlan.deleted_at >= RecommendationPlan.scheduled_for,
            ),
        )
    ).all()
    # A proposal is not a delivery. Keep unresolved proposals reserved for a
    # confirmation window; afterwards the same occurrence can be decided again.
    attributes = (user.characteristics or {}).get("attributes", {})
    wearer = attributes.get("wearable") == "yes"
    artifact = load_policy_artifacts()["wearer" if wearer else "nonwearer"]
    timeout = float(
        artifact.metadata.get("delivery_timeout_min", artifact.metadata["grid_min"])
    )
    confirmed_plans = []
    sent_keys = set()
    for plan, recommendation in prior:
        decision = db.exec(
            select(PolicyDecision).where(
                PolicyDecision.user_id == user.id,
                PolicyDecision.plan_id == plan.plan_id,
                PolicyDecision.decided_at == plan.scheduled_for,
                PolicyDecision.occurrence_index == plan.occurrence_index,
                PolicyDecision.action == 1,
            )
        ).first()
        sent_event = (
            db.get(Event, decision.outcome_event_id)
            if decision and decision.outcome_event_id
            else None
        )
        confirmed = bool(
            sent_event
            and sent_event.event_name == "notification_sent"
            and not sent_event.is_deleted
            and not sent_event.is_virtual
            and _aware_utc(sent_event.created_at) <= observed_at
            and _aware_utc(sent_event.event_start_time) <= observed_at
        )
        relevant = (
            plan.plan_id == selected.id
            if selected.delivery_date is None
            else day_begin <= _aware_utc(plan.scheduled_for) < day_end
        )
        if confirmed:
            confirmed_plans.append((plan, recommendation))
            if relevant:
                sent_keys.add(plan.occurrence_key)
        elif relevant and observed_at < _aware_utc(plan.scheduled_for) + timedelta(
            minutes=timeout
        ):
            # Until the grid timeout a possible in-flight send also blocks a
            # reordered head: the blackout applies across the entire user.
            return None
    planned_counts, confirmed_counts = _delivery_counts(
        db, user.id, confirmed_plans, week_begin, day_end, zone, observed_at
    )
    # Confirmed events supply actual timing and budgets; proposals do not.
    combined_counts = confirmed_counts
    unmatched_confirmed = confirmed_counts - planned_counts
    occurrences = []
    for row in _occurrences(selected.contents or [], day):
        index, key, content = row
        if key in sent_keys:
            continue
        identity = (
            day,
            content["id"],
            feedback_type(content["type"]),
            content["mission_id"],
            content.get("mission_process_id"),
        )
        if unmatched_confirmed[identity]:
            unmatched_confirmed[identity] -= 1
            continue
        occurrences.append(row)
    if not occurrences:
        return None

    policy = prepare_policy(db, user.id, artifact, observed_at)
    history = observed_history(
        db, user.id, observed_at, policy.metadata, zone, decision_at=epoch
    )
    sent_recommendation_class = sum(
        count
        for identity, count in combined_counts.items()
        if identity[0] == day and identity[2] in {"recommendation", "resource"}
    )
    sent_reminders = sum(
        count
        for identity, count in combined_counts.items()
        if identity[0] == day and identity[2] == "reminder"
    )
    sent_day = sum(
        count for identity, count in combined_counts.items() if identity[0] == day
    )
    sent_week = sum(combined_counts.values())
    daily = selected.delivery_date is not None
    sent_by_class = {
        "recommendation": sent_recommendation_class,
        "reminder": sent_reminders,
    }
    day_cap = int(policy.metadata["cap_per_day"])
    # Enforce the structural CS contract first. Allow recovery only within
    # these bounds. Legacy queues instead carry excess content to another day.
    remaining_by_class = {
        "recommendation": MAX_RECOMMENDATION_CLASS_PER_DAY,
        "reminder": MAX_REMINDERS_PER_DAY,
    }
    remaining_total = day_cap
    if not daily:
        remaining_total = max(0, day_cap - sent_day)
        for kind in remaining_by_class:
            remaining_by_class[kind] = max(
                0, remaining_by_class[kind] - sent_by_class[kind]
            )
    today_occurrences = []
    for row in occurrences:
        kind = policy_kind(row[2]["type"])
        class_full = remaining_by_class[kind] == 0
        if class_full or len(today_occurrences) >= remaining_total:
            limit = "content class" if class_full else "notification"
            if selected.delivery_date is not None:
                raise InfeasibleQueueError(f"Daily CS plan exceeds the {limit} limit")
            if kind == "reminder":
                deadline = deadline_resolver(db, selected, row[2], epoch)
                if deadline is not None and _aware_utc(deadline) <= day_end:
                    raise InfeasibleQueueError(f"Daily {limit} limit would be exceeded")
            break
        today_occurrences.append(row)
        remaining_by_class[kind] -= 1
    available_kinds = {policy_kind(row[2]["type"]) for row in occurrences}
    selected_counts = Counter(policy_kind(row[2]["type"]) for row in today_occurrences)
    if (
        "recommendation" in available_kinds
        and sent_recommendation_class + selected_counts["recommendation"]
        < MIN_RECOMMENDATION_CLASS_PER_DAY
    ) or (
        "reminder" in available_kinds
        and sent_reminders + selected_counts["reminder"] < MIN_REMINDERS_PER_DAY
    ):
        raise InfeasibleQueueError(
            "Ordered daily queue cannot meet the content class minimum"
        )
    if not today_occurrences:
        return None
    occurrences = today_occurrences

    minute = local_epoch.hour * 60 + local_epoch.minute
    quiet_start = int(policy.metadata["quiet_hour_start"])
    quiet_end = int(policy.metadata["quiet_hour_end"])
    waking_deadline = _waking_deadline(quiet_start, quiet_end)
    items = []
    deadlines = []
    for _, _, content in occurrences:
        earliest_minute = 0
        if content["type"] == "hour_reminder":
            earliest = (
                _aware_utc(selected.task_scheduled_for) - timedelta(hours=1)
            ).astimezone(zone)
            earliest_minute = (
                (
                    earliest.hour * 60
                    + earliest.minute
                    + int(bool(earliest.second or earliest.microsecond))
                )
                if earliest.date() == day
                else (1440 if earliest.date() > day else 0)
            )
        if policy_kind(content["type"]) == "reminder":
            deadline = deadline_resolver(db, selected, content, epoch)
            if deadline is None:
                raise InfeasibleQueueError(
                    "Reminder has no Artemis deadline or mission end time"
                )
            deadline = _aware_utc(deadline)
        else:
            deadline = (
                _iso_to_utc_aware(content["latest_time"])
                if content.get("latest_time")
                else None
            )
        deadline_minute = waking_deadline
        if deadline is not None:
            last = (
                deadline - timedelta(microseconds=1)
                if selected.delivery_date is not None or content.get("latest_time")
                else deadline
            )
            local_deadline = last.astimezone(zone)
            if last < epoch:
                deadline_minute = -1
            elif local_deadline.date() == day:
                deadline_minute = local_deadline.hour * 60 + local_deadline.minute
        items.append(QueueItem(content["type"], deadline_minute, earliest_minute))
        deadlines.append(deadline)

    wearable = wearable_observation(db, user.id, observed_at) if wearer else None
    seed = int.from_bytes(
        hashlib.sha256(
            f"{user.id}:{epoch.isoformat()}:{policy.metadata.get('seed', 0)}".encode()
        ).digest()[:8],
        "big",
    )
    slots = min(day_cap - sent_day, int(policy.metadata["cap_per_week"]) - sent_week)
    candidates = (
        _daily_candidates(items, sent_by_class, slots)
        if daily
        else [tuple(range(len(items)))]
    )
    for positions in candidates:
        queue = tuple(items[i] for i in positions)
        kinds = {item.kind for item in queue}
        mission_minute = max(
            (item.deadline_minute for item in queue if item.kind == "reminder"),
            default=None,
        )
        if selected.task_scheduled_for is not None:
            task_time = _aware_utc(selected.task_scheduled_for).astimezone(zone)
            mission_minute = task_time.hour * 60 + task_time.minute
        try:
            decision = decide_epoch(
                policy,
                queue,
                minute,
                local_epoch.weekday(),
                sent_day,
                sent_week,
                history.since_last,
                history.engagement_ema,
                history.recent_opens,
                history.recent_delays,
                mission_minute,
                wearable,
                floor_day=(
                    (
                        MIN_RECOMMENDATION_CLASS_PER_DAY
                        if "recommendation" in kinds
                        else 0
                    )
                    + (MIN_REMINDERS_PER_DAY if "reminder" in kinds else 0)
                ),
                floor_week=0,
                exploration_seed=seed,
                reserve_retry=daily,
            )
        except InfeasibleQueueError:
            if not daily:
                raise
            continue
        break
    else:
        _log_exclusions(
            selected, epoch, occurrences, items, (), minute, sent_by_class, slots
        )
        raise InfeasibleQueueError("No safe action for any remaining CS item")
    if len(positions) < len(items):
        _log_exclusions(
            selected, epoch, occurrences, items, positions, minute, sent_by_class, slots
        )
    head = positions[0]
    index, key, content = occurrences[head]
    policy_version = (
        f"{decision.policy_version}-omi-limits-"
        f"{MIN_RECOMMENDATION_CLASS_PER_DAY}-{MAX_RECOMMENDATION_CLASS_PER_DAY}-"
        f"{MIN_REMINDERS_PER_DAY}-{MAX_REMINDERS_PER_DAY}"
    )
    recorded = PolicyDecision(
        user_id=user.id,
        plan_id=selected.id,
        occurrence_index=index,
        decided_at=epoch,
        action=decision.action,
        propensity=decision.propensity,
        q_values=decision.q_values,
        action_probabilities=decision.action_probabilities,
        state=decision.state.tolist(),
        safe_mask=list(decision.safe_mask),
        policy_version=policy_version,
    )
    db.add(recorded)
    db.flush()
    record_next_state(db, recorded)
    if decision.action == 0:
        db.flush()
        return None
    recommendation = db.exec(
        select(Recommendation).where(Recommendation.content_id == content["id"])
    ).first()
    if recommendation is None or recommendation.is_deleted:
        raise ValueError("Selected content has no catalog record")
    mission = db.exec(
        select(Mission).where(Mission.mission_id == content["mission_id"])
    ).first()
    if mission is None or mission.is_deleted:
        raise ValueError("Selected content has no mission record")
    plan = RecommendationPlan(
        user_id=user.id,
        plan_id=selected.id,
        recommendation_id=recommendation.id,
        mission_id=mission.id,
        occurrence_index=index,
        occurrence_key=key,
        content_type=content["type"],
        mission_process_id=content.get("mission_process_id"),
        deadline=deadlines[head],
        policy_version=policy_version,
        scheduled_for=epoch,
    )
    db.add(plan)
    db.flush()
    return plan
