"""Regression cases for partially schedulable CS queues and in-flight revisions."""

from datetime import datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, select

from app import policy_worker
from app.models.event import Event
from app.models.policy_decision import PolicyDecision
from app.models.recommendation_plan import RecommendationPlan
from app.routers import recommendation_plans as router
from app.routers import selected_contents
from app.services import recommendation_plan_service as planner
from app.services.artemis_update_service import _link_sent_decision
from app.services.rl_policy import PolicyArtifact, state_fields
from tests.test_daily_cs_plan import daily_plan
from tests.test_policy_plans import _confirm_latest_plan, _query, database, epoch


def post_plan(client, uid, epoch, kinds, **changes):
    contents = [{"id": f"C{i}", "type": kind} for i, kind in enumerate(kinds)]
    payload = daily_plan(epoch.date(), contents=contents, **changes)
    response = client.post("/selected_contents/", json={uid: payload})
    assert response.status_code == 200


def set_clock(monkeypatch, now):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(planner, "datetime", Clock)
    monkeypatch.setattr(selected_contents, "datetime", Clock)


def prefer_send(monkeypatch):
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )


def test_failed_last_slot_keeps_feasible_items_and_original_indices(
    database, epoch, monkeypatch, caplog
):
    client, engine = database
    uid = str(uuid4())
    post_plan(
        client,
        uid,
        epoch,
        ["recommendation", "day_reminder", "hour_reminder"],
        task_scheduled_for=epoch.replace(hour=14).isoformat(),
    )
    prefer_send(monkeypatch)
    first = epoch.replace(hour=11, minute=45)
    assert policy_worker.run_epoch(engine, first) == 1
    retry = epoch.replace(hour=12)
    assert policy_worker.run_epoch(engine, retry) == 1
    with Session(engine) as db:
        plans = db.exec(
            select(RecommendationPlan).order_by(RecommendationPlan.scheduled_for)
        ).all()
        assert [p.occurrence_index for p in plans] == [0, 0]
        assert plans[0].occurrence_key == plans[1].occurrence_key
        decision = db.exec(
            select(PolicyDecision).where(PolicyDecision.decided_at == retry)
        ).one()
        fields = state_fields(False)
        assert decision.state[fields.index("queue_1_recommendation")] == 1
        assert decision.state[fields.index("queue_2_reminder")] == 1
        assert decision.state[fields.index("queue_3_reminder")] == 0
    assert "1842.0" in caplog.text and "C2" in caplog.text and "spacing" in caplog.text
    _confirm_latest_plan(engine, UUID(uid))
    assert policy_worker.run_epoch(engine, retry + timedelta(hours=1)) == 1
    with Session(engine) as db:
        last = db.exec(
            select(RecommendationPlan).order_by(RecommendationPlan.scheduled_for.desc())
        ).first()
        assert last.occurrence_index == 1
        assert last.scheduled_for < last.deadline


@pytest.mark.parametrize(
    "kinds,task_hour,expected",
    [
        (["day_reminder", "hour_reminder", "resource"], 10, 2),
        (["recommendation", "day_reminder", "hour_reminder"], 7, 0),
        (["day_reminder", "day_reminder", "resource"], 11, 0),
    ],
)
def test_expired_or_unplaceable_items_do_not_block_other_content(
    database, epoch, monkeypatch, caplog, kinds, task_hour, expected
):
    client, engine = database
    uid = str(uuid4())
    post_plan(
        client,
        uid,
        epoch,
        kinds,
        task_scheduled_for=epoch.replace(hour=task_hour).isoformat(),
    )
    prefer_send(monkeypatch)
    response = _query(client, epoch, "notification_plans", skip_infeasible=True)
    assert "X-OMI-Infeasible-Participants" not in response.headers
    assert response.json()[uid]["contents"][0]["id"] == f"C{expected}"
    with Session(engine) as db:
        assert db.exec(select(PolicyDecision)).one().occurrence_index == expected
        assert db.exec(select(RecommendationPlan)).one().occurrence_index == expected
    assert "1842.0" in caplog.text


def test_buffer_preserves_one_retry_but_never_relaxes_quiet_hours(
    database, epoch, monkeypatch
):
    client, engine = database
    uid = str(uuid4())
    post_plan(client, uid, epoch, ["day_reminder", "resource"], task_scheduled_for=None)
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(not mask[0])
    )
    for hour, minute in [(20, 15), (20, 30), (20, 45), (21, 0), (21, 30), (21, 45)]:
        assert (
            policy_worker.run_epoch(engine, epoch.replace(hour=hour, minute=minute))
            == 1
        )
    assert policy_worker.run_epoch(engine, epoch.replace(hour=22)) == 0
    with Session(engine) as db:
        rows = db.exec(select(PolicyDecision).order_by(PolicyDecision.decided_at)).all()
        assert [r.action for r in rows] == [0, 1, 1, 0, 1, 1]
        assert rows[1].safe_mask == [False, True]
        assert rows[1].propensity == 1
        assert rows[3].state[state_fields(False).index("queue_2_recommendation")] == 0


def test_pre_epoch_poll_uses_realized_send_to_measure_spacing(
    database, epoch, monkeypatch
):
    client, engine = database
    uid = str(uuid4())
    prefer_send(monkeypatch)
    post_plan(client, uid, epoch, ["resource", "day_reminder"])
    assert policy_worker.run_epoch(engine, epoch) == 1
    _confirm_latest_plan(engine, UUID(uid))
    slot = epoch + timedelta(hours=1)
    set_clock(monkeypatch, slot - timedelta(minutes=5, microseconds=3))
    monkeypatch.setattr(router, "_next_epoch", lambda *_: slot)
    assert (
        _query(client, slot, "notification_plans").json()[uid]["contents"][0]["id"]
        == "C1"
    )


@pytest.mark.parametrize("submitted", [False, True])
def test_revision_reserves_inflight_attempt_without_republishing(
    database, epoch, monkeypatch, submitted
):
    client, engine = database
    uid = str(uuid4())
    prefer_send(monkeypatch)
    post_plan(client, uid, epoch, ["resource"])
    before = epoch - timedelta(minutes=5)
    set_clock(monkeypatch, before)
    attempt = _query(client, epoch, "notification_plans").json()[uid]["contents"][0]
    if submitted:
        assert (
            client.post(
                "/notification_plans/submitted", json={"attempts": [attempt]}
            ).status_code
            == 200
        )
    else:
        set_clock(monkeypatch, epoch + timedelta(minutes=3))
    post_plan(
        client,
        uid,
        epoch,
        ["resource", "day_reminder"],
        plan_id="1842.1",
        created_at=epoch.isoformat(),
    )
    if submitted:
        # A second CS revision can arrive before an accepted future send.
        post_plan(
            client,
            uid,
            epoch,
            ["resource", "recommendation"],
            plan_id="1842.2",
            created_at=(epoch + timedelta(seconds=1)).isoformat(),
        )
    next_slot = epoch + timedelta(minutes=15)
    monkeypatch.setattr(router, "_next_epoch", lambda *_: next_slot)
    set_clock(monkeypatch, epoch + timedelta(minutes=10))
    assert (
        _query(
            client, next_slot, "notification_plans", dispatch_pending_only=True
        ).json()
        == {}
    )
    assert (
        _query(client, epoch, "notification_plans", dispatch_pending_only=True).json()
        == {}
    )
    with Session(engine) as db:
        assert len(db.exec(select(RecommendationPlan)).all()) == 1
    if submitted:
        with Session(engine) as db:
            sent = Event(
                user_id=UUID(uid),
                event_name="notification_sent",
                event_start_time=epoch.replace(tzinfo=None),
                created_at=epoch + timedelta(minutes=11),
                characteristics=dict(
                    content_id="C0",
                    content_type="resource",
                    mission_id="PM3",
                    mission_process_id=864536,
                ),
            )
            db.add(sent)
            db.flush()
            _link_sent_decision(db, sent)
            db.commit()
            original = db.exec(select(PolicyDecision)).one()
            assert original.superseded_by is None
            assert original.outcome_event_id == sent.id
    set_clock(monkeypatch, next_slot)
    assert policy_worker.run_epoch(engine, next_slot) == 1
    with Session(engine) as db:
        plans = db.exec(select(RecommendationPlan)).all()
        assert len(plans) == (1 if submitted else 2)
        assert all(p.occurrence_index == 0 for p in plans)


@pytest.mark.parametrize(
    "prior_types,expected,reason",
    [
        (["resource", "recommendation"], 1, "content class limit"),
        (["reminder"] * 3, 0, "daily or weekly notification limit"),
        (["reminder"] * 4, None, "daily or weekly notification limit"),
    ],
)
def test_independent_sends_reduce_available_capacity(
    database, epoch, monkeypatch, caplog, prior_types, expected, reason
):
    client, engine = database
    uid = str(uuid4())
    post_plan(client, uid, epoch, ["recommendation", "day_reminder"])
    prefer_send(monkeypatch)
    with Session(engine) as db:
        for index, kind in enumerate(prior_types):
            when = epoch - timedelta(hours=index + 1)
            db.add(
                Event(
                    user_id=UUID(uid),
                    event_name="notification_sent",
                    event_start_time=when.replace(tzinfo=None),
                    created_at=when,
                    characteristics={
                        "content_id": f"external-{index}",
                        "content_type": kind,
                    },
                )
            )
        db.commit()
    response = _query(client, epoch, "notification_plans", skip_infeasible=True)
    assert reason in caplog.text
    if expected is None:
        assert response.json() == {}
        assert response.headers["X-OMI-Infeasible-Participants"] == "1"
    else:
        assert response.json()[uid]["contents"][0]["id"] == f"C{expected}"


def test_recovery_keeps_noncontiguous_items_and_uses_selected_deadline(
    database, epoch, monkeypatch
):
    client, engine = database
    uid = str(uuid4())
    prefer_send(monkeypatch)
    payload = daily_plan(
        epoch.date(),
        contents=[
            {"id": "expired", "type": "resource", "latest_time": epoch.isoformat()},
            {"id": "D", "type": "day_reminder"},
            {
                "id": "expired2",
                "type": "day_reminder",
                "latest_time": epoch.isoformat(),
            },
            {"id": "S", "type": "resource"},
        ],
    )
    assert client.post("/selected_contents/", json={uid: payload}).status_code == 200
    plans = _query(client, epoch).json()["recommendation_plans"][0]["plans"]
    assert plans[0]["occurrence_index"] == 1 and plans[0]["content_id"] == "D"
    assert plans[0]["deadline"] == "2026-09-28T18:00:00Z"
    _confirm_latest_plan(engine, UUID(uid))
    slot = epoch + timedelta(hours=1)
    monkeypatch.setattr(router, "_next_epoch", lambda *_: slot)
    next_plan = _query(client, slot).json()["recommendation_plans"][0]["plans"][0]
    assert next_plan["occurrence_index"] == 3 and next_plan["content_id"] == "S"


def test_recovered_send_still_requires_full_realized_blackout(
    database, epoch, monkeypatch
):
    client, engine = database
    uid = str(uuid4())
    post_plan(
        client,
        uid,
        epoch,
        ["day_reminder", "resource"],
        task_scheduled_for=epoch.isoformat(),
    )
    prefer_send(monkeypatch)
    when = epoch - timedelta(minutes=59, seconds=59)
    with Session(engine) as db:
        db.add(
            Event(
                user_id=UUID(uid),
                event_name="notification_sent",
                event_start_time=when.replace(tzinfo=None),
                created_at=when,
                characteristics={"content_id": "other", "content_type": "reminder"},
            )
        )
        db.commit()
    set_clock(monkeypatch, epoch - timedelta(minutes=5))
    assert _query(client, epoch, "notification_plans").json() == {}
    with Session(engine) as db:
        assert db.exec(select(PolicyDecision)).one().safe_mask == [True, False]
    slot = epoch + timedelta(minutes=15)
    set_clock(monkeypatch, slot)
    assert policy_worker.run_epoch(engine, slot) == 1
    with Session(engine) as db:
        assert db.exec(select(RecommendationPlan)).one().occurrence_index == 1
