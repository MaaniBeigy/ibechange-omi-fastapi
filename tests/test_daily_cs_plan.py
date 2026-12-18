import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session, select

from app import policy_worker
from app.models.event import Event
from app.models.policy_decision import PolicyDecision
from app.models.recommendation_plan import RecommendationPlan
from app.routers import recommendation_plans as router
from app.schemas.selected_content import SelectedContentCreate
from app.services.artemis_update_service import process_artemis_message
from app.services.recommendation_plan_service import current_queue
from app.services.rl_policy import PolicyArtifact
from tests.test_policy_plans import _confirm_latest_plan, _query, database, epoch


def daily_plan(day, **changes):
    return dict(
        dict(
            plan_id="1842.0",
            mission_id="PM3",
            mission_process_id=864536,
            delivery_date=str(day),
            created_at=f"{day}T01:05:12",
            task_scheduled_for=f"{day}T18:00:00",
            contents=[
                {"id": "PRc12", "type": "recommendation", "push_text_id": "PT07"},
                {"id": "PRh1", "type": "hour_reminder"},
                {
                    "id": "PRd5",
                    "type": "day_reminder",
                    "latest_time": f"{day}T19:00:00",
                },
            ],
        ),
        **changes,
    )


def test_daily_plan_worker_retry_and_replacement(database, epoch, monkeypatch):
    client, engine = database
    uid = str(uuid4())

    def post(payload):
        return client.post("/selected_contents/", json={uid: payload})

    day = epoch.date()
    original = daily_plan(day)
    assert post(original).status_code == 200
    assert (
        post(
            daily_plan(day + timedelta(days=1), plan_id="1843.0", contents=[])
        ).status_code
        == 200
    )
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    assert policy_worker.run_epoch(engine, epoch) == 1
    item = _query(client, epoch, "notification_plans").json()[uid]["contents"][0]
    assert (item["id"], item["push_text_id"], item["mission_process_id"]) == (
        "PRc12",
        "PT07",
        864536,
    )
    assert (
        _query(client, epoch).json()["recommendation_plans"][0]["plans"][0]["plan_id"]
        == "1842.0"
    )
    with Session(engine) as db:
        event = dict(
            user_uuid=uid,
            process_id=42,
            mission_process_id=864536,
            created_at=epoch.isoformat(),
            properties=dict(
                mission_id="PM3",
                content_type="recommendation",
                content_id="PRc12",
                push_text_id="PT07",
            ),
        )
        process_artemis_message({"notification_sent": event}, "confirmed", db)
        decision = db.exec(
            select(PolicyDecision).where(
                PolicyDecision.user_id == uid, PolicyDecision.action == 1
            )
        ).first()
        sent = db.get(Event, decision.outcome_event_id)
        sent.created_at = epoch
        db.add(sent)
        db.commit()
    for minutes in (390, 405, 450, 465):
        assert policy_worker.run_epoch(engine, epoch + timedelta(minutes=minutes)) == 1
        with Session(engine) as db:
            latest = db.exec(
                select(PolicyDecision)
                .where(PolicyDecision.user_id == UUID(uid), PolicyDecision.action == 1)
                .order_by(PolicyDecision.decided_at.desc())
            ).first()
            needs_confirmation = latest.outcome_event_id is None
        if needs_confirmation:
            _confirm_latest_plan(engine, UUID(uid))
    with Session(engine) as db:
        rows = db.exec(
            select(RecommendationPlan).order_by(RecommendationPlan.scheduled_for)
        ).all()
        assert [r.content_type for r in rows] == [
            "recommendation",
            "hour_reminder",
            "day_reminder",
        ]
        assert [r.scheduled_for.hour for r in rows] == [10, 16, 17]
        assert [r.scheduled_for.minute for r in rows] == [0, 45, 45]
        assert rows[-1].scheduled_for < rows[-1].deadline
    cancel = daily_plan(
        day, plan_id="1842.1", created_at=f"{day}T18:05:00", contents=[]
    )
    assert post(cancel).status_code == post(cancel).status_code == 200
    assert post(original).status_code == 200
    assert post(dict(original, plan_id="stale")).status_code == 200
    assert post(dict(cancel, plan_id="collision")).status_code == 409
    assert post(dict(original, contents=[])).status_code == 409
    assert policy_worker.run_epoch(engine, epoch + timedelta(days=2)) == 1
    with Session(engine) as db:
        active = db.exec(
            select(RecommendationPlan).where(RecommendationPlan.is_deleted == False)
        ).all()
        assert {row.content_type for row in active} == {
            "recommendation",
            "hour_reminder",
            "day_reminder",
        }
        decisions = db.exec(select(PolicyDecision)).all()
        assert len(decisions) == 5
        for decision in decisions:
            assert len(decision.q_values) == 2
            assert decision.propensity == decision.action_probabilities[decision.action]
    listed = client.get("/selected_contents/").json()[uid]
    assert {row["plan_id"] for row in listed} == {"1842.0", "1842.1", "1843.0"}


def test_strict_latest_time_and_catalog_contract(database, epoch):
    client, _ = database
    day = epoch.date()
    for path, body in [
        (
            "resources",
            {
                "NRs9": {
                    "missions": ["NM79"],
                    "com_b": "capability",
                    "intervention_types": ["education"],
                }
            },
        ),
        ("recommendations", {"NRc1": {"missions": ["NM79"]}}),
        ("missions", [{"mission_id": "NM79", "weekly_frequency": 7}]),
    ]:
        assert client.post(f"/{path}/", json=body).status_code == 200
    uid = str(uuid4())
    payload = daily_plan(
        day,
        task_scheduled_for=None,
        contents=[{"id": "NRs9", "type": "resource", "latest_time": epoch.isoformat()}],
    )
    assert client.post("/selected_contents/", json={uid: payload}).status_code == 200
    assert _query(client, epoch).status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"mission_process_id": None},
        {"delivery_date": None},
        {"task_scheduled_for": None},
        {"contents": [{"id": "R", "type": "resource", "mission_id": "wrong"}]},
    ],
)
def test_daily_contract_rejects_inconsistent_headers(change):
    with pytest.raises(ValueError):
        SelectedContentCreate.model_validate(daily_plan("2026-10-25", **change))


@pytest.mark.parametrize(
    "day", ["2026-01-15", "2026-03-29", "2026-07-15", "2026-10-25"]
)
def test_cs_timestamps_are_utc_even_at_clock_changes(day, monkeypatch):
    monkeypatch.delenv("POLICY_TIMEZONE", raising=False)
    payload = daily_plan(
        day,
        task_scheduled_for=f"{day}T02:30:00",
        mission_start_time=f"{day}T00:05:00+02:00",
        mission_end_time=f"{day}T22:00:00-01:00",
    )
    plan = SelectedContentCreate.model_validate(payload).model_dump(mode="json")
    assert plan["created_at"] == f"{day}T01:05:12Z"
    assert plan["task_scheduled_for"] == f"{day}T02:30:00Z"
    assert plan["contents"][-1]["latest_time"] == f"{day}T19:00:00Z"
    yesterday = datetime.fromisoformat(day).date() - timedelta(days=1)
    assert plan["mission_start_time"] == f"{yesterday}T22:05:00Z"
    assert plan["mission_end_time"] == f"{day}T23:00:00Z"


def test_daily_queue_switches_at_utc_midnight(database, monkeypatch):
    monkeypatch.delenv("POLICY_TIMEZONE", raising=False)
    client, engine = database
    uid = uuid4()
    midnight = datetime(2026, 10, 26, tzinfo=timezone.utc)
    before = midnight - timedelta(seconds=1)
    for day in (before.date(), midnight.date()):
        payload = daily_plan(day, plan_id=str(day))
        assert (
            client.post("/selected_contents/", json={str(uid): payload}).status_code
            == 200
        )
        # Equivalent offset-qualified retries are the same CS revision.
        payload["task_scheduled_for"] = f"{day}T19:00:00+01:00"
        assert (
            client.post("/selected_contents/", json={str(uid): payload}).status_code
            == 200
        )
    with Session(engine) as db:
        assert current_queue(db, uid, before).delivery_date == before.date()
        assert current_queue(db, uid, midnight).delivery_date == midnight.date()


@pytest.mark.parametrize("month", [1, 7])
def test_quiet_hours_end_at_seven_utc_in_winter_and_summer(
    database, month, monkeypatch
):
    client, engine = database
    uid = str(uuid4())
    awake = datetime(2026, month, 15, 7, tzinfo=timezone.utc)
    payload = daily_plan(awake.date(), contents=[{"id": "R", "type": "recommendation"}])
    assert client.post("/selected_contents/", json={uid: payload}).status_code == 200
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    assert policy_worker.run_epoch(engine, awake - timedelta(minutes=15)) == 1
    assert policy_worker.run_epoch(engine, awake) == 1
    with Session(engine) as db:
        decisions = db.exec(select(PolicyDecision).order_by(PolicyDecision.decided_at))
        assert [row.action for row in decisions] == [0, 1]
        assert db.exec(select(RecommendationPlan)).one().scheduled_for == awake


def test_revised_artemis_events_preserve_feedback_and_mission_status(database):
    from app.models.event import Event
    from app.models.user import MissionContent

    _, engine = database
    uid = str(uuid4())
    payload = dict(
        user_uuid=uid,
        process_id=1,
        mission_process_id=42,
        created_at="2026-11-20T15:00:00Z",
    )
    with Session(engine) as db:
        process_artemis_message(
            {"mission_selected": dict(payload, mission_id="PM3")}, "selected", db
        )
        for event in (
            "notification_rated",
            "notification_saved",
            "notification_unsaved",
            "resource_link_opened",
        ):
            props = dict(
                content_type="resource",
                content_id="R",
                mission_id="PM3",
                push_text_id="PT07",
                route="saved",
            )
            if event == "notification_rated":
                props["rating"] = 2
            event_payload = {event: dict(payload, properties=props)}
            assert process_artemis_message(event_payload, event, db)
            assert not process_artemis_message(event_payload, event, db)
            stored = db.exec(select(Event).where(Event.event_name == event)).one()
            assert stored.characteristics == dict(props, mission_process_id=42)
        process_artemis_message(
            {
                "task_step_done": dict(
                    payload,
                    properties=dict(
                        mission_id="PM3", total_steps=3, finished_at="2026-11-20"
                    ),
                )
            },
            "done",
            db,
        )
        for name, reason in (
            ("mission_changed", "changed"),
            ("mission_not_achieved", "expired"),
        ):
            process_artemis_message(
                {name: dict(payload, mission_id="PM3", end_reason=reason)}, name, db
            )
            assert (
                db.exec(select(Event).where(Event.event_name == name))
                .one()
                .characteristics["end_reason"]
                == reason
            )
        assert db.exec(select(MissionContent)).one().mission_end_time is not None


def test_cronicle_can_load_the_delivery_script_outside_the_omi_checkout(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "scripts/omi_module_live_artemis.py"
    script = shutil.copy(source, tmp_path)
    result = subprocess.run(
        [sys.executable, "-I", script, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--delivery" in result.stdout


@pytest.mark.parametrize(
    "configured, expected",
    [
        (None, "http://cs-rct-cs-api-1:8000"),
        ("http://cs_module:8000/", "http://cs-rct-cs-api-1:8000"),
        ("http://custom.invalid:8000", "http://custom.invalid:8000"),
    ],
)
def test_cronicle_uses_same_cs_for_refresh_and_returned_plans(
    monkeypatch, caplog, configured, expected
):
    import runpy
    from pathlib import Path
    from unittest.mock import Mock

    import requests

    if configured is None:
        monkeypatch.delenv("CS_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("CS_BASE_URL", configured)
    monkeypatch.setenv("OMI_BASE_URL", "http://omi.invalid")
    monkeypatch.setenv("EUT_PRE_BASE_URL", "http://vu.invalid")
    monkeypatch.setattr(sys, "argv", ["omi", "--dag_id", "2"])
    uid = str(uuid4())
    selections = {uid: daily_plan("2026-11-23")}
    get = Mock(
        side_effect=[
            Mock(status_code=200, json=lambda: selections),
            Mock(
                status_code=200,
                headers={},
                json=lambda: {"recommendation_plans": [{"user_id": uid}]},
            ),
            Mock(status_code=200, headers={}, json=lambda: {}),
        ]
    )
    post = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    with caplog.at_level(logging.INFO):
        runpy.run_path(
            str(
                Path(__file__).resolve().parents[1]
                / "scripts/omi_module_live_artemis.py"
            ),
            run_name="__main__",
        )
    assert get.call_args_list[0].args == (expected + "/selected_contents",)
    first, second = post.call_args_list
    assert first.args == ("http://omi.invalid/selected_contents",)
    assert first.kwargs["json"] == selections
    assert second.args == (expected + "/recommendation_plans",)
    assert "Content items by delivery date: {'2026-11-23': 3}" in caplog.text


def test_cronicle_logs_empty_cs_refresh(monkeypatch, caplog):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    monkeypatch.setattr(live, "_cs_get", lambda path: {})
    post = Mock()
    monkeypatch.setattr(live, "_omi_post", post)
    with caplog.at_level(logging.INFO):
        live.post_selected_contents()
    post.assert_not_called()
    assert "CS returned no participant selections" in caplog.messages


def test_delivery_script_retries_same_committed_send(monkeypatch, caplog):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime(2026, 11, 20, 14, 5, tzinfo=timezone.utc)
    monkeypatch.setattr(live, "_delivery_clock", lambda: now)
    item = {"id": "R", "send_timestamp": "2026-11-20T14:15:00", "type": "resource"}
    uid = str(uuid4())

    def read(path, params):
        assert params["start_time"] <= "2026-11-20T14:15:00Z" <= params["end_time"]
        if path == "/notification_plans":
            return {uid: {"contents": [item]}}
        return {"recommendation_plans": [{"user_id": uid}]}

    monkeypatch.setattr(live, "_omi_get", read)
    producer = Mock()
    monkeypatch.setattr(
        "app.services.artemis_producer_service.get_artemis_producer", lambda: producer
    )
    for delay in (0, 1):
        live.set_notification_plans_artemis(now=now + timedelta(minutes=delay))
    first, second = producer.send_message.call_args_list
    assert first.kwargs == second.kwargs and first.kwargs["duplicate_id"]
    assert first.args[1]["notification_plan"]["notifications"] == [item]
    item["send_timestamp"] += "Z"
    live.set_notification_plans_artemis(now=now)
    assert producer.send_message.call_args.kwargs == first.kwargs
    monkeypatch.setattr(live, "EUT_BASE", "http://vu.invalid/")
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(live.requests, "post", post)
    with caplog.at_level(logging.INFO):
        live.deliver_http(now)
    url = "http://vu.invalid/internal/recommendations/"
    assert [entry.args[0] for entry in post.call_args_list] == [
        live.CS_BASE + "/recommendation_plans",
        url,
    ]
    post.assert_called_with(
        url,
        json={uid: {"contents": [dict(item, send_timestamp="2026-11-20T14:15:00Z")]}},
        headers=live.HEADERS_EUT_POST,
        timeout=30,
        allow_redirects=False,
    )
    assert f"EUT POST {url} returned HTTP 200 (notifications=1)" in caplog.messages
    assert uid not in caplog.text


@pytest.mark.parametrize("status", [302, 308, 503])
def test_eut_unsuccessful_post_and_empty_window(monkeypatch, caplog, status):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime.now(timezone.utc)
    monkeypatch.setattr(live, "EUT_BASE", "https://vu.invalid")
    monkeypatch.setattr(
        live, "fetch_recommendation_plans", lambda now: {"recommendation_plans": []}
    )
    monkeypatch.setattr(live, "_omi_get", lambda *args: {})
    post = Mock()
    post.return_value.status_code = status
    monkeypatch.setattr(live.requests, "post", post)
    caplog.set_level(logging.INFO)
    live.deliver_http(now)
    post.assert_not_called()
    assert "No notification plans" in caplog.text

    timestamp = "2026-10-21T14:47:22.063Z"
    monkeypatch.setattr(
        live,
        "_delivery_clock",
        lambda: datetime(2026, 10, 21, 14, 0, tzinfo=timezone.utc),
    )
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda *args: {"user": {"contents": [{"send_timestamp": timestamp}]}},
    )
    with pytest.raises(live.requests.HTTPError, match=f"HTTP {status}"):
        live.deliver_http(now)
    assert post.call_args.args == ("https://vu.invalid/internal/recommendations/",)
    assert post.call_args.kwargs["allow_redirects"] is False
    assert (
        post.call_args.kwargs["json"]["user"]["contents"][0]["send_timestamp"]
        == "2026-10-21T14:47:22Z"
    )
    assert not any(message.startswith("EUT POST") for message in caplog.messages)


@pytest.mark.parametrize(
    "options, expected", [([], "vu"), (["--delivery", "artemis"], "artemis")]
)
def test_delivery_cli_routes_to_one_destination(monkeypatch, options, expected):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    http, broker = Mock(), Mock()
    monkeypatch.setattr(
        sys, "argv", ["omi", "--dag_id", "3", "--delivery-only", *options]
    )
    monkeypatch.setattr(live, "deliver_http", http)
    monkeypatch.setattr(live, "set_notification_plans_artemis", broker)
    live.main()
    assert http.call_count == int(expected == "vu")
    assert broker.call_count == int(expected == "artemis")


def test_revise_precommitted_epoch_replaces_the_successor(database, epoch, monkeypatch):
    from app.models.policy_learning import PolicyTransition
    from app.routers import selected_contents
    from app.services import recommendation_plan_service

    class BeforeSlot(datetime):
        @classmethod
        def now(cls, tz=None):
            return epoch + timedelta(minutes=7)

    monkeypatch.setattr(selected_contents, "datetime", BeforeSlot)
    monkeypatch.setattr(recommendation_plan_service, "datetime", BeforeSlot)
    client, engine = database
    uid = str(uuid4())
    day = epoch.date()
    first = daily_plan(day, contents=[{"id": "A", "type": "resource"}])
    assert client.post("/selected_contents/", json={uid: first}).status_code == 200
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(not mask[0])
    )
    assert _query(client, epoch).status_code == 200
    slot = epoch + timedelta(minutes=15)
    monkeypatch.setattr(router, "_next_epoch", lambda now: slot)
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    assert (
        _query(client, slot).json()["recommendation_plans"][0]["plans"][0]["content_id"]
        == "A"
    )
    revised = daily_plan(
        day,
        plan_id="1842.1",
        created_at=f"{day}T10:05",
        contents=[{"id": "B", "type": "resource"}],
    )
    assert client.post("/selected_contents/", json={uid: revised}).status_code == 200
    response = _query(client, slot, "notification_plans")
    assert [(r["plan_id"], r["id"]) for r in response.json()[uid]["contents"]] == [
        ("1842.1", "B")
    ]
    assert _query(client, slot, "notification_plans").json() == response.json()
    with Session(engine) as db:
        choices = db.exec(
            select(PolicyDecision).where(PolicyDecision.decided_at == slot)
        ).all()
        assert len(choices) == 2
        actual = next(row for row in choices if row.superseded_by is None)
        old = next(row for row in choices if row.superseded_by is not None)
        assert old.superseded_by == actual.plan_id
        link = db.exec(select(PolicyTransition)).one()
        assert link.next_decision_id == actual.id and link.status == "pending"


@pytest.mark.parametrize(
    "recs,rems",
    [(2, 0), (1, 1), (0, 2), (2, 1), (1, 2), (0, 3), (2, 2), (1, 3), (0, 4)],
)
def test_cs_daily_compositions(database, epoch, monkeypatch, recs, rems):
    client, engine = database
    uid = str(uuid4())
    kinds = ["resource", "recommendation"][:recs] + ["day_reminder"] * rems
    contents = [{"id": f"C{i}", "type": kind} for i, kind in enumerate(kinds)]
    payload = daily_plan(epoch.date(), contents=contents)
    assert client.post("/selected_contents/", json={uid: payload}).status_code == 200
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    for index in range(len(contents)):
        slot = epoch + timedelta(hours=index)
        monkeypatch.setattr(router, "_next_epoch", lambda *_: slot)
        response = _query(client, slot, "notification_plans")
        assert response.status_code == 200
        assert [item["id"] for item in response.json()[uid]["contents"]] == [
            contents[index]["id"]
        ]
        _confirm_latest_plan(engine, UUID(uid))
    with Session(engine) as db:
        plans = db.exec(
            select(RecommendationPlan).order_by(RecommendationPlan.scheduled_for)
        ).all()
        assert [plan.content_type for plan in plans] == kinds


@pytest.mark.parametrize(
    "kinds,limit",
    [
        (["resource"] * 3, "class limit"),
        (["resource"] * 2 + ["day_reminder"] * 3, "notification limit"),
    ],
)
def test_dated_plan_reports_overflow(database, epoch, kinds, limit):
    client, engine = database
    uid = str(uuid4())
    payload = daily_plan(
        epoch.date(),
        contents=[{"id": f"C{i}", "type": kind} for i, kind in enumerate(kinds)],
    )
    assert client.post("/selected_contents/", json={uid: payload}).status_code == 200
    assert policy_worker.run_epoch(engine, epoch) == 0
    assert limit in _query(client, epoch).json()["detail"]
    for path, empty in [
        ("recommendation_plans", {"recommendation_plans": []}),
        ("notification_plans", {}),
    ]:
        result = _query(client, epoch, path, skip_infeasible=True)
        assert result.status_code == 200 and result.json() == empty
        assert result.headers["X-OMI-Infeasible-Participants"] == "1"


def test_cronicle_delivers_around_infeasible_daily_plans(
    database, epoch, monkeypatch, caplog
):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    client, engine = database
    first, overflow1, overflow2, last = sorted(str(uuid4()) for _ in range(4))
    reminder = {"id": "D", "type": "day_reminder"}
    resource = {"id": "S", "type": "resource"}
    selections = {
        first: daily_plan(
            epoch.date(),
            contents=[resource],
            mission_start_time="2026-09-28T09:00:00+02:00",
        ),
        overflow1: daily_plan(
            epoch.date(), plan_id="p3", contents=[resource] * 3 + [reminder]
        ),
        overflow2: daily_plan(epoch.date(), plan_id="p4", contents=[reminder] * 5),
        last: daily_plan(epoch.date(), contents=[resource]),
    }
    assert client.post("/selected_contents/", json=selections).status_code == 200
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    monkeypatch.setattr(live, "OMI_BASE", "http://testserver")
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(live, "_delivery_clock", lambda: epoch - timedelta(minutes=5))
    monkeypatch.setattr(
        live,
        "_omi_post",
        lambda path, payload: client.post(
            "/" + path.strip("/"), json=payload
        ).raise_for_status(),
    )
    monkeypatch.setattr(
        live.requests, "get", lambda url, **kw: client.get(url, params=kw["params"])
    )
    post = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr(live.requests, "post", post)
    with caplog.at_level(logging.INFO):
        live.deliver_http(epoch)

    cs, eut = post.call_args_list
    assert {p["user_id"] for p in cs.kwargs["json"]["recommendation_plans"]} == {
        first,
        last,
    }
    assert eut.args == ("http://eut.invalid/internal/recommendations/",)
    assert set(eut.kwargs["json"]) == {first, last}
    notification = eut.kwargs["json"][first]["contents"][0]
    assert notification["send_timestamp"] == "2026-09-28T10:00:00Z"
    assert notification["selection_timestamp"] == "2026-09-28T07:00:00Z"
    assert eut.kwargs["json"][first]["created_at"] == "2026-09-28T01:05:12Z"
    for bucket in cs.kwargs["json"]["recommendation_plans"]:
        assert bucket["plans"][0]["scheduled_for"] == notification["send_timestamp"]
    assert "Skipping infeasible plan p3" in caplog.text
    assert "Skipping infeasible plan p4" in caplog.text
    assert "OMI skipped new decisions for 2" in caplog.text
    assert "HTTP 200 (notifications=2)" in caplog.text
    with Session(engine) as db:
        decisions = db.exec(select(PolicyDecision)).all()
        assert sorted(str(d.user_id) for d in decisions) == [first, last]


@pytest.mark.parametrize(
    "fields",
    [
        {"created_at": "2026-11-20T12:00Z", "contents": []},
        {"contents": [{"id": "A", "type": "resource"}]},
        {"contents": [{"id": "D", "type": "day_reminder", "mission_id": "M"}]},
    ],
)
def test_legacy_request_cannot_drop_daily_constraints(fields):
    with pytest.raises(ValueError):
        SelectedContentCreate.model_validate(dict(plan_id=uuid4(), **fields))


def test_eut_notification_timestamp_has_at_least_60_seconds_lead(monkeypatch):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime(2026, 11, 20, 14, 14, 30, 500000, tzinfo=timezone.utc)
    monkeypatch.setattr(live, "_delivery_clock", lambda: now)
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(
        live, "fetch_recommendation_plans", lambda now: {"recommendation_plans": []}
    )
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda *args: {
            "user": {"contents": [{"send_timestamp": "2026-11-20T14:15:00Z"}]}
        },
    )
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(live.requests, "post", post)
    live.deliver_http(now)
    value = post.call_args.kwargs["json"]["user"]["contents"][0]["send_timestamp"]
    scheduled = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert (scheduled - now).total_seconds() >= 90


def test_eut_buffer_does_not_send_a_plan_after_its_deadline(monkeypatch):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime(2026, 11, 20, 14, 14, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(live, "_delivery_clock", lambda: now)
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(
        live,
        "fetch_recommendation_plans",
        lambda now: {
            "recommendation_plans": [
                {
                    "user_id": "user",
                    "plans": [
                        {
                            "plan_id": "p",
                            "content_id": "R",
                            "mission_process_id": 1,
                            "deadline": "2026-11-20T14:16:00Z",
                        }
                    ],
                }
            ]
        },
    )
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda *args: {
            "user": {
                "contents": [
                    {
                        "plan_id": "p",
                        "id": "R",
                        "mission_process_id": 1,
                        "send_timestamp": "2026-11-20T14:15:00Z",
                    }
                ]
            }
        },
    )
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(live.requests, "post", post)
    live.deliver_http(now)
    assert post.call_count == 1
    assert post.call_args.args[0].endswith("/recommendation_plans")


def test_worker_created_plan_is_recovered_and_submitted_only_once(
    database, epoch, monkeypatch
):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    client, engine = database
    user_id = str(uuid4())
    payload = daily_plan(epoch.date(), contents=[{"id": "R", "type": "recommendation"}])
    assert (
        client.post("/selected_contents/", json={user_id: payload}).status_code == 200
    )
    monkeypatch.setattr(
        PolicyArtifact, "greedy_action", lambda self, values, mask: int(mask[1])
    )
    assert policy_worker.run_epoch(engine, epoch) == 1
    poll_time = epoch + timedelta(minutes=10)
    monkeypatch.setattr(router, "_next_epoch", lambda *_: epoch + timedelta(hours=2))
    monkeypatch.setattr(live, "_delivery_clock", lambda: poll_time)
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda path, params: client.get(path + "/", params=params).json(),
    )

    def record(path, payload):
        response = client.post("/" + path.strip("/"), json=payload)
        assert response.status_code == 200

    monkeypatch.setattr(live, "_omi_post", record)
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(live.requests, "post", post)
    live.deliver_http(poll_time)
    eut_posts = [
        call
        for call in post.call_args_list
        if call.args[0].endswith("/internal/recommendations/")
    ]
    assert len(eut_posts) == 1
    item = eut_posts[0].kwargs["json"][user_id]["contents"][0]
    assert item["id"] == "R" and "attempt_id" not in item
    with Session(engine) as db:
        plan = db.exec(select(RecommendationPlan)).one()
        assert plan.submitted_at is not None
        assert plan.submitted_for.replace(
            tzinfo=timezone.utc
        ) == datetime.fromisoformat(item["send_timestamp"].replace("Z", "+00:00"))
    live.deliver_http(poll_time)
    assert (
        len(
            [
                call
                for call in post.call_args_list
                if call.args[0].endswith("/internal/recommendations/")
            ]
        )
        == 1
    )


def test_eut_rejects_unmatched_attempt_before_sending(monkeypatch):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime(2026, 11, 20, 14, 14, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(live, "_delivery_clock", lambda: now)
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(
        live, "fetch_recommendation_plans", lambda now: {"recommendation_plans": []}
    )
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda *args: {
            "user": {
                "contents": [
                    {
                        "attempt_id": str(uuid4()),
                        "plan_id": "p",
                        "id": "R",
                        "send_timestamp": "2026-11-20T14:15:00Z",
                    }
                ]
            }
        },
    )
    post = Mock()
    monkeypatch.setattr(live.requests, "post", post)
    live.deliver_http(now)
    post.assert_not_called()


def test_eut_does_not_submit_after_confirmation_interval(monkeypatch):
    from unittest.mock import Mock

    from scripts import omi_module_live_artemis as live

    now = datetime(2026, 11, 20, 14, 14, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(live, "_delivery_clock", lambda: now)
    monkeypatch.setattr(live, "EUT_BASE", "http://eut.invalid")
    monkeypatch.setattr(
        live, "fetch_recommendation_plans", lambda now: {"recommendation_plans": []}
    )
    monkeypatch.setattr(
        live,
        "_omi_get",
        lambda *args: {
            "user": {"contents": [{"send_timestamp": "2026-11-20T14:00:00Z"}]}
        },
    )
    post = Mock()
    monkeypatch.setattr(live.requests, "post", post)
    live.deliver_http(now)
    post.assert_not_called()
