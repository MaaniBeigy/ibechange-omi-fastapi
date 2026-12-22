"""Wearable broker delivery must be validated and committed atomically."""

import json
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlmodel import Session, select

from app import artemis_consumer
from app.models.artemis import ArtemisFailure, ArtemisInbox
from app.models.event import Event
from app.services import artemis_wearable_service as service
from tests.test_artemis_updates import database


def physical(user_id):
    return {
        "dataid": str(uuid4()),
        "userid": str(user_id),
        "pillar_id": "physical_activity",
        "day": "2026-12-08",
        "starttime": None,
        "endtime": None,
        "analysiscompletedtime": "2026-12-09T08:00:00+00:00",
        "data": {
            "singleindicator": {
                "vars": [{"name": "steps", "type": "int", "unit": ""}],
                "rows": [[9670]],
            },
            "multipleindicator": {"vars": [], "rows": []},
        },
    }


def test_raw_physical_message_persists_once_and_keeps_source(database):
    user_id = uuid4()
    document = physical(user_id)
    with Session(database) as db:
        assert service.process_wearable_message(json.dumps(document), "wearable-1", db)
        assert not service.process_wearable_message(document, "wearable-1", db)
        assert service.process_wearable_message(document, "wearable-2", db)
        rows = db.exec(select(Event)).all()
        assert len(rows) == 1
        assert rows[0].event_name == "physical_activity_summary"
        assert rows[0].event_start_time == datetime(2026, 12, 8)
        assert rows[0].characteristics["steps"] == 9670
        assert (
            rows[0].characteristics["wearable_source"]["dataid"] == document["dataid"]
        )
        assert len(db.exec(select(ArtemisInbox)).all()) == 2
        document["dataid"] = str(uuid4())
        with pytest.raises(ValueError, match="different body"):
            service.process_wearable_message(document, "wearable-1", db)


def test_raw_sleep_message_is_ingested(database):
    document = json.loads(
        (Path(__file__).parent / "fixtures/rct_emotional_wellbeing.json").read_text()
    )
    document["userid"] = str(uuid4())
    with Session(database) as db:
        assert service.process_wearable_message(document, "sleep-1", db)
        event = db.exec(select(Event)).one()
        assert event.event_name == "sleep_summary"
        assert event.characteristics["sleep_efficiency_thryve"] == 94.0
        assert db.get(ArtemisInbox, "sleep-1").event_name == "emotional_wellbeing"


def test_ingestion_failure_rolls_back_inbox_and_events(database, monkeypatch):
    document = physical(uuid4())

    def fail(payload, db):
        raise RuntimeError("database failure")

    monkeypatch.setattr(service, "store_physical_activity", fail)
    with Session(database) as db:
        with pytest.raises(RuntimeError, match="database failure"):
            service.process_wearable_message(document, "failed-1", db)
        assert db.get(ArtemisInbox, "failed-1") is None
        assert not db.exec(select(Event)).all()


def test_wearable_listener_acknowledges_after_commit(database, monkeypatch):
    user_id = uuid4()
    doc = physical(user_id)

    class Broker:
        def __init__(self):
            self.acks = []

        def ack(self, **kwargs):
            with Session(database) as db:
                assert db.get(ArtemisInbox, "msg-1") is not None
                assert len(db.exec(select(Event)).all()) == 1
            self.acks.append(kwargs)

    broker = Broker()
    stopped = threading.Event()
    monkeypatch.setattr(artemis_consumer, "_session", lambda: Session(database))
    listener = artemis_consumer.UpdateListener(broker, stopped, wearable=True)
    listener.on_message(
        SimpleNamespace(
            headers={"message-id": "msg-1", "ack": "ack-1"}, body=json.dumps(doc)
        )
    )
    assert broker.acks == [{"id": "ack-1", "subscription": "omi-wearables"}]
    assert not stopped.is_set()


def test_rejected_wearable_is_recorded_and_not_acknowledged(database, monkeypatch):
    class Broker:
        def __init__(self):
            self.acks = []

        def ack(self, **kwargs):
            self.acks.append(kwargs)

    document = physical("utente_trial")
    broker = Broker()
    stopped = threading.Event()
    monkeypatch.setattr(artemis_consumer, "_session", lambda: Session(database))
    listener = artemis_consumer.UpdateListener(broker, stopped, wearable=True)
    listener.on_message(
        SimpleNamespace(headers={"message-id": "bad-1"}, body=json.dumps(document))
    )
    assert stopped.is_set() and not broker.acks
    with Session(database) as db:
        assert db.get(ArtemisFailure, "bad-1") is not None
        assert db.get(ArtemisInbox, "bad-1") is None
        assert not db.exec(select(Event)).all()


def test_queue_subscription_wearable(monkeypatch):
    stopped = threading.Event()
    seen = []

    class Connection:
        def set_listener(self, name, listener):
            seen.append((name, listener.wearable))

        def connect(self, user, password, wait):
            pass

        def subscribe(self, **kwargs):
            seen.append(kwargs)
            stopped.set()

        def is_connected(self):
            return True

        def disconnect(self):
            pass

    monkeypatch.setattr(artemis_consumer, "_connection", lambda *_: Connection())
    artemis_consumer.run_consumer(
        "int.ibechange.wearable_aggregation", stopped, wearable=True
    )
    assert seen == [
        ("omi-wearables", True),
        {
            "destination": "/queue/int.ibechange.wearable_aggregation",
            "id": "omi-wearables",
            "ack": "client-individual",
        },
    ]


@pytest.mark.parametrize(
    "kind",
    [
        "bad_json",
        "not_object",
        "bad_pillar",
        "bad_user",
        "bad_row",
        "bad_times",
        "missing_id",
    ],
)
def test_invalid_wearable_input_is_not_committed(database, kind):
    document = physical(uuid4())
    message_id = "bad-input"
    if kind == "bad_json":
        document = "{"
    elif kind == "not_object":
        document = []
    elif kind == "bad_pillar":
        document["pillar_id"] = "other"
    elif kind == "bad_user":
        document["userid"] = "utente_trial"
    elif kind == "bad_row":
        document["data"]["singleindicator"]["rows"] = [[1, 2]]
    elif kind == "bad_times":
        document["day"] = None
    elif kind == "missing_id":
        message_id = ""
    with Session(database) as db:
        with pytest.raises((ValueError, json.JSONDecodeError)):
            service.process_wearable_message(document, message_id, db)
        assert not db.exec(select(ArtemisInbox)).all()
        assert not db.exec(select(Event)).all()


def test_sleep_with_missing_timestamps_is_rejected(database):
    document = json.loads(
        (Path(__file__).parent / "fixtures/rct_emotional_wellbeing.json").read_text()
    )
    document["userid"] = str(uuid4())
    values = document["data"]["singleindicator"]
    names = [item["name"] for item in values["vars"]]
    values["rows"][0][names.index("bedtime_start")] = None
    values["rows"][0][names.index("bedtime_end")] = None
    with Session(database) as db:
        # With thryve unix_ms present, the record is accepted cleanly.
        assert service.process_wearable_message(document, "sleep-thryve", db)
        event = db.exec(select(Event)).one()
        assert event.event_start_time == datetime(2026, 6, 11, 22, 26, 31)
        assert event.event_end_time == datetime(2026, 6, 12, 5, 37, 26)

        # With bedtime and thryve unix_ms null, day envelope bounds are used.
        values["rows"][0][names.index("sleep_start_time_thryve")] = None
        values["rows"][0][names.index("sleep_end_time_thryve")] = None
        assert service.process_wearable_message(document, "sleep-day", db)
        assert len(db.exec(select(Event)).all()) == 2

        # With all timestamp sources removed, the sleep message is rejected.
        document["day"] = None
        with pytest.raises(ValueError, match="bedtime_start"):
            service.process_wearable_message(document, "bad-sleep", db)
        assert db.get(ArtemisInbox, "bad-sleep") is None

        # Invalid envelope or row timestamps are also rejected cleanly.
        bad_env = json.loads(json.dumps(document))
        bad_env["starttime"] = "bad-ts"
        bad_env["endtime"] = "2026-06-12T08:00:00Z"
        with pytest.raises(ValueError, match="Invalid wearable event timestamps"):
            service.process_wearable_message(bad_env, "bad-sleep-env", db)

        bad_row = json.loads(json.dumps(document))
        bad_row["data"]["singleindicator"]["rows"][0][
            names.index("bedtime_start")
        ] = "bad-ts"
        bad_row["data"]["singleindicator"]["rows"][0][
            names.index("bedtime_end")
        ] = "2026-06-12T08:00:00Z"
        with pytest.raises(ValueError, match="Invalid wearable event timestamps"):
            service.process_wearable_message(bad_row, "bad-sleep-row", db)


def test_updated_2026_12_wearable_fixtures_ingest_via_artemis(database):
    user_id = str(uuid4())
    physical_doc = json.loads(
        (Path(__file__).parent / "fixtures/rct_physical_activity.json").read_text()
    )
    physical_doc["userid"] = user_id
    sleep_doc = json.loads(
        (
            Path(__file__).parent / "fixtures/rct_emotional_wellbeing_2026_12.json"
        ).read_text()
    )
    sleep_doc["userid"] = user_id
    with Session(database) as db:
        assert service.process_wearable_message(physical_doc, "pa-2026-12", db)
        assert service.process_wearable_message(sleep_doc, "ew-2026-12", db)
        events = db.exec(
            select(Event).order_by(Event.event_name, Event.event_start_time)
        ).all()
        assert [event.event_name for event in events] == [
            "low_intensity_physical_activity",
            "low_intensity_physical_activity",
            "physical_activity_summary",
            "sleep_summary",
        ]
        assert events[0].event_start_time == datetime(2026, 12, 4, 6, 33)
        assert events[0].characteristics["median MET"] == 1.9
        assert events[0].characteristics["low met minutes"] == 127.2
        assert events[2].characteristics["steps"] == 2448
        assert events[3].characteristics["sleep_efficiency_thryve"] == 58.0

        bad_physical = json.loads(json.dumps(physical_doc))
        bad_physical["data"]["multipleindicator"]["rows"][0][0] = "not-a-time"
        with pytest.raises(ValueError, match="Invalid wearable event timestamps"):
            service.process_wearable_message(bad_physical, "pa-bad-bout", db)
        assert db.get(ArtemisInbox, "pa-bad-bout") is None


def test_wearable_main_uses_configured_shared_queue(monkeypatch):
    import sys

    calls = []
    monkeypatch.setattr(artemis_consumer, "load_dotenv", lambda: None)
    monkeypatch.setattr(artemis_consumer.signal, "signal", lambda *args: None)
    monkeypatch.setenv("ARTEMIS_WEARABLE_QUEUE", "int.ibechange.wearable_aggregation")
    monkeypatch.setattr(
        artemis_consumer,
        "run_consumer",
        lambda queue, stopped, **kwargs: calls.append((queue, kwargs)),
    )
    monkeypatch.setattr(sys, "argv", ["consumer", "--wearable"])
    artemis_consumer.main()
    assert calls == [("int.ibechange.wearable_aggregation", {"wearable": True})]


def test_legacy_invalid_user_uuid_is_rejected(database):
    document = physical(uuid4())
    document.pop("userid")
    document["user_uuid"] = "not-a-uuid"
    with Session(database) as db:
        with pytest.raises(ValueError, match="OMI user UUID"):
            service.process_wearable_message(document, "bad-legacy", db)
        assert db.get(ArtemisInbox, "bad-legacy") is None


def test_sleep_can_omit_empty_multiple_indicators(database):
    document = json.loads(
        (Path(__file__).parent / "fixtures/rct_emotional_wellbeing.json").read_text()
    )
    document["userid"] = str(uuid4())
    document["data"].pop("multipleindicators")
    with Session(database) as db:
        assert service.process_wearable_message(document, "sleep-single", db)
        assert db.exec(select(Event)).one().event_name == "sleep_summary"


def test_concurrent_redelivery_commits_only_once(database, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    document = physical(uuid4())
    barrier = threading.Barrier(2)
    original_lock = service.lock_user

    def synchronized_lock(db, user_id):
        barrier.wait(timeout=10)
        original_lock(db, user_id)

    monkeypatch.setattr(service, "lock_user", synchronized_lock)

    def deliver(_):
        with Session(database) as db:
            return service.process_wearable_message(document, "simultaneous", db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(deliver, range(2)))
    assert sorted(results) == [False, True]
    with Session(database) as db:
        assert len(db.exec(select(ArtemisInbox)).all()) == 1
        assert len(db.exec(select(Event)).all()) == 1


def test_unrelated_integrity_error_does_not_ack_or_create_inbox(database, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    def fail(payload, db):
        raise IntegrityError("insert", {}, Exception("constraint failed"))

    monkeypatch.setattr(service, "store_physical_activity", fail)
    with Session(database) as db:
        with pytest.raises(IntegrityError):
            service.process_wearable_message(physical(uuid4()), "integrity-error", db)
        assert db.get(ArtemisInbox, "integrity-error") is None
