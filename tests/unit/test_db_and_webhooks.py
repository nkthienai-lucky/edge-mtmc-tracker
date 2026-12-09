"""Unit tests for central/db.py (WarmDatabase) and central/webhooks.py (WebhookDispatcher)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from analytics.state_machine import AlertRecord
from central.db import WarmDatabase
from central.webhooks import WebhookDispatcher
from common.errors import AppError, ErrorCode
from common.logging import get_logger
from common.schemas import AlertItem, ZoneROISchema


def _make_alert_item(
    alert_id: str = "alt_001",
    *,
    global_id: str = "C01:1",
    cam_id: str = "C01",
    rule_type: str = "INTRUSION",
    state: str = "CONFIRMED",
    triggered_ts_ms: int = 1000,
    confirmed_ts_ms: int = 2500,
    dwell_sec: float | None = 1.5,
) -> AlertItem:
    return AlertItem(
        alert_id=alert_id,
        rule_type=rule_type,  # type: ignore[arg-type]
        severity="high",
        global_id=global_id,
        cam_id=cam_id,
        zone_id="zone_restricted_1",
        state=state,  # type: ignore[arg-type]
        triggered_ts_ms=triggered_ts_ms,
        confirmed_ts_ms=confirmed_ts_ms,
        dwell_sec=dwell_sec,
        evidence_meta={"cls_name": "person", "dwell_sec": dwell_sec},
    )


def test_warm_db_memory_and_wal_file_creation(tmp_path: Path) -> None:
    mem_db = WarmDatabase(":memory:")
    try:
        fk_mode = mem_db._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_mode == 1
    finally:
        mem_db.close()

    file_path = tmp_path / "sub" / "central.db"
    assert not file_path.parent.exists()
    file_db = WarmDatabase(file_path)
    try:
        assert file_path.exists()
        journal_mode = file_db._conn.execute("PRAGMA journal_mode;").fetchone()[0]
        fk_mode = file_db._conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
        assert fk_mode == 1
    finally:
        file_db.close()


def test_warm_db_merge_global_track_atomic_and_rebound_aliases() -> None:
    db = WarmDatabase(":memory:")
    try:
        db.upsert_global_track(
            {
                "global_id": "C01:1",
                "cls_name": "car",
                "first_seen_ms": 1000,
                "last_seen_ms": 2000,
                "last_cam_id": "C01",
                "attributes": {"color": "blue"},
                "status": "active",
            }
        )
        db.upsert_local_tracklet(
            {
                "tracklet_uid": "C01:1:1000",
                "cam_id": "C01",
                "local_id": 1,
                "global_id": "C01:1",
                "cls_name": "car",
                "start_ts_ms": 1000,
                "end_ts_ms": 2000,
                "keyframe_count": 2,
                "best_quality_score": 0.9,
                "status": "active",
            }
        )
        db.insert_alert(_make_alert_item("alt_merge_1", global_id="C01:1", cam_id="C01"))

        db.merge_global_track(
            "C01:1",
            {
                "global_id": "G000001",
                "cls_name": "car",
                "first_seen_ms": 1000,
                "last_seen_ms": 2500,
                "last_cam_id": "C02",
                "attributes": {"color": "blue"},
                "status": "active",
            },
            ["C01:1:1000"],
        )

        # old_gid deleted, new_gid present, zero cascade-deleted tracklets/alerts
        old_row = db._conn.execute(
            "SELECT * FROM global_tracks WHERE global_id = ?", ("C01:1",)
        ).fetchone()
        new_row = db._conn.execute(
            "SELECT * FROM global_tracks WHERE global_id = ?", ("G000001",)
        ).fetchone()
        assert old_row is None
        assert new_row is not None

        tracklets = db._conn.execute(
            "SELECT * FROM local_tracklets WHERE tracklet_uid = ?", ("C01:1:1000",)
        ).fetchall()
        assert len(tracklets) == 1
        assert tracklets[0]["global_id"] == "G000001"

        alert = db.get_alert("alt_merge_1")
        assert alert is not None
        assert alert.global_id == "G000001"

        # Delayed pre-merge upsert for "C01:1" resolves via rebound_aliases without zombie row
        assert db.rebound_aliases.get("C01:1") == "G000001"
        resolved = db.upsert_global_track(
            "C01:1",
            cls_name="car",
            first_seen_ms=1000,
            last_seen_ms=2100,
            last_cam_id="C01",
            status="active",
        )
        assert resolved == "G000001"
        zombie = db._conn.execute(
            "SELECT * FROM global_tracks WHERE global_id = ?", ("C01:1",)
        ).fetchone()
        assert zombie is None

        # Chained merge G000001 -> G000002 collapses alias chain cleanly
        db.merge_global_track(
            "G000001",
            {
                "global_id": "G000002",
                "cls_name": "car",
                "first_seen_ms": 1000,
                "last_seen_ms": 3000,
                "last_cam_id": "C03",
                "status": "active",
            },
        )
        assert db.resolve_global_id("C01:1") == "G000002"
        assert db.get_alert("alt_merge_1").global_id == "G000002"  # type: ignore[union-attr]
    finally:
        db.close()


def test_warm_db_monotonicity_guards() -> None:
    db = WarmDatabase(":memory:")
    try:
        db.upsert_global_track(
            global_id="G000010",
            cls_name="person",
            first_seen_ms=1000,
            last_seen_ms=5000,
            last_cam_id="C01",
            status="closed",
        )
        db.upsert_local_tracklet(
            tracklet_uid="C01:5:1000",
            cam_id="C01",
            local_id=5,
            global_id="G000010",
            cls_name="person",
            start_ts_ms=1000,
            end_ts_ms=5000,
            keyframe_count=3,
            best_quality_score=0.85,
            status="closed",
        )

        # Older or equal end_ts_ms with status="active" must NOT revert "closed"
        for stale_ts in (4000, 5000):
            db.upsert_local_tracklet(
                tracklet_uid="C01:5:1000",
                cam_id="C01",
                local_id=5,
                global_id="G000010",
                cls_name="person",
                start_ts_ms=1000,
                end_ts_ms=stale_ts,
                keyframe_count=1,
                best_quality_score=0.5,
                status="active",
            )
            db.upsert_global_track(
                global_id="G000010",
                cls_name="person",
                first_seen_ms=1200,
                last_seen_ms=stale_ts,
                last_cam_id="C01",
                status="active",
            )

        lt_row = db._conn.execute(
            "SELECT status, end_ts_ms, keyframe_count, best_quality_score FROM local_tracklets WHERE tracklet_uid = ?",
            ("C01:5:1000",),
        ).fetchone()
        assert lt_row["status"] == "closed"
        assert lt_row["end_ts_ms"] == 5000
        assert lt_row["keyframe_count"] == 3
        assert lt_row["best_quality_score"] == pytest.approx(0.85)

        gt_row = db._conn.execute(
            "SELECT status, first_seen_ms, last_seen_ms FROM global_tracks WHERE global_id = ?",
            ("G000010",),
        ).fetchone()
        assert gt_row["status"] == "closed"
        assert gt_row["first_seen_ms"] == 1000
        assert gt_row["last_seen_ms"] == 5000
    finally:
        db.close()


def test_warm_db_camera_rois_preserves_empty_override_vs_never_configured() -> None:
    db = WarmDatabase(":memory:")
    try:
        roi = ZoneROISchema(
            zone_id="z1",
            zone_type="no_parking",
            coord_space="world",
            vertices=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        )
        db.upsert_camera_rois("C01", [roi])
        db.upsert_camera_rois("C02", [])

        loaded = db.load_all_camera_rois()
        assert "C01" in loaded
        assert len(loaded["C01"]) == 1
        assert loaded["C01"][0].zone_id == "z1"

        assert "C02" in loaded
        assert loaded["C02"] == []

        assert "C03" not in loaded
    finally:
        db.close()


def test_warm_db_alerts_insert_patch_and_mark_resolved() -> None:
    db = WarmDatabase(":memory:")
    try:
        # Accepts AlertRecord directly and creates parent global_tracks via INSERT OR IGNORE
        rec = AlertRecord(
            alert_id="alt_rec_1",
            rule_type="LOITERING",
            severity="medium",
            global_id="G000099",
            cam_id="C02",
            zone_id="z_loiter",
            state="CONFIRMED",
            triggered_ts_ms=1000,
            confirmed_ts_ms=46000,
            dwell_sec=45.0,
            evidence_meta={"cls_name": "person", "dwell_sec": 45.0},
        )
        stored_rec = db.insert_alert(rec)
        assert stored_rec.alert_id == "alt_rec_1"
        assert stored_rec.dwell_sec == pytest.approx(45.0)
        parent = db._conn.execute(
            "SELECT global_id FROM global_tracks WHERE global_id = ?", ("G000099",)
        ).fetchone()
        assert parent is not None

        db.insert_alert(_make_alert_item("alt_ack_1", cam_id="C01", confirmed_ts_ms=5000))
        db.insert_alert(_make_alert_item("alt_fp_1", cam_id="C01", confirmed_ts_ms=6000))

        # Patch ACKED and FALSE_POSITIVE
        patched_ack = db.patch_alert("alt_ack_1", "ACKED", "checked", 7000)
        assert patched_ack is not None
        updated_ack, prev_ack = patched_ack
        assert prev_ack == "CONFIRMED"
        assert updated_ack.state == "ACKED"
        assert updated_ack.ack_note == "checked"
        assert updated_ack.acked_ts_ms == 7000

        patched_fp = db.patch_alert("alt_fp_1", "FALSE_POSITIVE", "shadow", 8000)
        assert patched_fp is not None
        assert patched_fp[1] == "CONFIRMED"
        assert patched_fp[0].state == "FALSE_POSITIVE"

        assert db.patch_alert("alt_missing", "ACKED", None, 9000) is None

        # mark_alert_resolved transitions CONFIRMED -> RESOLVED, preserves ACKED / FALSE_POSITIVE
        assert db.mark_alert_resolved("alt_rec_1", 50000) is True
        assert db.mark_alert_resolved("alt_ack_1", 50000) is False
        assert db.mark_alert_resolved("alt_fp_1", 50000) is False

        assert db.get_alert("alt_rec_1").state == "RESOLVED"  # type: ignore[union-attr]
        assert db.get_alert("alt_ack_1").state == "ACKED"  # type: ignore[union-attr]
        assert db.get_alert("alt_fp_1").state == "FALSE_POSITIVE"  # type: ignore[union-attr]

        # Query filtering
        c01_alerts, c01_total = db.list_alerts(cam_id="C01")
        assert c01_total == 2
        assert [a.alert_id for a in c01_alerts] == ["alt_fp_1", "alt_ack_1"]
        resolved_only, resolved_total = db.list_alerts(state="RESOLVED")
        assert resolved_total == 1
        assert [a.alert_id for a in resolved_only] == ["alt_rec_1"]
        since_filtered, since_total = db.list_alerts(since_ms=6000)
        assert since_total == 2
        assert {a.alert_id for a in since_filtered} == {"alt_rec_1", "alt_fp_1"}
    finally:
        db.close()


def test_warm_db_concurrent_wal_access(tmp_path: Path) -> None:
    db = WarmDatabase(tmp_path / "concurrent.db")
    try:

        def _worker(idx: int) -> None:
            gid = f"C01:{idx}"
            db.upsert_global_track(
                global_id=gid,
                cls_name="car",
                first_seen_ms=1000 + idx,
                last_seen_ms=2000 + idx,
                last_cam_id="C01",
                status="active",
            )
            db.upsert_local_tracklet(
                tracklet_uid=f"{gid}:1000",
                cam_id="C01",
                local_id=idx,
                global_id=gid,
                cls_name="car",
                start_ts_ms=1000 + idx,
                end_ts_ms=2000 + idx,
                keyframe_count=1,
                best_quality_score=0.7,
                status="active",
            )
            db.list_alerts(limit=10)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_worker, range(1, 25)))

        count = db._conn.execute("SELECT COUNT(*) FROM global_tracks").fetchone()[0]
        assert count == 24
    finally:
        db.close()


def test_webhook_dispatcher_constructs_outside_event_loop() -> None:
    # Must NOT raise RuntimeError when constructed outside any running event loop
    dispatcher = WebhookDispatcher(["http://example.test/hook"], secret="s3cr3t")
    assert dispatcher.has_active_targets is True

    empty_dispatcher = WebhookDispatcher([])
    assert empty_dispatcher.has_active_targets is False


def test_webhook_dispatcher_empty_targets_spawns_no_worker() -> None:
    async def exercise() -> None:
        dispatcher = WebhookDispatcher([])
        before = len(asyncio.all_tasks())
        await dispatcher.start()
        try:
            assert len(asyncio.all_tasks()) == before
            assert dispatcher.enqueue(_make_alert_item()) is False
        finally:
            await dispatcher.stop()

    asyncio.run(exercise())


def test_webhook_dispatcher_thread_enqueue_signature_and_delivery() -> None:
    received: list[tuple[bytes, str | None, str]] = []

    async def exercise() -> None:
        delivered_event = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            received.append(
                (
                    request.content,
                    request.headers.get("X-Webhook-Signature"),
                    str(request.url),
                )
            )
            if len(received) >= 3:
                delivered_event.set()
            return httpx.Response(200, json={"ok": True})

        secret = "super-secret-key"
        dispatcher = WebhookDispatcher(
            ["http://example.test/hook"],
            secret=secret,
            base_backoff_sec=0.01,
            transport=httpx.MockTransport(handler),
        )
        await dispatcher.start()
        try:
            alerts = [_make_alert_item(f"alt_wh_{i}") for i in range(3)]
            for alert in alerts:
                ok = await asyncio.to_thread(dispatcher.enqueue, alert)
                assert ok is True

            await asyncio.wait_for(delivered_event.wait(), timeout=2.0)
            assert len(received) == 3

            for raw_body, sig_header, url in received:
                assert url == "http://example.test/hook"
                expected_sig = (
                    "sha256="
                    + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
                )
                assert sig_header == expected_sig
                parsed = json.loads(raw_body.decode("utf-8"))
                assert parsed["zone_id"] == "zone_restricted_1"
        finally:
            await dispatcher.stop()

    asyncio.run(exercise())


def test_webhook_dispatcher_transient_500_then_200_succeeds() -> None:
    attempts = 0
    failures: list[str] = []

    async def exercise() -> None:
        done_event = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                return httpx.Response(500, text="temporary error")
            done_event.set()
            return httpx.Response(200, text="ok")

        dispatcher = WebhookDispatcher(
            ["http://example.test/hook"],
            max_retries=3,
            base_backoff_sec=0.01,
            transport=httpx.MockTransport(handler),
            on_failure=failures.append,
        )
        await dispatcher.start()
        try:
            assert dispatcher.enqueue(_make_alert_item("alt_retry_ok")) is True
            await asyncio.wait_for(done_event.wait(), timeout=2.0)
            assert attempts == 3
            assert failures == []
        finally:
            await dispatcher.stop()

    asyncio.run(exercise())


def test_webhook_dispatcher_exhausted_retries_logs_cv_rule_003_and_calls_on_failure() -> None:
    log_stream = io.StringIO()
    logger = get_logger("central.webhooks.test", stream=log_stream)
    failures: list[str] = []
    attempts = 0

    async def exercise() -> None:
        second_alert_done = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            payload = json.loads(request.content.decode("utf-8"))
            if payload["alert_id"] == "alt_fail":
                return httpx.Response(500, text="permanent failure")
            second_alert_done.set()
            return httpx.Response(200, text="ok")

        dispatcher = WebhookDispatcher(
            ["http://example.test/hook"],
            max_retries=3,
            base_backoff_sec=0.005,
            transport=httpx.MockTransport(handler),
            on_failure=failures.append,
            logger=logger,
        )
        await dispatcher.start()
        try:
            assert dispatcher.enqueue(_make_alert_item("alt_fail")) is True
            assert dispatcher.enqueue(_make_alert_item("alt_after_fail")) is True

            await asyncio.wait_for(second_alert_done.wait(), timeout=2.0)
            assert failures == ["alt_fail"]
            assert attempts == 4  # 3 failed attempts for alt_fail + 1 ok for alt_after_fail

            log_lines = [json.loads(line) for line in log_stream.getvalue().strip().splitlines()]
            assert any(
                entry.get("error_code") == ErrorCode.CV_RULE_003.value
                and entry.get("context", {}).get("alert_id") == "alt_fail"
                for entry in log_lines
            )
        finally:
            await dispatcher.stop()

    asyncio.run(exercise())


def test_webhook_dispatcher_queue_maxsize_rejects_overflow() -> None:
    dispatcher = WebhookDispatcher(["http://example.test/hook"], queue_maxsize=2)
    assert dispatcher.enqueue(_make_alert_item("a1")) is True
    assert dispatcher.enqueue(_make_alert_item("a2")) is True
    assert dispatcher.enqueue(_make_alert_item("a3")) is False
    assert dispatcher.dropped_count == 1


def test_webhook_dispatcher_prestart_enqueue_and_connect_error_retry() -> None:
    attempts = 0
    done_event = asyncio.Event()

    async def exercise() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("connection refused", request=request)
            done_event.set()
            return httpx.Response(204)

        dispatcher = WebhookDispatcher(
            ["http://example.test/hook"],
            max_retries=2,
            base_backoff_sec=0.005,
            transport=httpx.MockTransport(handler),
        )
        assert dispatcher.enqueue(_make_alert_item("alt_prestart")) is True
        await dispatcher.start()
        try:
            await asyncio.wait_for(done_event.wait(), timeout=2.0)
            assert attempts == 2
            assert dispatcher.delivered_count == 1
            assert dispatcher.failed_count == 0
        finally:
            await dispatcher.stop()

    asyncio.run(exercise())


def test_warm_db_insert_alert_preserves_non_confirmed_states() -> None:
    db = WarmDatabase(":memory:")
    try:
        for idx, target_state in enumerate(("ACKED", "FALSE_POSITIVE", "RESOLVED"), start=1):
            aid = f"alt_keep_{idx}"
            db.insert_alert(_make_alert_item(aid, confirmed_ts_ms=1000 + idx))
            if target_state in ("ACKED", "FALSE_POSITIVE"):
                db.patch_alert(aid, target_state, f"note-{idx}", 2000 + idx)  # type: ignore[arg-type]
            else:
                assert db.mark_alert_resolved(aid, 2000 + idx) is True

            # Re-inserting CONFIRMED must NEVER overwrite ACKED / FALSE_POSITIVE / RESOLVED
            returned = db.insert_alert(
                _make_alert_item(aid, state="CONFIRMED", confirmed_ts_ms=3000 + idx)
            )
            assert returned.state == target_state
            persisted = db.get_alert(aid)
            assert persisted is not None
            assert persisted.state == target_state
    finally:
        db.close()


def test_warm_db_owner_global_id_resolved_on_insert_and_updated_on_merge() -> None:
    db = WarmDatabase(":memory:")
    try:
        db.upsert_global_track(
            global_id="C01:4",
            cls_name="person",
            first_seen_ms=1000,
            last_seen_ms=2000,
            last_cam_id="C01",
            status="active",
        )
        db.insert_alert(
            AlertItem(
                alert_id="alt_ab_1",
                rule_type="ABANDONED_OBJECT",
                severity="high",
                global_id="mod:C01:b1",
                cam_id="C01",
                zone_id="az_1",
                state="CONFIRMED",
                triggered_ts_ms=1000,
                confirmed_ts_ms=21000,
                dwell_sec=20.0,
                evidence_meta={"cls_name": "suitcase", "owner_global_id": "C01:4"},
            )
        )
        db.merge_global_track(
            "C01:4",
            {
                "global_id": "G000010",
                "cls_name": "person",
                "first_seen_ms": 1000,
                "last_seen_ms": 3000,
                "last_cam_id": "C02",
                "status": "active",
            },
        )
        merged_alert = db.get_alert("alt_ab_1")
        assert merged_alert is not None
        assert merged_alert.evidence_meta["owner_global_id"] == "G000010"

        # Late insert referencing stale owner_global_id resolves via alias map
        late_alert = db.insert_alert(
            AlertItem(
                alert_id="alt_ab_2",
                rule_type="ABANDONED_OBJECT",
                severity="high",
                global_id="mod:C01:b2",
                cam_id="C01",
                zone_id="az_1",
                state="CONFIRMED",
                triggered_ts_ms=2000,
                confirmed_ts_ms=22000,
                dwell_sec=20.0,
                evidence_meta={"cls_name": "backpack", "owner_global_id": "C01:4"},
            )
        )
        assert late_alert.evidence_meta["owner_global_id"] == "G000010"
        assert db.get_alert("alt_ab_2").evidence_meta["owner_global_id"] == "G000010"  # type: ignore[union-attr]
    finally:
        db.close()


def test_warm_db_rebound_aliases_bounded_lru_and_pagination_total() -> None:
    db = WarmDatabase(":memory:", max_aliases=3)
    try:
        for i in range(1, 6):
            old_gid = f"C01:{i}"
            new_gid = f"G00000{i}"
            db.upsert_global_track(global_id=old_gid, cls_name="car", first_seen_ms=i, last_seen_ms=i)
            db.merge_global_track(old_gid, {"global_id": new_gid, "cls_name": "car", "first_seen_ms": i, "last_seen_ms": i})
            db.insert_alert(_make_alert_item(f"alt_p_{i}", global_id=new_gid, confirmed_ts_ms=1000 * i))

        assert len(db.rebound_aliases) <= 3
        assert db.resolve_global_id("C01:5") == "G000005"

        page, total = db.list_alerts(limit=2, offset=1)
        assert total == 5
        assert len(page) == 2
        assert [a.alert_id for a in page] == ["alt_p_4", "alt_p_3"]
    finally:
        db.close()


def test_warm_db_upsert_camera_rois_preserves_metadata_and_close_guard() -> None:
    db = WarmDatabase(":memory:")
    roi = ZoneROISchema(
        zone_id="z1",
        zone_type="no_parking",
        coord_space="world",
        vertices=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
    )
    db.upsert_camera_rois("C01", [], name="North Gate", zone_type="parking")
    db.upsert_camera_rois("C01", [roi])

    cam_row = db._conn.execute("SELECT name, zone_type FROM cameras WHERE cam_id = ?", ("C01",)).fetchone()
    assert cam_row is not None
    assert cam_row["name"] == "North Gate"
    assert cam_row["zone_type"] == "parking"

    db.close()
    db.close()  # idempotent
    with pytest.raises(AppError) as exc_closed:
        db.load_all_camera_rois()
    assert exc_closed.value.code == ErrorCode.CV_API_004
    with pytest.raises(AppError) as exc_closed_list:
        db.list_alerts()
    assert exc_closed_list.value.code == ErrorCode.CV_API_004


def test_webhook_dispatcher_scheme_validation_concurrent_delivery_and_restart() -> None:
    for bad_url in ("ftp://example.com/hook", "file:///etc/passwd", "http:///missing-host", "not-a-url"):
        with pytest.raises((AppError, ValueError)):
            WebhookDispatcher([bad_url])

    async def exercise() -> None:
        fast_done = asyncio.Event()
        release_slow = asyncio.Event()
        fast_finished_before_slow = False

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal fast_finished_before_slow
            if "slow.test" in str(request.url):
                await asyncio.wait_for(release_slow.wait(), timeout=2.0)
                return httpx.Response(200, text="slow")
            fast_finished_before_slow = not release_slow.is_set()
            fast_done.set()
            return httpx.Response(200, text="fast")

        dispatcher = WebhookDispatcher(
            ["https://slow.test/hook", "https://fast.test/hook"],
            max_retries=1,
            transport=httpx.MockTransport(handler),
        )
        await dispatcher.start()
        # Calling start() again safely cleans up / reuses without leaking
        await dispatcher.start()
        try:
            assert dispatcher.enqueue(_make_alert_item("alt_conc")) is True
            await asyncio.wait_for(fast_done.wait(), timeout=0.5)
            assert fast_finished_before_slow is True
        finally:
            release_slow.set()
            await dispatcher.stop()

    asyncio.run(exercise())
