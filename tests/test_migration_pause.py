"""Operator pause semantics: durable pause, manual batch, in-flight abort, restart."""
import threading
import time

import pytest

from app import db, repository
from app.worker import MigrationWorker


def _seed_legacy(extra: int = 0) -> None:
    import json

    from app import normalizer
    import seed as seed_mod
    seed_mod.main()
    if extra:
        now = db.utc_now()
        with db.write_tx() as conn:
            for i in range(extra):
                spec = normalizer.seed_legacy_spec(500)
                conn.execute(
                    "INSERT INTO policies (name, spec_json, is_legacy, "
                    "resource_version, generation, created_at, updated_at) "
                    "VALUES (?, ?, 1, 1, 1, ?, ?)",
                    (f"pause-bulk-{i}", json.dumps(spec, sort_keys=True), now, now),
                )
    with db.read_tx() as conn:
        assert repository.count_legacy(conn) == 6 + extra


def _legacy_count(client) -> int:
    return client.get("/admin/decommission/status").json()["legacyPolicyCount"]


def test_pause_stops_background_and_manual_batch_keeps_pause(tmp_db, client):
    _seed_legacy()
    with db.write_tx() as conn:
        repository.set_migration_running(conn, True, 2)
    r = client.post("/admin/migration/start", params={"batchSize": 2})
    assert r.status_code == 200

    # Let the worker make some progress, then pause.
    time.sleep(0.5)
    r = client.post("/admin/migration/pause")
    assert r.status_code == 200
    assert r.json()["running"] == 0
    assert r.json()["paused"] == 1

    # Background must stay settled: no further legacy rows disappear.
    time.sleep(1.0)
    count_after_pause = _legacy_count(client)
    time.sleep(1.0)
    assert _legacy_count(client) == count_after_pause
    assert count_after_pause > 0, "test needs legacy rows left to migrate"

    # Manual batch still works while paused and must not flip running on.
    r = client.post("/admin/migration/batch", params={"batchSize": 1})
    assert r.status_code == 200
    assert r.json()["migrated"], r.text
    assert r.json()["paused"] is True
    assert r.json()["running"] is False

    status = client.get("/admin/migration/status").json()["migration_state"]
    assert status["paused"] == 1 and status["running"] == 0
    # Background still does not touch anything after the manual batch.
    before = _legacy_count(client)
    time.sleep(1.0)
    assert _legacy_count(client) == before

    # Explicit start clears the pause and the worker resumes.
    r = client.post("/admin/migration/start", params={"batchSize": 2})
    assert r.json()["paused"] == 0 and r.json()["running"] == 1
    deadline = time.time() + 10
    while time.time() < deadline and _legacy_count(client) > 0:
        time.sleep(0.05)
    assert _legacy_count(client) == 0


def test_pause_survives_restart_and_start_is_required(tmp_db):
    _seed_legacy()
    # Simulate: migration was running, operator paused, process died.
    with db.write_tx() as conn:
        repository.set_migration_running(conn, True, 2)
        repository.set_migration_running(conn, False)
    with db.read_tx() as conn:
        state = repository.get_migration_state(conn)
        assert state["paused"] == 1 and state["running"] == 0

    w = MigrationWorker(tmp_db)
    w.interval = 0.02
    # Startup hook must not override the pause even with legacy rows left.
    with db.write_tx() as conn:
        repository.autostart_if_unpaused(conn)
        assert repository.get_migration_state(conn)["running"] == 0
        assert repository.migration_paused(conn)
    w.start()
    try:
        time.sleep(1.0)
        with db.read_tx() as conn:
            assert repository.count_legacy(conn) == 6
    finally:
        w.stop()

    # Explicit start resumes, as does a fresh process restart after that.
    with db.write_tx() as conn:
        repository.set_migration_running(conn, True, 2)
    w2 = MigrationWorker(tmp_db)
    w2.interval = 0.02
    w2.start()
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            with db.read_tx() as conn:
                if repository.count_legacy(conn) == 0:
                    break
            time.sleep(0.05)
        with db.read_tx() as conn:
            assert repository.count_legacy(conn) == 0
    finally:
        w2.stop()


def test_first_automatic_migration_and_running_restart_resume(tmp_db):
    _seed_legacy()
    # First start: never run before (running=0, paused=0) -> autostart.
    with db.write_tx() as conn:
        repository.autostart_if_unpaused(conn)
        assert repository.get_migration_state(conn)["running"] == 1
        assert repository.get_migration_state(conn)["paused"] == 0

    # Interrupted while running: paused stays 0, restart resumes.
    with db.write_tx() as conn:
        repository.batch_migrate(conn, 2, background=True)
        repository.batch_migrate(conn, 2, background=True)
        assert repository.count_legacy(conn) == 2
    with db.write_tx() as conn:
        repository.autostart_if_unpaused(conn)
        assert repository.get_migration_state(conn)["running"] == 1


def test_inflight_background_batch_aborts_when_paused_midway(tmp_db):
    """A background batch that started before the pause must not commit.

    Deterministic version of the race: hold the write transaction as the
    worker would, raise the pause intent, then run the background batch.  It
    must raise MigrationAborted and leave both policy rows and the audit
    table untouched.
    """
    _seed_legacy()
    with db.read_tx() as conn:
        before_rows = {r["name"]: r for r in repository.list_policies(conn)}
        before_runs = len(repository.list_runs(conn))

    repository.request_pause_interrupt()
    try:
        with pytest.raises(repository.MigrationAborted):
            with db.write_tx(tmp_db) as conn:
                repository.batch_migrate(conn, 3, background=True)
    finally:
        repository.clear_pause_interrupt()

    with db.read_tx() as conn:
        after_rows = {r["name"]: r for r in repository.list_policies(conn)}
        assert len(repository.list_runs(conn)) == before_runs
        for name, row in after_rows.items():
            assert row["is_legacy"] == before_rows[name]["is_legacy"]
            assert row["resource_version"] == before_rows[name]["resource_version"]


def test_manual_batch_ignores_pause_interrupt(tmp_db):
    """Manual requests are never aborted by the pause interrupt."""
    _seed_legacy()
    repository.request_pause_interrupt()
    try:
        with db.write_tx(tmp_db) as conn:
            result = repository.batch_migrate(conn, 2, background=False)
        assert len(result["migrated"]) == 2
    finally:
        repository.clear_pause_interrupt()


def test_http_pause_aborts_inflight_worker_batch(tmp_db, monkeypatch):
    """Real pause route racing a live worker batch that already holds the lock.

    The worker is frozen inside a row rewrite (i.e. after "work started").
    The pause handler must set its interrupt *before* waiting for the write
    lock; once released, the batch sees it, raises MigrationAborted and its
    transaction (rewrite + state + audit) rolls back.  Only then does the
    pause commit and return.
    """
    import threading

    from app import normalizer
    from app.main import admin_pause

    _seed_legacy(extra=1)
    with db.write_tx() as conn:
        repository.set_migration_running(conn, True, 1)

    entered = threading.Event()
    release = threading.Event()
    original = normalizer.normalize_any

    def slow_normalize(spec):
        entered.set()
        release.wait(timeout=5)
        return original(spec)

    monkeypatch.setattr(normalizer, "normalize_any", slow_normalize)

    w = MigrationWorker(tmp_db)
    w.interval = 0.02
    w.start()
    pause_result: dict = {}
    pause_done = threading.Event()

    def call_pause() -> None:
        pause_result.update(admin_pause())
        pause_done.set()

    try:
        assert entered.wait(timeout=5), "worker never started its batch"
        pause_thread = threading.Thread(target=call_pause)
        pause_thread.start()

        # The pause handler must not have blocked on the write lock yet; it
        # raises the interrupt event first.
        deadline = time.time() + 2
        while not repository._pause_interrupt.is_set() and time.time() < deadline:
            time.sleep(0.005)
        assert repository._pause_interrupt.is_set()
        assert not pause_done.is_set()

        release.set()
        pause_thread.join(timeout=10)
        assert pause_done.is_set()
    finally:
        release.set()
        w.stop()

    with db.read_tx() as conn:
        assert repository.count_legacy(conn) == 7  # nothing committed by worker
        assert len(repository.list_runs(conn)) == 0
        state = repository.get_migration_state(conn)
        assert state["paused"] == 1 and state["running"] == 0
    assert pause_result["paused"] == 1 and pause_result["running"] == 0


def test_pause_while_worker_batches_end_to_end(tmp_db):
    """Pause a live worker at an arbitrary moment, then unpause and finish."""
    _seed_legacy(extra=20)
    with db.write_tx() as conn:
        repository.set_migration_running(conn, True, 1)
    w = MigrationWorker(tmp_db)
    w.interval = 0.005
    w.start()
    try:
        time.sleep(0.05)
        repository.request_pause_interrupt()
        with db.write_tx() as conn:
            repository.set_migration_running(conn, False)
        repository.clear_pause_interrupt()
        time.sleep(0.3)
        with db.read_tx() as conn:
            paused_count = repository.count_legacy(conn)
            assert repository.get_migration_state(conn)["paused"] == 1
        time.sleep(0.3)
        with db.read_tx() as conn:
            assert repository.count_legacy(conn) == paused_count
        with db.write_tx() as conn:
            repository.set_migration_running(conn, True, 1)
        deadline = time.time() + 10
        while time.time() < deadline:
            with db.read_tx() as conn:
                if repository.count_legacy(conn) == 0:
                    break
            time.sleep(0.02)
        with db.read_tx() as conn:
            assert repository.count_legacy(conn) == 0
            assert repository.get_migration_state(conn)["paused"] == 0
    finally:
        w.stop()
