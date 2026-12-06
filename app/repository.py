"""Transactional repository: CRUD, batched migration and the v1 gate.

All mutating helpers receive an open IMMEDIATE transaction (see
``app.db.write_tx``), so the legacy-write flag and the row they touch are
checked in the same transaction as the write itself.  A request that arrives
after decommission cannot slip through even if it was parsed beforehand.
"""
from __future__ import annotations

import threading
from typing import Any, Optional

from app import db, normalizer


class NotFoundError(Exception):
    pass


class GenerationConflictError(Exception):
    pass


class LegacyDecommissionedError(Exception):
    """Raised when a v1 write reaches the API after the gate was closed."""


class LegacyPoliciesRemainingError(Exception):
    def __init__(self, names: list[str]):
        self.names = names
        super().__init__(f"{len(names)} legacy policy(ies) remain: {names}")


class MigrationPausedError(Exception):
    """A background batch was launched while the operator had paused migration."""


class MigrationAborted(Exception):
    """An in-flight batch noticed the pause signal and rolled itself back."""


# --------------------------------------------------------------------------- #
# Pause interrupt
#
# ``migration_state.paused`` is the durable gate for every *new* batch.  A
# background batch that already holds the write transaction can additionally
# be interrupted mid-flight: the pause request sets this event *before* it
# waits for the write lock, each row checks it, and an interrupted batch
# raises ``MigrationAborted`` so its whole transaction (policy rows, state
# update and audit record) rolls back.  Manual batches ignore it.
# --------------------------------------------------------------------------- #

_pause_interrupt = threading.Event()


def request_pause_interrupt() -> None:
    _pause_interrupt.set()


def clear_pause_interrupt() -> None:
    _pause_interrupt.clear()


def _check_pause_interrupt() -> None:
    if _pause_interrupt.is_set():
        raise MigrationAborted()


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #

def get_policy(conn, name: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM policies WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise NotFoundError(name)
    return db.row_to_policy(row)


def list_policies(conn) -> list[dict[str, Any]]:
    rows = conn.execute("SELECT * FROM policies ORDER BY name").fetchall()
    return [db.row_to_policy(r) for r in rows]


def list_legacy_policies(conn) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM policies WHERE is_legacy = 1 ORDER BY name"
    ).fetchall()
    return [db.row_to_policy(r) for r in rows]


def count_legacy(conn) -> int:
    return conn.execute(
        "SELECT COUNT(*) AS c FROM policies WHERE is_legacy = 1"
    ).fetchone()["c"]


def get_migration_state(conn) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM migration_state WHERE id = 1").fetchone()
    return dict(row)


def migration_paused(conn) -> bool:
    """Return True while the operator's pause is in force.

    ``paused`` is the durable operator intent; ``running=0`` alone can also
    mean "finished" or "never started", so it must not be used for this gate.
    """
    row = conn.execute(
        "SELECT paused FROM migration_state WHERE id = 1"
    ).fetchone()
    return bool(row and row["paused"])


def list_runs(conn, limit: int = 20) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM migration_runs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def decommission_status(conn) -> dict[str, Any]:
    legacy = [r["name"] for r in conn.execute(
        "SELECT name FROM policies WHERE is_legacy = 1 ORDER BY name"
    ).fetchall()]
    return {
        "legacy_write_allowed": db.legacy_write_allowed(conn),
        "legacy_policy_count": len(legacy),
        "legacy_policies": legacy,
    }


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #

def upsert_policy(
    conn,
    name: str,
    spec_v2: dict[str, Any],
    *,
    expected_generation: Optional[int] = None,
    legacy_source: bool = False,
) -> dict[str, Any]:
    """Create or update a policy.  Storage shape is always v2."""
    if legacy_source and not db.legacy_write_allowed(conn):
        # Checked inside the write transaction: a request parsed before
        # decommission still sees the fresh flag when it commits.
        raise LegacyDecommissionedError(name)

    now = db.utc_now()
    row = conn.execute("SELECT * FROM policies WHERE name = ?", (name,)).fetchone()

    if row is None:
        if expected_generation is not None:
            raise GenerationConflictError(
                f"policy {name} does not exist; expected generation {expected_generation}"
            )
        conn.execute(
            "INSERT INTO policies (name, spec_json, is_legacy, resource_version, "
            "generation, created_at, updated_at) VALUES (?, ?, 0, 1, 1, ?, ?)",
            (name, __dumps(spec_v2), now, now),
        )
    else:
        if expected_generation is not None and row["generation"] != expected_generation:
            raise GenerationConflictError(
                f"policy {name}: expected generation {expected_generation}, "
                f"stored generation {row['generation']}"
            )
        migrated_at = row["migrated_at"]
        if row["is_legacy"] == 1:
            # A concurrent v1/v2 write finishes the migration for this row.
            migrated_at = now
        conn.execute(
            "UPDATE policies SET spec_json = ?, is_legacy = 0, "
            "resource_version = resource_version + 1, generation = generation + 1, "
            "updated_at = ?, migrated_at = ? WHERE name = ?",
            (__dumps(spec_v2), now, migrated_at, name),
        )
    return get_policy(conn, name)


def batch_migrate(
    conn, batch_size: int, *, background: bool = False
) -> dict[str, Any]:
    """Re-store up to ``batch_size`` legacy rows in the v2 shape.

    ``background=True`` marks a batch driven by the migration worker.  Such a
    batch is refused outright while ``migration_state.paused=1`` and, if the
    operator pauses after it has already begun, aborts at the next row check
    so that neither the policy rewrites nor the audit row are committed.  A
    manual batch (``background=False``) is always allowed and never touches
    the ``running``/``paused`` operator intent.

    Rows that were rewritten by a concurrent API write between selection and
    update are reported as conflicts and left alone; their data is already v2.
    """
    if background and migration_paused(conn):
        raise MigrationPausedError()
    if background:
        _check_pause_interrupt()

    rows = conn.execute(
        "SELECT name, spec_json, resource_version FROM policies "
        "WHERE is_legacy = 1 ORDER BY name LIMIT ?",
        (batch_size,),
    ).fetchall()

    migrated: list[str] = []
    conflicts: list[str] = []
    now = db.utc_now()

    for row in rows:
        if background:
            _check_pause_interrupt()
        name = row["name"]
        fresh = conn.execute(
            "SELECT spec_json, resource_version FROM policies WHERE name = ?",
            (name,),
        ).fetchone()
        if fresh is None:
            conflicts.append(name)
            continue
        if fresh["resource_version"] != row["resource_version"]:
            # Concurrent writer already moved this row to v2 — do not clobber.
            conflicts.append(name)
            continue

        spec_v2 = normalizer.normalize_any(__loads(fresh["spec_json"]))
        affected = conn.execute(
            "UPDATE policies SET spec_json = ?, is_legacy = 0, "
            "resource_version = resource_version + 1, updated_at = ?, "
            "migrated_at = ? WHERE name = ? AND resource_version = ?",
            (__dumps(spec_v2), now, now, name, row["resource_version"]),
        ).rowcount
        if affected == 0:
            conflicts.append(name)
        else:
            migrated.append(name)

    # Last chance to honour a pause that landed while this batch was running:
    # raising here rolls back every policy rewrite above as well.
    if background:
        _check_pause_interrupt()

    remaining = count_legacy(conn)
    last_name = migrated[-1] if migrated else (rows[-1]["name"] if rows else None)
    paused = migration_paused(conn)
    if background:
        # The worker owns the resume flag.  A manual batch must not resurrect
        # a paused/finished background migration.
        should_run = 1 if remaining > 0 and not paused else 0
        conn.execute(
            "UPDATE migration_state SET running = ?, batch_size = ?, last_name = ?, "
            "last_run_at = ? WHERE id = 1",
            (should_run, batch_size, last_name, now),
        )
    else:
        conn.execute(
            "UPDATE migration_state SET batch_size = ?, last_name = ?, "
            "last_run_at = ? WHERE id = 1",
            (batch_size, last_name, now),
        )
    conn.execute(
        "INSERT INTO migration_runs (kind, candidates, migrated, conflicts, "
        "remaining, finished_at) VALUES (?, ?, ?, ?, ?, ?)",
        ("batch-background" if background else "batch",
         len(rows), len(migrated), len(conflicts), remaining, now),
    )
    return {
        "migrated": migrated,
        "conflicts": conflicts,
        "remaining_legacy": remaining,
        "running": bool(get_migration_state(conn)["running"]),
        "paused": paused,
    }


def decommission_precheck(conn) -> None:
    """Refuse to switch off the v1 entry while legacy rows still exist."""
    names = [r["name"] for r in conn.execute(
        "SELECT name FROM policies WHERE is_legacy = 1 ORDER BY name"
    ).fetchall()]
    if names:
        raise LegacyPoliciesRemainingError(names)


def disable_legacy_writes(conn) -> dict[str, Any]:
    decommission_precheck(conn)
    db.set_feature_flag(conn, "legacy_write_allowed", False)
    conn.execute(
        "UPDATE migration_state SET running = 0, paused = 0, last_run_at = ? "
        "WHERE id = 1",
        (db.utc_now(),),
    )
    return decommission_status(conn)


def set_migration_running(conn, running: bool, batch_size: int | None = None) -> None:
    """Explicit operator start / stop.

    Starting clears the durable pause flag; pausing sets it.  The worker's
    restart logic consults ``paused`` so a pause survives a process restart.
    """
    running_val = 1 if running else 0
    paused_val = 0 if running else 1
    if batch_size is None:
        conn.execute(
            "UPDATE migration_state SET running = ?, paused = ? WHERE id = 1",
            (running_val, paused_val),
        )
    else:
        conn.execute(
            "UPDATE migration_state SET running = ?, paused = ?, batch_size = ? "
            "WHERE id = 1",
            (running_val, paused_val, batch_size),
        )


def autostart_if_unpaused(conn) -> None:
    """Restart hook: resume an unfinished migration unless it is paused.

    ``running=1`` with legacy rows means the previous process died mid-run,
    so resume.  ``paused=1`` always wins and is left untouched.  A first
    automatic migration (running=0, paused=0, legacy rows present) also starts.
    """
    if migration_paused(conn):
        return
    if count_legacy(conn) > 0:
        conn.execute(
            "UPDATE migration_state SET running = 1, paused = 0 WHERE id = 1"
        )


# --------------------------------------------------------------------------- #

def __dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def __loads(text: str) -> Any:
    import json
    return json.loads(text)
