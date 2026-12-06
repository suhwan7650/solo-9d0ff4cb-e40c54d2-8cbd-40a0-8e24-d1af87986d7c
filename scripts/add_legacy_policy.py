"""Insert (or replace) one policy row in the OLD v1 shape, flagged legacy.

Used by the end-to-end demo to guarantee un-migrated rows exist right before
a simulated restart.  Kept out of the HTTP API on purpose: the API never
writes legacy-shaped storage, only the migration seeding path does.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, normalizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("cap", type=int)
    parser.add_argument("--db", default=None)
    parser.add_argument("--count", type=int, default=1,
                        help="insert name-0 .. name-(count-1) in one transaction")
    args = parser.parse_args()

    db.init_db(args.db)
    now = db.utc_now()
    names = ([args.name] if args.count <= 1
             else [f"{args.name}-{i}" for i in range(args.count)])
    with db.write_tx(args.db) as conn:
        for name in names:
            spec = normalizer.seed_legacy_spec(args.cap)
            conn.execute(
                "INSERT OR REPLACE INTO policies (name, spec_json, is_legacy, "
                "resource_version, generation, created_at, updated_at, migrated_at) "
                "VALUES (?, ?, 1, 1, 1, ?, ?, NULL)",
                (name, json.dumps(spec, sort_keys=True), now, now),
            )
    print(f"inserted {len(names)} legacy row(s): {names[0]} .. {names[-1]} "
          f"cap={args.cap}")


if __name__ == "__main__":
    main()
