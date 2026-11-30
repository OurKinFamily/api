#!/usr/bin/env python3
"""Label confirmed heritage photos :Heritage — app#129, step 3.

Reads the finder's candidates.csv (workshop/tools/find_untagged_heritage.py)
and labels the rows whose confidence is in --confidence (default high,medium:
the two groups on the contact sheet, which Stephen confirmed wholesale on
2026-11-29). Or --decisions decisions.json from the contact sheet's Export:
"heritage" paths get the label, "not_heritage" paths are appended to the
finder's rejected list so the next run skips them.

Every label is a change-log row (field "heritage", before/after), all under
one batch id, so the whole run is undone with
    POST /changes/batch/<batch_id>/undo
or one photo at a time from its history. Rule: no change without its history —
if the row can't be written, the label is taken off again.

    cd api && venv/bin/python scripts/apply_heritage_labels.py --dry-run
    cd api && venv/bin/python scripts/apply_heritage_labels.py
"""
import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import GraphDatabase  # noqa: E402

from app.config import settings  # noqa: E402
from app.db.users import tx  # noqa: E402
from app.log import logger  # noqa: E402
from app.services import changes  # noqa: E402

WORKSHOP = Path(__file__).resolve().parents[2] / "workshop"
DEFAULT_CSV = WORKSHOP / "logs" / "heritage-review" / "candidates.csv"
REJECTED = WORKSHOP / "config" / "heritage_rejected.txt"


def owner() -> tuple[str, str]:
    with tx() as cur:
        cur.execute("SELECT id, email FROM users WHERE is_owner = TRUE LIMIT 1")
        r = cur.fetchone()
    return str(r["id"]), r["email"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--confidence", default="high,medium")
    ap.add_argument("--decisions", type=Path, help="decisions.json from the contact sheet instead of --confidence")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rejected: list[str] = []
    if args.decisions:
        dec = json.loads(args.decisions.read_text())
        paths, rejected = dec.get("heritage", []), dec.get("not_heritage", [])
    else:
        want = set(args.confidence.split(","))
        with open(args.csv) as fh:
            paths = [r["path"] for r in csv.DictReader(fh) if r["confidence"] in want]
    # The finder used to see app#121's ghost :Photo nodes (absolute paths, no
    # :Media). The picture approved is the same file, so label its real node.
    paths = list(dict.fromkeys(p.removeprefix("/photos/") for p in paths))
    print(f"{len(paths):,} to label, {len(rejected):,} to record as not heritage "
          f"({'dry run' if args.dry_run else 'writing'})")

    by_user, by_email = owner()
    batch = uuid.uuid4().hex[:12]
    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    done = skipped = missing = failed = 0
    with drv.session() as s:
        for i, path in enumerate(paths, 1):
            rec = s.run(changes._READ["heritage"], path=path).single()
            if rec is None:
                missing += 1
                continue
            before = dict(rec["v"])
            after = {"heritage": True}
            if before == after:
                skipped += 1
                continue
            if args.dry_run:
                done += 1
                continue
            s.run(changes._APPLY["heritage"], path=path, v=after).consume()
            try:
                changes._insert(path, "heritage", before, after, by_user, by_email, batch, None)
                done += 1
            except Exception as e:  # noqa: BLE001 — no history, so no change
                s.run(changes._APPLY["heritage"], path=path, v=before).consume()
                failed += 1
                logger.bind(event="change.not_recorded", path=path, field="heritage").error(
                    "couldn't record a heritage label, put it back: {}", e)
            if i % 500 == 0:
                print(f"  {i:,}/{len(paths):,}")
    drv.close()

    if rejected and not args.dry_run:
        have = set(REJECTED.read_text().split()) if REJECTED.exists() else set()
        REJECTED.parent.mkdir(parents=True, exist_ok=True)
        with open(REJECTED, "a") as fh:
            for p in rejected:
                if p not in have:
                    fh.write(p + "\n")

    if not args.dry_run and done:
        logger.bind(event="media.heritage_labelled", bulk_id=batch, count=done, by=by_email).info(
            f"labelled {done} photos :Heritage")
    print(f"labelled {done:,} · already heritage {skipped:,} · not found {missing:,} · failed {failed:,}"
          + ("" if args.dry_run else f"\nbatch {batch} — undo all: POST /changes/batch/{batch}/undo"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
