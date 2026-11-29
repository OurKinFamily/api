"""build_brain.py — Phase 1 of #57 active-learning face identity model.

Walks Neo4j APPEARS_IN edges, computes per-person multi-centroid identity
model, writes /photos/__faces/brain/<uuid>.json.

Buckets:
  - 5y age windows when person.birth_date is known
  - Photo-decade windows otherwise
  - Faces with no usable photo timestamp + no DOB land in "undated"

Cold start: persons with fewer than COLD_START_MIN confirmed (and embedded)
faces are skipped. Brain only wakes up for people we have enough signal on.

Brain is disposable. Neo4j APPEARS_IN edges are source of truth — rerun this
script any time to rebuild from scratch.

Usage:
    python scripts/build_brain.py
    python scripts/build_brain.py --dry-run        # log, don't write
    python scripts/build_brain.py --person-id UUID # only one person
"""
import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neo4j import AsyncGraphDatabase
from app.config import settings

COLD_START_MIN = 1
BUCKET_YEARS = 5
# Centroid/outlier tuning lives in app.services.brain (single source of truth);
# this script delegates per-person building to build_brain_dict there.

PHOTOS_ROOT = settings.photos_root
EMB_NPY = PHOTOS_ROOT / "__faces" / "clusters" / "embeddings.npy"
META_JSON = PHOTOS_ROOT / "__faces" / "clusters" / "faces_meta.json"
BRAIN_DIR = PHOTOS_ROOT / "__faces" / "brain"


def log(msg: str) -> None:
    print(msg, flush=True)


def strip_root(p: str) -> str:
    return p.replace("/photos/", "", 1) if p.startswith("/photos/") else p


def parse_year(ts) -> int | None:
    if ts is None:
        return None
    s = str(ts)
    if s.startswith("1700"):
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).year
    except ValueError:
        pass
    try:
        return int(s[:4])
    except (ValueError, TypeError):
        return None


def parse_dob_year(dob) -> int | None:
    if not dob:
        return None
    try:
        return int(str(dob)[:4])
    except (ValueError, TypeError):
        return None


def bucket_key(dob_year: int | None, photo_year: int | None) -> str:
    if dob_year is not None and photo_year is not None:
        age = photo_year - dob_year
        if 0 <= age <= 120:
            lo = (age // BUCKET_YEARS) * BUCKET_YEARS
            return f"age:{lo}-{lo + BUCKET_YEARS - 1}"
    if photo_year is not None:
        dec = (photo_year // 10) * 10
        return f"decade:{dec}s"
    return "undated"


def load_embedding_index() -> tuple[np.ndarray, dict[tuple[str, int], int]]:
    if not EMB_NPY.exists() or not META_JSON.exists():
        raise SystemExit(f"missing {EMB_NPY} or {META_JSON} — run face extraction first")
    matrix = np.load(str(EMB_NPY))
    meta = json.loads(META_JSON.read_text())
    lookup: dict[tuple[str, int], int] = {}
    for idx, m in enumerate(meta):
        pp = strip_root(m["photo_path"])
        lookup[(pp, int(m["face_index"]))] = idx
    return matrix, lookup


async def fetch_assignments(person_id: str | None) -> list[dict]:
    drv = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        async with drv.session() as session:
            cypher = """
                MATCH (p:Person)-[r:APPEARS_IN]->(m:Media)
                WHERE r.face_index IS NOT NULL
                  AND NOT coalesce(r.exclude_from_brain, false)
// `exclude_from_brain` marks an edge as true but useless for modelling.
// The person IS in the photograph; the crop is just no use for learning
// their face. Parker had exactly two confirmed faces, both the
// lowest-confidence detection in their photo (0.64, 0.62) and both tall,
// narrow profile slivers -- and a centroid built from those two matched
// 2,948 faces, almost none of them him. Unassigning would have been a lie
// (he is in those pictures); this keeps the fact and drops the evidence.
                {person_filter}
                RETURN p.id AS pid, p.name AS pname, p.birth_date AS dob,
                // Heritage documents carry content_date, not timestamp -- the document
                // importer never sets one. The brain buckets faces by age, so every
                // document face landed in a single "undated" bucket: Myrtle Schwager
                // Frederick at 21 and at 90 were averaged into one centroid, giving a
                // radius of 0.23 around a face that never existed. Her birth date is
                // known; only the photograph's year was missing.
                       m.path AS pp, r.face_index AS fi,
                       coalesce(m.timestamp, m.content_date) AS ts
            """.format(person_filter="AND p.id = $person_id" if person_id else "")
            params = {"person_id": person_id} if person_id else {}
            result = await session.run(cypher, **params)
            return await result.data()
    finally:
        await drv.close()


def build_brain_for_person(
    pid: str,
    pname: str | None,
    dob: str | None,
    rows: list[dict],
    matrix: np.ndarray,
    lookup: dict[tuple[str, int], int],
) -> dict | None:
    """Delegates to app.services.brain.build_brain_dict so this offline full
    rebuild and the live per-confirm rebuild (faces router → rebuild_person_brain)
    share ONE implementation. Do not reimplement centroid logic here — it caused
    a drift bug where confirming faces reverted a person to the old brain shape.
    """
    from app.services.brain import build_brain_dict, read_negatives
    brain = build_brain_dict(pid, pname, dob, rows, matrix, lookup, read_negatives(pid))
    if brain is None:
        return {"_skip": True, "n_total": 0, "missing_embedding": 0}
    return brain


def merge_negatives(brain: dict, brain_path: Path) -> dict:
    """Preserve negative_examples from existing file (only mutated by reject API)."""
    if not brain_path.exists():
        return brain
    try:
        prior = json.loads(brain_path.read_text())
        brain["negative_examples"] = prior.get("negative_examples", [])
    except (json.JSONDecodeError, OSError):
        pass
    return brain


async def main() -> int:
    parser = argparse.ArgumentParser(description="Build per-person face brain files")
    parser.add_argument("--dry-run", action="store_true", help="log but don't write files")
    parser.add_argument("--person-id", help="only rebuild for this person UUID")
    args = parser.parse_args()

    t0 = time.perf_counter()
    log(f"loading embeddings + meta from {EMB_NPY.parent}...")
    matrix, lookup = load_embedding_index()
    log(f"  {len(matrix):,} embeddings, {matrix.shape[1]} dims, {len(lookup):,} indexable")

    log("querying Neo4j for APPEARS_IN edges...")
    rows = await fetch_assignments(args.person_id)
    log(f"  {len(rows):,} confirmed face assignments")

    by_person: dict[str, list[dict]] = defaultdict(list)
    person_meta: dict[str, dict] = {}
    for r in rows:
        pid = r["pid"]
        if not pid:
            continue
        by_person[pid].append(r)
        if pid not in person_meta:
            person_meta[pid] = {"pname": r.get("pname"), "dob": r.get("dob")}

    log(f"  {len(by_person):,} distinct people with at least one assignment")

    # A person who no longer has any usable face must lose their brain, not
    # keep the last one they had. Unassigning every face, or excluding them
    # all from the model, otherwise left a stale centroid on disk that went
    # on making suggestions for ever -- Parker kept matching 2,948 faces off
    # two excluded profile slivers until this was noticed.
    if args.person_id and not by_person.get(args.person_id):
        stale = BRAIN_DIR / f"{args.person_id}.json"
        if stale.exists():
            if args.dry_run:
                log(f"  would delete stale brain: {stale}")
            else:
                stale.unlink()
                log(f"  deleted stale brain (no usable faces left): {stale}")

    if not args.dry_run:
        BRAIN_DIR.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skipped = 0
    n_below_floor = 0
    for pid, faces in by_person.items():
        meta = person_meta[pid]
        brain = build_brain_for_person(
            pid, meta["pname"], meta["dob"], faces, matrix, lookup
        )
        if brain is None:
            n_skipped += 1
            continue
        if brain.get("_skip"):
            n_below_floor += 1
            log(
                f"  skip {pid[:8]}.. {meta['pname'] or '?':24} "
                f"only {brain['n_total']} confirmed (floor {COLD_START_MIN})"
                + (f"  [+{brain['missing_embedding']} missing emb]" if brain["missing_embedding"] else "")
            )
            continue

        path = BRAIN_DIR / f"{pid}.json"
        brain = merge_negatives(brain, path)
        n_time = len(brain["buckets"]) - brain.get("n_appearance_centroids", 0)
        n_app  = brain.get("n_appearance_centroids", 0)
        outliers = brain.get("n_outliers_removed", 0)
        log(
            f"  brain {pid[:8]}.. {meta['pname'] or '?':24} "
            f"n={brain['n_confirmed_total']:>5} "
            f"time={n_time} app={n_app}"
            + (f" outliers={outliers}" if outliers else "")
        )
        if not args.dry_run:
            path.write_text(json.dumps(brain, indent=2))
        n_written += 1

    log("")
    log(f"  written       : {n_written}")
    log(f"  below floor   : {n_below_floor}")
    log(f"  no usable rows: {n_skipped}")
    log(f"  total time    : {time.perf_counter() - t0:.1f}s")
    log(f"  output dir    : {BRAIN_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
