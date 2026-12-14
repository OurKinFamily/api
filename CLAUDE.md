# ourkin — api

> Part of the **ourkin stack** at `/home/stephen/Documents/ourkin/`.
> Siblings: `app`, `db`, `workers`, `workshop`, `deploy`. Read the root
> [`../CLAUDE.md`](../CLAUDE.md) for stack-wide conventions and
> [`../CLAUDE.index.md`](../CLAUDE.index.md) for the full repo map.

FastAPI backend for the ourkin family archive.

## GitHub

https://github.com/OurKinFamily/api

## Running

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # set NEO4J_PASSWORD
uvicorn app.main:app --reload
```

Docs: http://localhost:8000/docs

## Depth

Full, current reference: the docs site (`../docs/`, build with
`python3 ../docs/build.py`, open `../docs/site/index.html`) — pages **API**
(`components/api-deep.md`) and **Accounts, permissions & undo**
(`components/auth-and-history.md`). Keep them updated when the api changes.

## Structure

```
app/
  main.py         # entry, lifespan, middleware; refuses to start if REQUIRE_OWN_AUTH=1 and no USERS_DB_URL
  config.py       # pydantic-settings, reads .env (NOT os.environ — inject env into subprocesses explicitly)
  cli.py          # `python -m app.cli create-owner <email> <person_id>`
  auth/           # sessions.py, permissions.py (CAN_* entitlements), scope.py (who/what a user may see), secrets.py
  middleware/     # auth.py (session required; ENTITLED_WRITES allowlist), session.py, request_log.py
  routers/        # admin, albums, auth, changes, faces, face_tags, facts, gallery, groups, heritage,
                  # jobs, lookup, media, me, people, permissions_admin, places, suggestions, users_admin
  services/       # brain, face_guess, changes, person_history, activity, crop, rotate, tone, restore,
                  # share_copy, strip_gps, upload, places, mosaic, email (Resend), disk_report
scripts/          # backfills, build_brain.py, purge_ghost_cluster_faces.py, apply_heritage_labels.py,
                  # seed_places_from_shortcuts.py, backfill_sidecar_gps.py
```

## Auth & permissions (real, since 2026-11-29)

- Own sign-in replaced Cloudflare Access. Session cookie `ourkin_session`
  (httpOnly, hash stored, rolling ~1 year). Users DB = MariaDB
  `ourkin_users_prod` on `ourkin-workers-db`; migrations in
  `../db/maria/users/NNN_*.sql` (new file per change, never edit an old one).
- With the users DB configured, **no session → 401** (only `/auth/*` open).
  The Cf-Access header is ignored. `REQUIRE_OWN_AUTH=1` in deploy composes.
- **Core rule 1 — granular entitlements.** Every action and every view has its
  own `CAN_X` flag. Code checks `has(user, CAN_X)`, **never roles**. Default
  deny. Owner flag is the only bypass. A test fails any route whose flag isn't
  in the catalogue. A new flag needs its DB row (migration) before it works —
  the owner gets every *active* key.
- **Core rule 2 — every change reversible.** Writes go through
  `services/changes.py` / `person_history.py`: who/when/old/new into the
  `changes` table, `batch_id` for bulk. If the history row can't be written, the
  edit is refused. Undo (`POST /changes/{id}/undo`, `/changes/batch/{id}/undo`)
  is a new change; 409 if the value moved on. Image edits log as "image" and
  undo via "Back to original" (`POST /gallery/media/original`).
- Visibility is enforced centrally (gallery, files, people, pins, albums,
  favourites, scrapbooks, lookup). Grants add up (OR), then restrictions apply.

## Editing the archive — localhost only

Deployed stacks mount `/photos:ro`. Rotate/crop/tone/repair/upload/delete only
work on the local dev api. `/auth/me` reports `can_edit_media` by testing the
mount; the UI hides those controls. Don't "fix" an edit button that's missing
on staging. Originals are kept under `/photos/originals/` on first edit; delete
= `:Deleted` label swap + file to `/photos/trash/`.

## Known endpoint gaps & traps

No endpoint yet (done via direct Cypher + backup + undo note in
`../workshop/backups/` — these bypass the change log):
moving items between collections / adding an existing photo to one; marriage
dates on `MARRIED_TO`; heritage item dates/titles/transcriptions;
`former_names`; merging or deleting people (#132; `DELETE /people/{id}` → 405).

**Trap:** `PATCH /people/{id}` overwrites every field — send the whole person.

**Writing from a script so it lands in history:** create a short-lived owner
session (`app.auth.sessions.create`), call the api — `TestClient` *with
lifespan* (else the Neo4j driver is None) or httpx to `localhost:8000` with the
`ourkin_session` cookie — and revoke in `finally`. Routes have no `/api`
prefix; the Vite dev proxy adds it. Run with `cd api && PYTHONPATH=.` after
sourcing `.env`.

## Neo4j Schema

### Media Labels (multi-label pattern)

Every media node carries `:Media` plus one or more sublabels:

```
:Media:Photo          — modern digital/phone image
:Media:Photo:Heritage — scanned/manually catalogued image
:Media:Video          — modern digital/phone video
:Media:Video:Heritage — film reel, VHS, home tape
:Media:Document       — scrapbook pages, yearbooks, school papers
:Media:Audio          — voice recordings, tapes
```

Additional `source` property for fine grain: `"phone"`, `"digital_camera"`, `"film_scan"`, `"vhs"`, `"reel"`, `"document_scan"`

**Key rules:**
- Always `MATCH (m:Media)` for cross-type queries (gallery, places, travel)
- Use sublabel for type-specific: `MATCH (m:Photo)` for images only, `MATCH (m:Video)` for videos only
- Face detection applies to `:Photo` AND `:Video` (frames extracted) — use `:Media` on APPEARS_IN targets
- `is_video` property is legacy — use `:Video` label instead
- `:Heritage` tagged via sidecar signals: `processor=HeritageProcessor` OR `heritage.context.type=family`

### Heritage Detection (from sidecars)

```python
# A media file is heritage if:
processor == "HeritageProcessor"          # old pipeline
OR heritage.context.type == "family"      # mpp-tagged
# NOT: context.type == "other" (mpp default, not real heritage)
```

Audio: `:Media:Heritage:Document:Audio` (tapes, interviews) with a web proxy
`/photos/__web/<path>.web.m4a`; optional `vocals` prop. Gated by `CAN_PLAY_AUDIO`.

### Other Node Types

```
:Person      — individuals (sex [renamed from gender], biography, bio_private, signature_light/dark)
:Collection  — scrapbooks, yearbooks, tapes… (type, private, story, nested via PART_OF)
:Album       — kind (manual/holiday/trip/journey/birthday/big_day/sporting_event), visibility
:Fact        — dated, sourced life details (Biography > Details)
:Place       — named spots: aliases, point, radius_m
:Group       — "Circles" in the UI
:Suggestion  — AI relationship suggestions
:Deleted     — soft-deleted media (label swapped from :Media; restorable from Admin → Trash)
```

`:Face`, `:Landmark`, `:Object` and `HAS_FACE`/`HAS_OBJECT` are junk written by
`mm process`'s Neo4j leg; the api never reads them (#121).

### Key Relationships

```
(Person)-[:APPEARS_IN {photo_path, face_index, crop_path, exclude_from_brain}]->(Media)
(Person)-[:PARENT_OF]->(Person)
(Person)-[:MARRIED_TO {marriage_date, marriage_date_precision, marriage_place,
                       ended, ended_date, ended_date_precision, ended_reason, ended_note}]->(Person)
                       # stored in BOTH directions on purpose
(Person)-[:KNOWS]->(Person)
(Person)-[:MEMBER_OF]->(Group)
(Person)-[:HAS_FACT]->(Fact)
(Person)-[:LIFE_STAGE {bucket}]->(Media)
(Person)-[:FAVORITED {at}]->(Media)
(Person)-[:CREATED_ALBUM]->(Album)-[:CONTAINS]->(Media)
(Media)-[:AT]->(Place)                 # computed by services/places.py
(Collection)-[:BELONGS_TO]->(Person)   # ownership
(Collection)-[:CONTAINS]->(Document)   # pages
(Collection)-[:PART_OF]->(Collection)  # nesting; privacy inherited up the chain
```

**Ownership vs appearance** — `BELONGS_TO` = who owns the whole collection;
`APPEARS_IN` on a Document = who is on that specific page. The scrapbook shows a
collection if the person owns it OR appears in any of its items.

### Documents — Source of Truth

`:Media:Document` nodes are the source of truth for collection pages. The
`/collections/{id}/items` endpoint reads the graph, not disk. **The api never
imports** — importers live in workshop:
`../workshop/services/media-archiver/import_heritage_docs.py` (scans),
`import_heritage_audio.py` (audio), `import_heritage_videos.py` (reels/VHS), and
`../workshop/services/graph-import/import_photos.py` (the only photo importer).
The old `/home/stephen/photo-intelligence/` paths are dead. People names in
sidecars must be canonical full DB names.

### Face Detection

Done by workshop (`../workshop/services/face-recognition/extract_faces.py`), not
the api. **GPU only**: it refuses to run on CPU unless `FACE_ALLOW_CPU=1`
(CPU is ~33× slower). After an NVIDIA driver upgrade, reboot. Detected faces
are never auto-assigned; the api offers guesses (`services/face_guess.py`,
floor 0.45 + margin 0.25) that need a human click.

## DB Access (dev)

There is one graph and one users DB, prod's, shared by www, staging and the
local dev api (since 2026-11-29 — root `CLAUDE.md` → "Database topology"):
- Graph `ourkin-graph`: bolt `bolt://localhost:7688` · browser `http://localhost:7475` (localhost only)
- Users DB: `ourkin_users_prod` on `ourkin-workers-db`
- Creds: `neo4j` / `${NEO4J_PASSWORD}`; `api/.env` points at both.

**Local dev edits the live archive.** Test destructive code against a
throwaway copy (load a `workshop/backups/nightly/graph-*.dump` into a scratch
container), never against 7688.

## Logging — required when adding endpoints

**See `LOGGING.md` (api/) for full conventions.** Quick rule:

- Every new mutation endpoint emits one `logger.bind(event="...", by=..., request_id=..., <subject_id>=...).info("...")` after the Cypher write succeeds.
- Bulk writes: `bulk_id = uuid.uuid4().hex[:12]` on the parent + per-item lines.
- Event names: `subject.verb` past tense (`person.created`, `face.assigned`).
- Reads: skip unless surprising / failing.
- After adding a new event name → add a row to the "What to log" table in `LOGGING.md` so Grafana's Edits Feed regex stays exhaustive.

Dashboards already wired: `localhost:3002` → folder *Ourkin* (API Live, Edits Feed, Face Activity, Errors). New events show up automatically — no Grafana edit needed unless adding a new event family prefix.

## Coming Next

See open issues on `OurKinFamily/app` (the primary tracker, even for api work).
High priority as of 2026-12-14: #127 permanent photo IDs, #121 junk nodes,
#117 video CLIP embeddings, #116 CLIP duplicates, #114 refile by trusted dates,
#101 bogus 2025-06-20 dates, #132 merge people.
