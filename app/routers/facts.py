"""Life facts: dated, sourced details about a person (Stephen, 2026-12-08).

A job, a home, military service, schooling, an arrival, a church, what a draft
card says they looked like — each is its own (:Fact) node hanging off the
person, with a date (and precision), an optional end date, a place, and the
record it came from. One structure for all of them, so a person's details read
as a timeline: Harry was a machinist in 1910 and a foreman in 1920, not just
"a foreman".

    (:Person)-[:HAS_FACT]->(:Fact {id, type, value, detail, date, date_precision,
                                   end_date, end_date_precision, place,
                                   source_path, source_note, confidence,
                                   created_at})

source_path is the path of a Media node (a census page, a draft card) when the
fact came from something in the archive.

Every change is recorded with a {"kind": "facts"} scope (person_history), so it
shows in Edits and can be undone like any other person change (Core Rule 2).
Each action has its own flag (Core Rule 1). Living people's facts — where they
live, what they do — are hidden from anyone without CAN_VIEW_LIVING_DETAILS.
"""
import uuid
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, field_validator

from app.db.neo4j import get_session
from app.deps import can, require
from app.log import logger
from app.services import person_history

router = APIRouter(prefix="/people", tags=["facts"])

FactType = Literal[
    "occupation",      # a job or trade, with employer in detail
    "residence",       # where they lived (street address in detail)
    "military",        # service, draft registration, unit
    "education",       # school, grade reached, degree
    "immigration",     # arrival / departure: ship, port
    "naturalization",  # citizenship
    "religion",        # church, parish, faith
    "physical",        # height, build, eyes, hair — usually from a draft card
    "language",        # mother tongue, languages spoken
    "heritage",        # origin / ethnicity
    "organization",    # lodges, unions, societies, bands
    "cause_of_death",
    "other",
]
FACT_TYPES = list(FactType.__args__)
Precision = Literal["day", "month", "year", "decade"]
Confidence = Literal["confirmed", "probable", "possible"]


class FactIn(BaseModel):
    type: FactType
    value: str
    detail: Optional[str] = None
    date: Optional[str] = None
    date_precision: Optional[Precision] = None
    end_date: Optional[str] = None
    end_date_precision: Optional[Precision] = None
    place: Optional[str] = None
    source_path: Optional[str] = None
    source_note: Optional[str] = None
    confidence: Confidence = "probable"

    @field_validator("value")
    @classmethod
    def _value_not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("value can't be blank")
        return v


FIELDS = list(FactIn.model_fields)


def _scope(person_id: str, fact_id: str) -> dict:
    return {"kind": "facts", "person": person_id, "ids": [fact_id]}


def _ctx(request: Request) -> dict:
    return {"by": getattr(request.state, "user_email", None),
            "request_id": getattr(request.state, "request_id", None)}


@router.get("/{person_id}/facts", dependencies=[require("CAN_VIEW_PEOPLE"), require("CAN_VIEW_FACTS")])
async def list_facts(person_id: str, request: Request):
    async with get_session() as session:
        person = await (await session.run(
            "MATCH (p:Person {id: $id}) RETURN p.is_living AS living", id=person_id)).single()
        if not person:
            raise HTTPException(404, "Person not found")
        if person["living"] and not can(request, "CAN_VIEW_LIVING_DETAILS"):
            return {"facts": [], "hidden": True, "types": FACT_TYPES}
        rows = await (await session.run(
            """
            MATCH (:Person {id: $id})-[:HAS_FACT]->(f:Fact)
            OPTIONAL MATCH (m:Media {path: f.source_path})
            RETURN properties(f) AS f, coalesce(m.title, m.filename) AS source_title,
                   m.thumbnail_path AS source_thumb
            ORDER BY f.date IS NULL, f.date, f.type, f.created_at
            """, id=person_id)).data()
    facts = []
    for r in rows:
        f = person_history._plain_props(dict(r["f"]))
        f["source_title"] = r["source_title"]
        f["source_thumb"] = r["source_thumb"]
        facts.append(f)
    return {"facts": facts, "hidden": False, "types": FACT_TYPES}


@router.post("/{person_id}/facts", status_code=201, dependencies=[require("CAN_ADD_FACTS")])
async def add_fact(person_id: str, body: FactIn, request: Request):
    fact_id = str(uuid.uuid4())
    scope = _scope(person_id, fact_id)
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        rec = await (await session.run(
            """
            MATCH (p:Person {id: $pid})
            CREATE (p)-[:HAS_FACT]->(f:Fact {id: $fid})
            SET f += $props, f.created_at = toString(datetime())
            RETURN p.name AS name
            """, pid=person_id, fid=fact_id, props=body.model_dump())).single()
        if not rec:
            raise HTTPException(404, "Person not found")
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, person_id, "fact_add", scope, before, after,
                                name=rec["name"], fact_type=body.type, value=body.value)
    logger.bind(event="fact.created", person_id=person_id, fact_id=fact_id,
                fact_type=body.type, **_ctx(request)).info("fact created")
    return {"id": fact_id, **body.model_dump()}


@router.patch("/{person_id}/facts/{fact_id}", dependencies=[require("CAN_EDIT_FACTS")])
async def edit_fact(person_id: str, fact_id: str, body: FactIn, request: Request):
    scope = _scope(person_id, fact_id)
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        if not before["facts"]:
            raise HTTPException(404, "Fact not found")
        rec = await (await session.run(
            """
            MATCH (p:Person {id: $pid})-[:HAS_FACT]->(f:Fact {id: $fid})
            SET f += $props RETURN p.name AS name
            """, pid=person_id, fid=fact_id, props=body.model_dump())).single()
        after = await person_history.snapshot(session, scope)
    await person_history.record(request, person_id, "fact_edit", scope, before, after,
                                name=rec["name"], fact_type=body.type, value=body.value)
    logger.bind(event="fact.updated", person_id=person_id, fact_id=fact_id,
                fact_type=body.type, **_ctx(request)).info("fact updated")
    return {"id": fact_id, **body.model_dump()}


@router.delete("/{person_id}/facts/{fact_id}", status_code=204, dependencies=[require("CAN_DELETE_FACTS")])
async def delete_fact(person_id: str, fact_id: str, request: Request):
    scope = _scope(person_id, fact_id)
    async with get_session() as session:
        before = await person_history.snapshot(session, scope)
        if not before["facts"]:
            raise HTTPException(404, "Fact not found")
        rec = await (await session.run(
            """
            MATCH (p:Person {id: $pid})-[:HAS_FACT]->(f:Fact {id: $fid})
            WITH p.name AS name, f DETACH DELETE f RETURN name
            """, pid=person_id, fid=fact_id)).single()
        after = await person_history.snapshot(session, scope)
    old = before["facts"][0]
    await person_history.record(request, person_id, "fact_delete", scope, before, after,
                                name=rec["name"], fact_type=old.get("type"), value=old.get("value"))
    logger.bind(event="fact.deleted", person_id=person_id, fact_id=fact_id,
                **_ctx(request)).info("fact deleted")
