"""Regression: a photo whose timestamp was stored as a Neo4j DateTime came
back to the app as {"_DateTime__date": …}, and the person-page grid crashed
calling .slice() on it (prod, 2026-11-29)."""
import pytz
from fastapi.encoders import jsonable_encoder
from neo4j.time import Date, DateTime

import app.db.neo4j  # noqa: F401 — registers the encoders


def test_a_neo4j_datetime_is_sent_as_iso_text():
    d = DateTime(2022, 10, 31, 9, 12, 42, tzinfo=pytz.utc)
    out = jsonable_encoder({"timestamp": d})["timestamp"]
    assert isinstance(out, str) and out.startswith("2022-10-31T09:12:42")


def test_a_neo4j_date_is_sent_as_iso_text():
    assert jsonable_encoder({"d": Date(1952, 7, 22)}) == {"d": "1952-07-22"}
