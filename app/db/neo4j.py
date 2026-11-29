from contextlib import asynccontextmanager

from fastapi.encoders import ENCODERS_BY_TYPE
from neo4j import AsyncGraphDatabase
from neo4j.time import Date, DateTime, Duration, Time

from app.config import settings

# Neo4j's own date types reach a response whenever a property was written as
# a temporal instead of a string (seven photo timestamps were, 2026-11, and
# the gallery crashed on them). FastAPI would serialise one as its private
# fields — {"_DateTime__date": …} — so send ISO text instead, like every
# other date the api returns.
for _t in (Date, DateTime, Time):
    ENCODERS_BY_TYPE[_t] = lambda v: v.iso_format()
ENCODERS_BY_TYPE[Duration] = str

driver = None


def get_driver():
    return driver


async def init_driver():
    global driver
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password)
    )


async def close_driver():
    global driver
    if driver:
        await driver.close()


@asynccontextmanager
async def get_session():
    async with driver.session() as session:
        yield session
