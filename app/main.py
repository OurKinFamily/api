from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.config import settings
from app.db.neo4j import init_driver, close_driver
from app.log import logger
from app.middleware.auth import AuthMiddleware
from app.middleware.request_log import RequestLogMiddleware
from app.middleware.session import SessionMiddleware
from app.routers import auth, users_admin, permissions_admin
from app.routers import people, media, jobs, gallery, faces, admin, places, groups, suggestions, heritage, me, albums, search, changes, face_tags, facts


@asynccontextmanager
def check_own_auth() -> None:
    """With Cloudflare Access gone, the users DB is the only lock. A deployed
    stack (REQUIRE_OWN_AUTH=1) without it must not start in the open mode."""
    if settings.require_own_auth and not settings.users_db_url:
        raise RuntimeError("REQUIRE_OWN_AUTH is set but USERS_DB_URL is not — refusing to start open.")


async def lifespan(app: FastAPI):
    logger.info("api.starting")
    check_own_auth()
    await init_driver()
    logger.info("api.ready")
    yield
    await close_driver()
    logger.info("api.stopped")


app = FastAPI(title="ourkin API", lifespan=lifespan)

# Order matters: RequestLog wraps AuthMiddleware so we get a log line even
# when auth rejects. AuthMiddleware runs first chronologically because
# Starlette walks middleware in reverse-add order.
app.add_middleware(AuthMiddleware)
app.add_middleware(RequestLogMiddleware)
# Added last so it runs first: everything after it knows who is signed in.
app.add_middleware(SessionMiddleware)

app.include_router(auth.router)
app.include_router(users_admin.router)
app.include_router(permissions_admin.router)
app.include_router(people.router)
app.include_router(media.router)
app.include_router(jobs.router)
app.include_router(gallery.router)
app.include_router(face_tags.router)
app.include_router(faces.router)
app.include_router(admin.router)
app.include_router(places.router)
app.include_router(groups.router)
app.include_router(suggestions.router)
app.include_router(heritage.router)
app.include_router(me.router)
app.include_router(albums.router)
app.include_router(search.router)
app.include_router(changes.router)
app.include_router(facts.router)
