"""The users database (MariaDB): accounts, sessions, invites, permissions.

Separate from the Neo4j graph on purpose — a promote reloads the whole graph
from staging, and accounts must survive that. Design and schema live in
ourkin/AUTH-NOTES.md and db/maria/users/*.sql.

Plain PyMySQL, synchronous. FastAPI runs `def` endpoints in a thread pool, and
the async middleware hops to one with run_in_threadpool, so a query never
blocks the event loop. At family scale a connection per request is fine.
"""
from contextlib import contextmanager
from urllib.parse import unquote, urlparse

import pymysql
from pymysql.cursors import DictCursor

from app.config import settings


def _params() -> dict:
    url = settings.users_db_url
    if not url:
        raise RuntimeError("USERS_DB_URL is not set — sign-in needs the users database")
    u = urlparse(url)
    return dict(host=u.hostname, port=u.port or 3306, user=unquote(u.username or ""),
                password=unquote(u.password or ""), database=u.path.lstrip("/"),
                charset="utf8mb4", cursorclass=DictCursor, autocommit=False)


@contextmanager
def tx():
    """One transaction: commits if the block finishes, rolls back if it raises."""
    conn = pymysql.connect(**_params())
    try:
        with conn.cursor() as cur:
            yield cur
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def audit(cur, action: str, actor_id=None, target_user_id=None, before=None, after=None):
    """Append to the audit log (Core Rule 2: every access change keeps old and new)."""
    import json
    cur.execute(
        "INSERT INTO audit_log (actor_id, target_user_id, action, before_value, after_value, created_by)"
        " VALUES (%s, %s, %s, %s, %s, %s)",
        (actor_id, target_user_id, action,
         json.dumps(before) if before is not None else None,
         json.dumps(after) if after is not None else None,
         actor_id),
    )
