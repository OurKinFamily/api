"""Command-line tasks that must never be reachable from the web.

    venv/bin/python -m app.cli create-owner EMAIL PERSON_ID

Creates THE owner account — the one above every role and permission. There
can only ever be one, and only this command can make it. It has no password
yet: the command prints a one-hour link to choose one (the normal reset page).
"""
import argparse
import asyncio
import sys

from app.auth.secrets import new_token
from app.config import settings
from app.db.users import audit, tx


async def _person_name(person_id: str) -> str | None:
    from app.db.neo4j import close_driver, get_session, init_driver
    await init_driver()
    try:
        async with get_session() as s:
            rec = await (await s.run("MATCH (p:Person {id: $id}) RETURN p.name AS name", id=person_id)).single()
        return rec["name"] if rec else None
    finally:
        await close_driver()


def create_owner(email: str, person_id: str) -> None:
    email = email.strip().lower()
    name = asyncio.run(_person_name(person_id))
    if not name:
        sys.exit(f"No Person with id {person_id} in the graph — the owner must be someone in the tree.")
    raw, digest = new_token()
    with tx() as cur:
        cur.execute("SELECT email FROM users WHERE is_owner = 1")
        existing = cur.fetchone()
        if existing:
            sys.exit(f"There is already an owner ({existing['email']}). There can only be one.")
        cur.execute("SELECT 1 FROM users WHERE email = %s", (email,))
        if cur.fetchone():
            sys.exit(f"{email} already has an account.")
        cur.execute("SELECT UUID() AS id")
        uid = cur.fetchone()["id"]
        cur.execute("INSERT INTO users (id, email, person_id, is_owner) VALUES (%s, %s, %s, 1)",
                    (uid, email, person_id))
        cur.execute("INSERT INTO password_resets (token_hash, user_id, expires_at, created_by)"
                    " VALUES (%s, %s, NOW(6) + INTERVAL 1 HOUR, %s)", (digest, uid, uid))
        audit(cur, "owner_created", actor_id=None, target_user_id=uid,
              after={"email": email, "person_id": person_id})
    print(f"Owner account created for {name} <{email}>.")
    print(f"Choose a password within the hour: {settings.app_base_url}/auth/reset-password/{raw}")


def main():
    ap = argparse.ArgumentParser(prog="python -m app.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-owner", help="create the one owner account")
    c.add_argument("email")
    c.add_argument("person_id", help="the owner's Person.id in the graph")
    a = ap.parse_args()
    if a.cmd == "create-owner":
        create_owner(a.email, a.person_id)


if __name__ == "__main__":
    main()
