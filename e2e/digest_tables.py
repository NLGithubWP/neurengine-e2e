"""Print a rounding-tolerant digest of whole tables, to check that the base and NeurEngine
configurations built identical data.
usage: python digest_tables.py <db> <table> [<table> ...]"""
import hashlib
import sys
from decimal import Decimal

import psycopg2


def _norm(v) -> str:
    if isinstance(v, (float, Decimal)):
        return f"{float(v):.6g}"
    return str(v)


def digest(rows) -> str:
    lines = sorted("|".join(_norm(v) for v in r) for r in rows)
    return hashlib.md5("\n".join(lines).encode()).hexdigest()[:12]


db, tables = sys.argv[1], sys.argv[2:]
cur = psycopg2.connect(host="127.0.0.1", port=5432, user="neurdb", dbname=db).cursor()
for t in tables:
    cur.execute(f"SELECT * FROM {t}")
    rows = cur.fetchall()
    print(f"DIGEST,{db},{t},{len(rows)},{digest(rows)}", flush=True)
