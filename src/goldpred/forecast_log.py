"""Hash-chained, append-only forecast log.

The CSV format is permanent: existing bytes must never change. Values are
written exactly as the caller-supplied strings (never re-formatted), with a
fixed column order and "\\n" line endings.
"""

import csv
import hashlib
import io
import re
from datetime import date
from pathlib import Path

import pandas as pd

LOG_COLUMNS = [
    "run_utc",
    "as_of_date",
    "target_date",
    "horizon",
    "model",
    "model_version",
    "pred_return",
    "pred_price",
    "last_close",
    "git_sha",
    "prev_hash",
    "row_hash",
]
GENESIS_HASH = "0" * 64
_CALLER_COLUMNS = LOG_COLUMNS[:-2]
_KEY = ("as_of_date", "model", "horizon")


class ChainError(RuntimeError):
    """The log's hash chain is broken."""


def _row_hash(row: dict[str, str]) -> str:
    payload = "|".join(row[c] for c in LOG_COLUMNS[:-1])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_log(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS, dtype=str)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def verify_chain(log: pd.DataFrame) -> None:
    if list(log.columns) != LOG_COLUMNS:
        raise ChainError(f"unexpected header: {list(log.columns)}")
    expected_prev = GENESIS_HASH
    for i, rec in enumerate(log[LOG_COLUMNS].to_dict("records")):
        if rec["prev_hash"] != expected_prev:
            raise ChainError(f"row {i}: prev_hash does not match previous row_hash")
        if rec["row_hash"] != _row_hash(rec):
            raise ChainError(f"row {i}: row_hash does not match row contents")
        expected_prev = rec["row_hash"]


def last_as_of(log: pd.DataFrame) -> date | None:
    if log.empty:
        return None
    return date.fromisoformat(log["as_of_date"].max())


def append_rows(path: Path, rows: list[dict[str, str]]) -> int:
    path = Path(path)
    for row in rows:
        if set(row) != set(_CALLER_COLUMNS):
            raise ValueError(
                f"row keys must be exactly {_CALLER_COLUMNS}, got {sorted(row)}"
            )
        if not all(isinstance(v, str) for v in row.values()):
            raise ValueError("all row values must be strings")
        if any(c in v for v in row.values() for c in "|\n\r"):
            raise ValueError("row values must not contain '|' or newlines")
        for field in ("as_of_date", "target_date"):
            try:
                ok = date.fromisoformat(row[field]).isoformat() == row[field]
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{field} must be an ISO date, got {row[field]!r}")
        if not re.fullmatch(r"[1-9][0-9]*", row["horizon"]):
            raise ValueError(f"horizon must be a positive integer, got {row['horizon']!r}")

    log = read_log(path)
    verify_chain(log)
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                raise ChainError("log does not end with a newline; refusing to append")

    seen = {tuple(k) for k in log[list(_KEY)].itertuples(index=False, name=None)}
    prev = log["row_hash"].iloc[-1] if len(log) else GENESIS_HASH
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if not path.exists() or path.stat().st_size == 0:
        writer.writerow(LOG_COLUMNS)

    written = 0
    for row in rows:
        key = tuple(row[c] for c in _KEY)
        if key in seen:
            continue
        seen.add(key)
        full = {**row, "prev_hash": prev}
        full["row_hash"] = _row_hash(full)
        writer.writerow([full[c] for c in LOG_COLUMNS])
        prev = full["row_hash"]
        written += 1

    if written:
        with open(path, "a", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
    return written
