from datetime import date

import pytest

from goldpred.forecast_log import (
    GENESIS_HASH,
    LOG_COLUMNS,
    ChainError,
    append_rows,
    last_as_of,
    read_log,
    verify_chain,
)


def make_row(as_of="2026-12-16", model="ridge", horizon="1", price="2650.1234"):
    return {
        "run_utc": "2026-12-17T06:00:00Z",
        "as_of_date": as_of,
        "target_date": "2026-12-17",
        "horizon": horizon,
        "model": model,
        "model_version": "v1",
        "pred_return": "0.00123456",
        "pred_price": price,
        "last_close": "2647.0000",
        "git_sha": "abc1234",
    }


def test_append_creates_file_and_valid_chain(tmp_path):
    path = tmp_path / "log.csv"
    n = append_rows(path, [make_row(model="ridge"), make_row(model="naive")])
    assert n == 2
    log = read_log(path)
    assert list(log.columns) == LOG_COLUMNS
    assert len(log) == 2
    assert log["prev_hash"].iloc[0] == GENESIS_HASH
    assert log["prev_hash"].iloc[1] == log["row_hash"].iloc[0]
    verify_chain(log)
    assert path.read_text().splitlines()[0] == ",".join(LOG_COLUMNS)
    assert "\r" not in path.read_text()
    # values are written verbatim
    assert log["pred_return"].iloc[0] == "0.00123456"
    assert last_as_of(log) == date(2026, 12, 16)


def test_append_is_idempotent_for_same_key(tmp_path):
    path = tmp_path / "log.csv"
    assert append_rows(path, [make_row()]) == 1
    lines = path.read_text().splitlines()
    assert append_rows(path, [make_row(price="9999.0000")]) == 0
    assert path.read_text().splitlines() == lines


def test_duplicates_within_batch_written_once(tmp_path):
    path = tmp_path / "log.csv"
    assert append_rows(path, [make_row(), make_row()]) == 1
    assert len(read_log(path)) == 1


def test_existing_bytes_are_never_rewritten(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row(as_of="2026-12-15")])
    before = path.read_bytes()
    assert append_rows(path, [make_row(as_of="2026-12-16")]) == 1
    after = path.read_bytes()
    assert after[: len(before)] == before
    assert len(after) > len(before)
    verify_chain(read_log(path))


def test_verify_chain_detects_edited_value(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row(as_of="2026-12-15"), make_row(as_of="2026-12-16")])
    path.write_text(path.read_text().replace("2650.1234", "2651.1234", 1))
    with pytest.raises(ChainError):
        verify_chain(read_log(path))


def test_verify_chain_detects_deleted_row(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(
        path,
        [make_row(as_of=d) for d in ("2026-12-14", "2026-12-15", "2026-12-16")],
    )
    lines = path.read_text().splitlines(keepends=True)
    del lines[2]  # drop the middle data row
    path.write_text("".join(lines))
    with pytest.raises(ChainError):
        verify_chain(read_log(path))


def test_verify_chain_detects_reordered_rows(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row(as_of="2026-12-15"), make_row(as_of="2026-12-16")])
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join([lines[0], lines[2], lines[1]]))
    with pytest.raises(ChainError):
        verify_chain(read_log(path))


def test_append_refuses_when_chain_broken(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row()])
    path.write_text(path.read_text().replace("2650.1234", "1.0000"))
    before = path.read_bytes()
    with pytest.raises(ChainError):
        append_rows(path, [make_row(as_of="2026-12-17")])
    assert path.read_bytes() == before


@pytest.mark.parametrize("mutate", ["missing", "extra", "hash"])
def test_append_rejects_bad_keys_without_writing(tmp_path, mutate):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row()])
    before = path.read_bytes()
    bad = make_row(as_of="2026-12-17")
    if mutate == "missing":
        del bad["git_sha"]
    elif mutate == "extra":
        bad["bogus"] = "x"
    else:
        bad["row_hash"] = "x"
    with pytest.raises(ValueError):
        append_rows(path, [make_row(as_of="2026-12-18"), bad])
    assert path.read_bytes() == before


def test_missing_file_reads_empty_and_verifies(tmp_path):
    log = read_log(tmp_path / "nope.csv")
    assert list(log.columns) == LOG_COLUMNS
    assert len(log) == 0
    verify_chain(log)
    assert last_as_of(log) is None


@pytest.mark.parametrize("bad", ["a|b", "a\nb", "a\rb"])
def test_rejects_pipe_and_newlines_in_values(tmp_path, bad):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row()])
    before = path.read_bytes()
    with pytest.raises(ValueError):
        append_rows(path, [make_row(as_of="2026-12-17", model=bad)])
    assert path.read_bytes() == before


def test_refuses_append_when_trailing_newline_missing(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row()])
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    before = path.read_bytes()
    with pytest.raises(ChainError):
        append_rows(path, [make_row(as_of="2026-12-17")])
    assert path.read_bytes() == before


def test_append_to_empty_file_writes_header_and_valid_chain(tmp_path):
    path = tmp_path / "log.csv"
    path.write_bytes(b"")
    assert append_rows(path, [make_row()]) == 1
    assert path.read_text().splitlines()[0] == ",".join(LOG_COLUMNS)
    verify_chain(read_log(path))


def test_rejects_unexpected_header(tmp_path):
    path = tmp_path / "log.csv"
    append_rows(path, [make_row()])
    text = path.read_text()
    path.write_text(text.replace("run_utc,as_of_date", "as_of_date,run_utc", 1))
    with pytest.raises(ChainError):
        verify_chain(read_log(path))
    with pytest.raises(ChainError):
        append_rows(path, [make_row(as_of="2026-12-17")])
    path.write_text(text.replace("row_hash\n", "row_hash,extra\n", 1))
    with pytest.raises(ChainError):
        verify_chain(read_log(path))


@pytest.mark.parametrize(
    "field,value",
    [
        ("as_of_date", "2026-13-01"),
        ("as_of_date", "20261216"),
        ("target_date", "17/12/2026"),
        ("horizon", "0"),
        ("horizon", "01"),
        ("horizon", "1.0"),
        ("horizon", ""),
    ],
)
def test_rejects_non_iso_dates_and_bad_horizon(tmp_path, field, value):
    path = tmp_path / "log.csv"
    row = make_row()
    row[field] = value
    with pytest.raises(ValueError):
        append_rows(path, [row])
    assert not path.exists()
