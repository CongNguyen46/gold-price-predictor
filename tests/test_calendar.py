from datetime import date

import pytest

from goldpred.calendar import next_session


@pytest.mark.parametrize(
    "d,n,expected",
    [
        (date(2026, 12, 24), 1, date(2026, 12, 28)),  # Christmas is a Friday
        (date(2026, 12, 31), 1, date(2027, 1, 4)),  # New Year's Day is a Friday
        (date(2026, 4, 2), 1, date(2026, 4, 6)),  # Good Friday 2026-04-03
        (date(2026, 12, 18), 1, date(2026, 12, 21)),  # plain Friday -> Monday
        (date(2026, 12, 17), 1, date(2026, 12, 18)),
        (date(2026, 1, 16), 1, date(2026, 1, 20)),  # MLK Day 2026-01-19
        (date(2026, 2, 13), 1, date(2026, 2, 17)),  # Presidents' Day 2026-02-16
        (date(2026, 5, 22), 1, date(2026, 5, 26)),  # Memorial Day 2026-05-25
        (date(2026, 6, 18), 1, date(2026, 6, 22)),  # Juneteenth 2026-06-19 (Fri)
        (date(2026, 7, 2), 1, date(2026, 7, 6)),  # July 4 (Sat) observed Fri 07-03
        (date(2026, 9, 4), 1, date(2026, 9, 8)),  # Labor Day 2026-09-07
        (date(2026, 11, 25), 1, date(2026, 11, 27)),  # Thanksgiving 2026-11-26
        (date(2026, 12, 22), 5, date(2026, 12, 30)),  # 23,24,28,29,30
    ],
)
def test_next_session_skips_weekends_and_us_exchange_holidays(d, n, expected):
    assert next_session(d, n) == expected


def test_new_year_on_saturday_is_not_observed_on_previous_friday():
    # 2028-01-01 is a Saturday: Friday 2027-12-31 is still a trading session.
    assert next_session(date(2027, 12, 30)) == date(2027, 12, 31)


def test_juneteenth_not_a_holiday_before_2022():
    assert next_session(date(2021, 6, 17)) == date(2021, 6, 18)


def test_default_n_is_one():
    assert next_session(date(2026, 12, 17)) == next_session(date(2026, 12, 17), 1)
