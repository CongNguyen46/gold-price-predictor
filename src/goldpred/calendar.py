"""Approximate US exchange calendar for forecast target dates.

Dependency-free: built from pandas holiday rules. It is only used to label
``target_date``; scoring always uses the first actual close after
``as_of_date``, so an occasional calendar mismatch cannot mis-score a row.
"""

from datetime import date
from typing import ClassVar

import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    GoodFriday,
    Holiday,
    USLaborDay,
    USMartinLutherKingJr,
    USMemorialDay,
    USPresidentsDay,
    USThanksgivingDay,
    nearest_workday,
    sunday_to_monday,
)
from pandas.tseries.offsets import CustomBusinessDay


class USExchangeHolidayCalendar(AbstractHolidayCalendar):
    rules: ClassVar[list[Holiday]] = [
        # A Saturday New Year's Day is not moved back to Friday Dec 31.
        Holiday("New Year's Day", month=1, day=1, observance=sunday_to_monday),
        USMartinLutherKingJr,
        USPresidentsDay,
        GoodFriday,
        USMemorialDay,
        Holiday(
            "Juneteenth",
            month=6,
            day=19,
            start_date="2022-01-01",
            observance=nearest_workday,
        ),
        Holiday("Independence Day", month=7, day=4, observance=nearest_workday),
        USLaborDay,
        USThanksgivingDay,
        Holiday("Christmas Day", month=12, day=25, observance=nearest_workday),
    ]


SESSION = CustomBusinessDay(calendar=USExchangeHolidayCalendar())


def next_session(d: date, n: int = 1) -> date:
    """The ``n``-th US exchange session after ``d``."""
    return (pd.Timestamp(d) + n * SESSION).date()
