"""Cron schedules in local time."""
from datetime import datetime


def next_fire(expr: str, after: datetime, tz: str) -> datetime | None:
    """Return the first time after `after` at which the schedule fires.

    `after` is an aware datetime in any time zone. The result is strictly later, is
    aware, has the time zone ZoneInfo(tz) and has no seconds. Return None if
    the schedule never fires, such as "0 0 30 2 *".

    `expr` has five fields separated by spaces: minute (0-59), hour (0-23), day of the
    month (1-31), month (1-12 or JAN-DEC) and day of the week (0-7 or SUN-SAT, where
    both 0 and 7 are Sunday). Names ignore case. A field is a list, separated by
    commas, of these items:
      *        every value
      5        one value
      1-5      a range. The start may not be greater than the end, except for days
               of the week, where FRI-MON means Friday to Monday
      */15     every 15th value, counted from the smallest value of the field
      10-40/5  every 5th value of a range
      10/5     every 5th value from 10 to the largest value of the field
      L        in the day of the month only: the last day of the month
    Raise ValueError for anything else, including values out of range and a step of 0.

    If both the day of the month and the day of the week are restricted, the schedule
    fires on days that match either one. A field is unrestricted only if it is
    exactly "*". Otherwise both must match.

    Schedules follow the clock on the wall in `tz`:
      - A time that is skipped when clocks go forward fires at the first
        moment after the gap. If several skipped times match, or that moment
        matches as well, it fires only once.
      - A time that happens twice when clocks go back fires only the first time.
    """
    raise NotImplementedError
