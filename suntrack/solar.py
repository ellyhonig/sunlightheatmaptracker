"""Daylight window helpers built on astral."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from astral import LocationInfo
from astral.sun import sun

from .config import LocationConfig


def daylight_window(loc: LocationConfig, day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """Return (start, end) tz-aware datetimes for capturing on `day`.

    Applies the configured offsets so we skip the low, glare-heavy sun right at
    sunrise/sunset when shadows are unreliable.
    """
    tz = ZoneInfo(loc.timezone)
    info = LocationInfo(latitude=loc.latitude, longitude=loc.longitude, timezone=loc.timezone)
    s = sun(info.observer, date=day, tzinfo=tz)
    start = s["sunrise"] + dt.timedelta(minutes=loc.start_offset_min)
    end = s["sunset"] + dt.timedelta(minutes=loc.end_offset_min)
    return start, end


def now_local(loc: LocationConfig) -> dt.datetime:
    return dt.datetime.now(ZoneInfo(loc.timezone))


def is_daylight(loc: LocationConfig, when: dt.datetime | None = None) -> bool:
    when = when or now_local(loc)
    start, end = daylight_window(loc, when.date())
    return start <= when <= end
