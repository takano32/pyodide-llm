"""Unit tests for built-in datetime tool timezone & fixed-clock injection (T2857)."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "python"))

from engine.tool_calling import ToolCall, ToolRegistry
from engine.tools import get_current_datetime, register_datetime_tool


def test_fixed_now_formats_utc_and_local_iana_timezones() -> None:
    fixed = dt.datetime(2026, 12, 13, 14, 30, 45, tzinfo=dt.UTC)

    utc_res = get_current_datetime("UTC", fixed_now=fixed)
    assert utc_res["ok"] is True
    assert utc_res["iso"] == "2026-12-13T14:30:45+00:00"
    assert utc_res["date"] == "2026-12-13"
    assert utc_res["time"] == "14:30:45"
    assert utc_res["timezone"] == "UTC"
    assert utc_res["utc_offset"] == "+00:00"
    assert utc_res["weekday"] == "Sunday"
    assert utc_res["unix_timestamp"] == int(fixed.timestamp())

    jst_res = get_current_datetime(local_tz="Asia/Tokyo", fixed_now=fixed)
    assert jst_res["ok"] is True
    assert jst_res["iso"] == "2026-12-13T23:30:45+09:00"
    assert jst_res["date"] == "2026-12-13"
    assert jst_res["time"] == "23:30:45"
    assert jst_res["timezone"] == "Asia/Tokyo"
    assert jst_res["utc_offset"] == "+09:00"


def test_fixed_now_accepts_naive_datetime_and_iso_strings() -> None:
    naive = dt.datetime(2026, 7, 15, 16, 0, 0)
    ny_summer = get_current_datetime(tz="America/New_York", fixed_now=naive)
    assert ny_summer["ok"] is True
    assert ny_summer["iso"] == "2026-07-15T12:00:00-04:00"
    assert ny_summer["utc_offset"] == "-04:00"

    ny_winter = get_current_datetime(timezone="America/New_York", fixed_now="2026-01-15T16:00:00Z")
    assert ny_winter["ok"] is True
    assert ny_winter["iso"] == "2026-01-15T11:00:00-05:00"
    assert ny_winter["utc_offset"] == "-05:00"


def test_now_fn_injection_is_deterministic_and_environment_independent() -> None:
    calls = 0

    def fake_clock() -> dt.datetime:
        nonlocal calls
        calls += 1
        return dt.datetime(2026, 12, 13, 0, 0, 0, tzinfo=dt.UTC) + dt.timedelta(minutes=calls)

    res1 = get_current_datetime("local", local_tz="Asia/Tokyo", now_fn=fake_clock)
    res2 = get_current_datetime(None, local_tz="Asia/Tokyo", now_fn=fake_clock)

    assert calls == 2
    assert res1["ok"] is True
    assert res2["ok"] is True
    assert res1["iso"] == "2026-12-13T09:01:00+09:00"
    assert res2["iso"] == "2026-12-13T09:02:00+09:00"


def test_explicit_tz_overrides_local_tz_and_supports_offsets() -> None:
    fixed = "2026-12-13T12:00:00Z"

    res_override = get_current_datetime("Europe/London", local_tz="Asia/Tokyo", fixed_now=fixed)
    assert res_override["ok"] is True
    assert res_override["timezone"] == "Europe/London"
    assert res_override["utc_offset"] == "+00:00"

    res_offset = get_current_datetime("+05:30", fixed_now=fixed)
    assert res_offset["ok"] is True
    assert res_offset["time"] == "17:30:00"
    assert res_offset["utc_offset"] == "+05:30"

    res_jst_alias = get_current_datetime("JST", fixed_now=fixed)
    assert res_jst_alias["ok"] is True
    assert res_jst_alias["utc_offset"] == "+09:00"


def test_invalid_timezone_and_invalid_clock_return_structured_error() -> None:
    bad_tz = get_current_datetime("Mars/Olympus_Mons", fixed_now="2026-12-13T12:00:00Z")
    assert bad_tz["ok"] is False
    assert bad_tz["iso"] == ""
    assert "unknown or invalid timezone" in bad_tz["error"].lower()

    bad_offset = get_current_datetime("+25:00", fixed_now="2026-12-13T12:00:00Z")
    assert bad_offset["ok"] is False
    assert "out of range" in bad_offset["error"].lower()

    bad_clock = get_current_datetime("UTC", fixed_now="not-an-iso-timestamp")
    assert bad_clock["ok"] is False
    assert "invalid clock timestamp" in bad_clock["error"].lower()


def test_register_datetime_tool_in_tool_registry() -> None:
    fixed = dt.datetime(2026, 12, 13, 14, 0, 0, tzinfo=dt.UTC)
    reg = register_datetime_tool(ToolRegistry(), default_tz="Asia/Tokyo", fixed_now=fixed)

    local_call = reg.execute(ToolCall("dt1", "current_datetime", {}))
    assert local_call.ok
    assert local_call.output["ok"] is True
    assert local_call.output["timezone"] == "Asia/Tokyo"
    assert local_call.output["iso"] == "2026-12-13T23:00:00+09:00"

    utc_call = reg.execute(ToolCall("dt2", "current_datetime", {"tz": "UTC"}))
    assert utc_call.ok
    assert utc_call.output["ok"] is True
    assert utc_call.output["timezone"] == "UTC"
    assert utc_call.output["iso"] == "2026-12-13T14:00:00+00:00"

    err_call = reg.execute(ToolCall("dt3", "current_datetime", {"tz": "Invalid/Zone"}))
    assert err_call.ok
    assert err_call.output["ok"] is False
    assert err_call.output["error"]
