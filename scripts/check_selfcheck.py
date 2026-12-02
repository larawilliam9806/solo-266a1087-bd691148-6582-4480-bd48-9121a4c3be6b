#!/usr/bin/env python3
"""Live self-check for the 时差核查 (difference check) feature.

Usage:

    python scripts/check_selfcheck.py [BASE_URL]

Defaults to http://127.0.0.1:8000 (the same app `docker compose up` serves).
The script drives the real HTTP API and real in-process UDP sample sources;
it mutates the source knobs and restores the default posture at the end.

Covered scenarios:

  0. the demo page contains the check UI;
  1. default posture (primary 0 s, secondary -2 s) with tolerance +/-1 s
     -> status ``exceeded`` (两源时差超限), including the alias route;
  2. secondary aligned to 0 s with tolerance +/-0.5 s -> ``pass`` (达标);
  3. secondary at -0.6 s with 0.8 s delay stretches the asymmetric range across
     the -0.5 s tolerance edge -> ``undetermined`` (无法判定);
  4. primary stopped -> ``retry`` with a timeout reason (请重测);
  5. a source setting is changed (and changed back) while a check round is in
     flight -> ``retry`` with a configuration-change reason.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request


BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


class Failure(Exception):
    pass


def request(path: str, method: str = "GET", body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        raw = urllib.request.urlopen(req, timeout=15)
        return json.load(raw), raw.status
    except urllib.error.HTTPError as exc:
        return json.load(exc), exc.code


def configure(name: str, **knobs) -> dict:
    body = {
        "skew_seconds": knobs.get("skew_seconds"),
        "delay_seconds": knobs.get("delay_seconds"),
        "stopped": knobs.get("stopped"),
    }
    # The API treats None as "leave unchanged"; only send provided knobs.
    body = {k: v for k, v in body.items() if v is not None}
    data, code = request(f"/api/source/{name}", "POST", body)
    assert code == 200, (name, code, data)
    return data


def check(tolerance: float, path: str = "/api/difference-check") -> dict:
    data, code = request(path, "POST", {"tolerance_seconds": tolerance})
    assert code == 200, (code, data)
    return data


def ms_range(d: dict) -> str:
    if d.get("delta_low") is None:
        return "<no range>"
    return (
        f"[{d['delta_low'] * 1000:+.1f}, {d['delta_high'] * 1000:+.1f}] ms "
        f"(mid {d['delta_mid'] * 1000:+.1f})"
    )


def main() -> int:
    failures: list[str] = []

    def step(name: str, fn) -> None:
        try:
            detail = fn()
            print(f"PASS  {name}" + (f"  -> {detail}" if detail else ""))
        except Exception as exc:  # noqa: BLE001 - report every scenario
            failures.append(name)
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")

    # Make sure we start from the documented default posture.
    configure("primary", skew_seconds=0.0, delay_seconds=0.0, stopped=False)
    configure("secondary", skew_seconds=-2.0, delay_seconds=0.0, stopped=False)

    def page_ui() -> str:
        with urllib.request.urlopen(BASE + "/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        for needle in ("时差核查", "容许最大时差", "/api/difference-check", "发起核查"):
            assert needle in html, f"page missing {needle!r}"
        return "check card present"

    def exceeded_default() -> str:
        d = check(1.0)
        print("       ", d["status"], d["label"], ms_range(d))
        print("       ", d["message"])
        assert d["status"] == "exceeded", d
        assert d["delta_high"] < -1.0, ms_range(d)
        # The compatibility alias must behave identically.
        alias = check(1.0, path="/api/check/difference")
        assert alias["status"] == "exceeded", alias
        return f"range {ms_range(d)}"

    def pass_aligned() -> str:
        configure("secondary", skew_seconds=0.0, delay_seconds=0.0, stopped=False)
        d = check(0.5)
        print("       ", d["status"], d["label"], ms_range(d))
        assert d["status"] == "pass", d["message"]
        assert d["delta_low"] >= -0.5 and d["delta_high"] <= 0.5
        return ms_range(d)

    def undetermined_partial_overlap() -> str:
        timeout = request("/api/state")[0]["gateway"]["probe_timeout"]
        delay = min(0.8, max(0.3, timeout * 0.8))
        configure("secondary", skew_seconds=-0.6, delay_seconds=delay)
        d = check(0.5)
        print("        delay=", delay, d["status"], d["label"], ms_range(d))
        print("       ", d["message"])
        assert d["status"] == "undetermined", d
        assert d["delta_low"] < -0.5 < d["delta_high"], ms_range(d)
        return ms_range(d)

    def timeout_retry() -> str:
        configure("primary", stopped=True)
        d = check(1.0)
        print("       ", d["status"], d["label"], "| reasons:", d["reasons"])
        assert d["status"] == "retry", d
        assert d["primary"]["ok"] is False
        assert any("超时" in r for r in d["reasons"]), d["reasons"]
        return "primary timeout reported"

    def config_change_mid_check() -> str:
        # Stretch the round with a near-timeout delay on the secondary so the
        # configuration change lands inside the acceptance->result window.
        configure("primary", stopped=False, skew_seconds=0.0, delay_seconds=0.0)
        timeout = request("/api/state")[0]["gateway"]["probe_timeout"]
        stretch = min(0.6, timeout * 0.6)
        configure("secondary", skew_seconds=-2.0, delay_seconds=stretch, stopped=False)

        box: dict = {}

        def worker() -> None:
            box["d"] = check(1.0)

        thread = threading.Thread(target=worker, daemon=True)
        started_at = time.monotonic()
        thread.start()
        time.sleep(max(0.15, stretch * 0.3))
        # Change the primary twice, ending back at the original value: the
        # revision counter must still flag the window as dirty.
        configure("primary", skew_seconds=0.3)
        configure("primary", skew_seconds=0.0)
        thread.join(timeout=15)
        assert not thread.is_alive(), "check request did not return"
        d = box["d"]
        print("        waited %.2fs; status=%s label=%s" % (time.monotonic() - started_at, d["status"], d["label"]))
        print("        reasons:", d["reasons"])
        print("        revisions:", d["revisions_before"], "->", d["revisions_after"],
              "changed:", d["changed_sources"])
        assert d["status"] == "retry", d
        assert "primary" in d["changed_sources"], d["changed_sources"]
        assert d["revisions_before"] != d["revisions_after"]
        assert any("设置被修改" in r for r in d["reasons"]), d["reasons"]
        return "mid-check change (reverted) -> retry"

    try:
        step("0. page exposes the difference-check card", page_ui)
        step("1. default -2 s secondary vs +/-1 s -> 超限", exceeded_default)
        step("2. aligned secondary vs +/-0.5 s -> 达标", pass_aligned)
        step("3. asymmetric delay crossing boundary -> 无法判定", undetermined_partial_overlap)
        step("4. primary stopped -> 重测(超时)", timeout_retry)
        step("5. settings changed mid-check and reverted -> 重测(改设置)", config_change_mid_check)
    finally:
        # Restore the documented default posture for the next visitor.
        try:
            configure("primary", skew_seconds=0.0, delay_seconds=0.0, stopped=False)
            configure("secondary", skew_seconds=-2.0, delay_seconds=0.0, stopped=False)
            print("\nrestored default source posture")
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: could not restore defaults: {exc}")

    print()
    if failures:
        print(f"{len(failures)} scenario(s) failed: {', '.join(failures)}")
        return 1
    print("all difference-check scenarios passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
