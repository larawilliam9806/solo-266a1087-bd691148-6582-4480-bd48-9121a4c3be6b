"""Tests for the on-demand secondary-vs-primary difference check.

Covers the asymmetric-delay interval arithmetic, the three verdicts with
boundary semantics, and end-to-end checks against real UDP sample sources,
including timeout and a settings change made while a check is in flight
(change-then-revert included).
"""

from __future__ import annotations

import threading
import time

import pytest

from app.check import (
    STATUS_EXCEEDED,
    STATUS_PASS,
    STATUS_RETRY,
    STATUS_UNDETERMINED,
    DifferenceChecker,
    classify_tolerance,
    difference_range,
    source_offset_interval,
)
from app.gateway import Endpoint, GatewayClock
from app.ntp import ProbeResult
from app.sources import SampleSource


# ---------------------------------------------------------------------------
# Pure math: asymmetric forward/return delays
# ---------------------------------------------------------------------------


def _synthetic_result(
    *,
    t1: float,
    theta: float,
    df: float,
    dr: float,
    processing: float = 0.0,
    mono_base: float = 100.0,
) -> ProbeResult:
    """Build a ProbeResult from a known clock offset and delay split.

    The server stamps receive (t2) at ``t1 + theta + df`` and transmit
    (t3) ``processing`` later; the reply reaches the client at
    ``t4 = t3 - theta + dr``.  Monotonic endpoints span ``df + processing + dr``.
    """

    t2 = t1 + theta + df
    t3 = t2 + processing
    t4 = t3 - theta + dr
    return ProbeResult(
        ok=True,
        offset=((t2 - t1) + (t3 - t4)) / 2.0,
        rtt=t4 - t1,
        arrived_mono=mono_base + df + processing + dr,
        sent_mono=mono_base,
        recv_mono=mono_base + df + processing + dr,
        t1=t1,
        t2=t2,
        t3=t3,
        t4=t4,
    )


def test_source_offset_interval_bounds_with_asymmetric_delays():
    # Primary exactly on local time with a 5 ms each-way path.
    primary = _synthetic_result(t1=1000.0, theta=0.0, df=0.005, dr=0.005)
    lo, hi = source_offset_interval(primary)
    assert lo == pytest.approx(-0.005, abs=1e-12)
    assert hi == pytest.approx(0.005, abs=1e-12)

    # Secondary is 0.2 s slow; forward 10 ms, return 20 ms (asymmetric).
    secondary = _synthetic_result(t1=2000.0, theta=-0.2, df=0.01, dr=0.02)
    lo, hi = source_offset_interval(secondary)
    assert lo == pytest.approx(-0.22, abs=1e-12)
    assert hi == pytest.approx(-0.19, abs=1e-12)


def test_difference_range_is_minkowski_difference():
    primary = _synthetic_result(t1=1000.0, theta=0.0, df=0.005, dr=0.005)
    secondary = _synthetic_result(t1=2000.0, theta=-0.2, df=0.01, dr=0.02)
    lo, hi = difference_range(primary, secondary)
    # Delta = theta_s - theta_p = -0.2 exactly, but uncertainty widens it.
    assert lo == pytest.approx(-0.225, abs=1e-12)
    assert hi == pytest.approx(-0.185, abs=1e-12)
    assert lo < -0.2 < hi


@pytest.mark.parametrize(
    "tol,expected",
    [
        (0.25, STATUS_PASS),          # whole range inside
        (0.20, STATUS_UNDETERMINED),  # crosses the -0.2 boundary
        (0.10, STATUS_EXCEEDED),      # whole range below -tol
    ],
)
def test_classify_three_way_with_real_range(tol, expected):
    primary = _synthetic_result(t1=1000.0, theta=0.0, df=0.005, dr=0.005)
    secondary = _synthetic_result(t1=2000.0, theta=-0.2, df=0.01, dr=0.02)
    lo, hi = difference_range(primary, secondary)
    assert classify_tolerance(tol, lo, hi) == expected


def test_classify_boundaries_are_inclusive():
    # Range exactly equal to the tolerance band -> 达标 (含边界).
    assert classify_tolerance(0.5, -0.5, 0.5) == STATUS_PASS
    assert classify_tolerance(0.5, -0.5, 0.499) == STATUS_PASS
    # One endpoint just outside while the other touches the band edge:
    # partial overlap -> 无法判定 (touching is an intersection).
    assert classify_tolerance(0.5, -0.5000001, 0.5) == STATUS_UNDETERMINED
    assert classify_tolerance(0.5, -0.6, -0.5) == STATUS_UNDETERMINED
    # Strictly beyond the touching point -> no intersection -> 超限.
    assert classify_tolerance(0.5, -0.6, -0.5001) == STATUS_EXCEEDED
    assert classify_tolerance(0.1, 0.2, 0.3) == STATUS_EXCEEDED
    assert classify_tolerance(0.1, -0.3, -0.2) == STATUS_EXCEEDED


def test_interval_unavailable_for_failed_result():
    assert source_offset_interval(ProbeResult(ok=False)) is None
    assert difference_range(ProbeResult(ok=True), ProbeResult(ok=False)) is None


# ---------------------------------------------------------------------------
# End-to-end with real UDP sample sources
# ---------------------------------------------------------------------------


@pytest.fixture
def sources():
    primary = SampleSource("127.0.0.1", 0, skew_seconds=0.0)
    secondary = SampleSource("127.0.0.1", 0, skew_seconds=-2.0)
    primary.start()
    secondary.start()
    try:
        yield primary, secondary
    finally:
        primary.stop()
        secondary.stop()


def _checker(sources, *, timeout: float = 0.5) -> tuple[DifferenceChecker, GatewayClock, SampleSource, SampleSource]:
    primary, secondary = sources
    gateway = GatewayClock(
        Endpoint("primary", primary.host, primary.port),
        Endpoint("secondary", secondary.host, secondary.port),
        probe_timeout=timeout,
    )
    checker = DifferenceChecker(
        gateway,
        revision_fn=lambda: (primary.revision, secondary.revision),
    )
    return checker, gateway, primary, secondary


def test_default_secondary_two_seconds_slow_is_exceeded(sources):
    checker, _gw, primary, secondary = _checker(sources)
    outcome = checker.run(1.0)
    assert outcome.status == STATUS_EXCEEDED, outcome.message
    assert outcome.label == "两源时差超限"
    assert outcome.delta_low is not None and outcome.delta_high is not None
    assert outcome.delta_high < -1.0  # entire range lies beyond the -1 s edge
    assert abs(outcome.delta_mid - (-2.0)) < 0.05
    assert outcome.primary["ok"] is True and outcome.secondary["ok"] is True
    # Monotonic send/receive moments were captured for both sources.
    assert outcome.primary["sent_mono"] is not None
    assert outcome.primary["recv_mono"] is not None
    assert outcome.secondary["rtt_mono_seconds"] is not None


def test_aligned_sources_pass_tight_tolerance(sources):
    checker, _gw, _primary, secondary = _checker(sources)
    secondary.configure(skew_seconds=-0.2)
    outcome = checker.run(0.5)
    assert outcome.status == STATUS_PASS, outcome.message
    assert outcome.delta_low >= -0.5 and outcome.delta_high <= 0.5

    secondary.configure(skew_seconds=0.0)
    tight = checker.run(0.05)
    assert tight.status == STATUS_PASS, tight.message
    assert tight.delta_low >= -0.05 and tight.delta_high <= 0.05


def test_asymmetric_delay_widens_range_to_undetermined(sources):
    checker, _gw, _primary, secondary = _checker(sources, timeout=1.0)
    # The 0.8 s server-side delay is within the 1.0 s probe timeout so the
    # reply is on time, but it pushes the feasible interval across the -0.5 s
    # tolerance edge: the range overlaps the band yet is not contained in it.
    secondary.configure(skew_seconds=-0.6, delay_seconds=0.8)
    outcome = checker.run(0.5)
    assert outcome.status == STATUS_UNDETERMINED, outcome.message
    assert outcome.secondary["ok"] is True
    assert outcome.delta_low < -0.5 < outcome.delta_high
    assert outcome.delta_high - outcome.delta_low > 0.5
    # The per-source interval must reflect the delay-induced uncertainty.
    assert (
        outcome.secondary["interval_high"] - outcome.secondary["interval_low"] > 0.5
    )


def test_stopped_source_times_out_and_asks_for_retry(sources):
    checker, _gw, primary, _secondary = _checker(sources, timeout=0.3)
    primary.configure(stopped=True)
    outcome = checker.run(1.0)
    assert outcome.status == STATUS_RETRY
    assert outcome.label == "请重测"
    assert outcome.delta_low is None and outcome.delta_high is None
    assert outcome.primary["ok"] is False
    assert outcome.secondary["ok"] is True
    assert any("超时" in reason for reason in outcome.reasons)


def test_config_change_during_round_even_reverted_asks_for_retry(sources):
    checker, _gw, primary, secondary = _checker(sources, timeout=0.9)
    # Stretch the single check round so the configuration change lands while
    # the probes are still in flight.
    secondary.configure(delay_seconds=0.5)

    box: dict = {}

    def run_check() -> None:
        box["outcome"] = checker.run(1.0)

    worker = threading.Thread(target=run_check, daemon=True)
    worker.start()
    time.sleep(0.15)  # the secondary probe is still waiting on its delay
    primary.configure(skew_seconds=0.3)
    primary.configure(skew_seconds=0.0)  # changed back before the result
    worker.join(timeout=5.0)
    assert not worker.is_alive(), "check thread did not finish in time"

    outcome = box["outcome"]
    assert outcome.status == STATUS_RETRY
    assert outcome.changed_sources == ["primary"]
    assert outcome.revisions_before != outcome.revisions_after
    assert outcome.revisions_after[0] == 2  # two configure() calls on primary
    assert any("设置被修改" in reason for reason in outcome.reasons)


def test_config_change_after_result_is_not_attributed_to_that_check(sources):
    """A change after the check window closes belongs to the next check."""

    checker, _gw, primary, _secondary = _checker(sources)
    outcome = checker.run(3.0)  # Delta ~ -2 s sits inside +/- 3 s
    assert outcome.status == STATUS_PASS, outcome.message
    assert outcome.changed_sources == []
    # Change a source only after the result has been produced.
    primary.configure(skew_seconds=0.1)
    # A fresh check snapshots the new generation at acceptance and its own
    # before/after revisions match (nothing changes during that round).
    fresh = checker.run(3.0)
    assert fresh.status == STATUS_PASS, fresh.message
    assert fresh.changed_sources == []


def test_check_does_not_calibrate_or_record_round(sources):
    checker, gateway, _primary, _secondary = _checker(sources)
    assert gateway.status()["calibrated"] is False
    calibrations_before = gateway._issuer.calibrations
    history_before = len(gateway.history)

    outcome = checker.run(3.0)  # Delta ~ -2 s sits inside +/- 3 s
    assert outcome.status == STATUS_PASS, outcome.message
    assert gateway._issuer.calibrations == calibrations_before
    assert len(gateway.history) == history_before

    # The normal periodic-round path still calibrates and issues afterwards.
    record = gateway.run_round()
    assert record.chosen == "primary"
    stamp = gateway.issue()
    assert stamp.source == "primary" and stamp.synchronized
