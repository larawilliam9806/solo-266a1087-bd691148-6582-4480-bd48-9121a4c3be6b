"""On-demand time-difference cross-check between the two sample sources.

The duty officer fills in the largest acceptable ``secondary - primary`` time
difference and starts a check.  Acceptance launches **one** fresh UDP probe
round that queries both sources concurrently -- the same round mechanism the
periodic gateway uses -- and the check then derives a *range* for
``clock_secondary - clock_primary`` instead of a single point estimate.

Why a range
----------

A single NTP offset applies the symmetric-delay formula
``theta = ((t2 - t1) + (t3 - t4)) / 2``, which assumes the forward and return
path delays are equal.  The demo deliberately allows different delays (and the
mock source's processing delay lands on one side), so the check keeps the full
feasible interval.  With non-negative forward/return delays ``d_f`` / ``d_r``::

    t2 - t1 = theta + d_f          ->  theta <= t2 - t1
    t4 - t3 = d_r - theta          ->  theta >= t3 - t4

so each source's offset relative to the local clock is feasible in

    [t3 - t4, t2 - t1].

For the secondary-minus-primary difference ``Delta = theta_s - theta_p`` the
Minkowski difference of the two intervals gives

    Delta in [lo_s - hi_p, hi_s - lo_p].

The local monotonic send/receive moments (``sent_mono`` / ``recv_mono``) are
captured alongside the NTP stamps and give the steady-clock round-trip
interval; they anchor the check's own timing and the per-source RTT reporting
without assuming ``d_f == d_r``.

Classification against the tolerance interval ``[-T, +T]`` (boundaries
included)::

    range fully inside [-T, +T]      -> pass          (达标)
    range has empty intersection     -> exceeded      (两源时差超限)
    anything else (partial overlap)  -> undetermined  (无法判定)

A source that does not answer on time, or any ``configure()`` on either sample
source between acceptance and the produced result -- even a change that is
reverted -- invalidates the round and asks for a re-test (``retry``).

The check is read-only with respect to the gateway clock: it never calls
``GatewayClock.run_round`` and therefore never calibrates or appends history.
Periodic probing and timestamp issuance keep running independently.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

from .gateway import PRIMARY, SECONDARY, GatewayClock
from .ntp import ProbeResult

# Machine-readable status codes (the UI maps them to Chinese verdicts).
STATUS_PASS = "pass"
STATUS_EXCEEDED = "exceeded"
STATUS_UNDETERMINED = "undetermined"
STATUS_RETRY = "retry"

LABELS: dict[str, str] = {
    STATUS_PASS: "达标",
    STATUS_EXCEEDED: "两源时差超限",
    STATUS_UNDETERMINED: "无法判定",
    STATUS_RETRY: "请重测",
}

_SOURCE_CN = {PRIMARY: "主源", SECONDARY: "备源"}

RevisionFn = Callable[[], tuple[int, int]]


def source_offset_interval(result: ProbeResult) -> tuple[float, float] | None:
    """Feasible ``[lo, hi]`` interval of ``source_clock - local_clock``.

    Returns ``None`` when the result is not a timely NTP reply carrying the
    four timestamps.  The bounds are the exact NTP delay inequalities and
    remain valid when forward and return delays differ.
    """

    if not result.ok:
        return None
    if None in (result.t1, result.t2, result.t3, result.t4):
        return None
    lo = result.t3 - result.t4  # type: ignore[operator]
    hi = result.t2 - result.t1  # type: ignore[operator]
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return lo, hi


def difference_range(
    primary: ProbeResult, secondary: ProbeResult
) -> tuple[float, float] | None:
    """Feasible range of ``secondary_clock - primary_clock``.

    ``theta_i`` lies in ``[lo_i, hi_i]``; subtracting the primary interval
    from the secondary interval yields ``[lo_s - hi_p, hi_s - lo_p]``.
    """

    p = source_offset_interval(primary)
    s = source_offset_interval(secondary)
    if p is None or s is None:
        return None
    lo_p, hi_p = p
    lo_s, hi_s = s
    return lo_s - hi_p, hi_s - lo_p


def classify_tolerance(tolerance: float, lo: float, hi: float) -> str:
    """Classify a difference range against ``[-tolerance, +tolerance]``.

    Boundaries belong to the tolerance (the spec says "含边界").  Touching the
    tolerance endpoint counts as an intersection, so a range that only touches
    the boundary without being fully contained is ``undetermined``.
    """

    tol = abs(float(tolerance))
    if lo >= -tol and hi <= tol:
        return STATUS_PASS
    # No intersection with [-tol, tol] (strict comparisons: equality at an
    # endpoint is still an intersection).
    if hi < -tol or lo > tol:
        return STATUS_EXCEEDED
    return STATUS_UNDETERMINED


def _source_detail(name: str, result: ProbeResult) -> dict:
    interval = source_offset_interval(result)
    rtt_mono: float | None = None
    if result.sent_mono is not None and result.recv_mono is not None:
        rtt_mono = result.recv_mono - result.sent_mono
    return {
        "name": name,
        "label": _SOURCE_CN[name],
        "ok": result.ok,
        "offset_seconds": result.offset,
        "rtt_seconds": result.rtt,
        "rtt_mono_seconds": rtt_mono,
        "sent_mono": result.sent_mono,
        "recv_mono": result.recv_mono,
        "interval_low": interval[0] if interval is not None else None,
        "interval_high": interval[1] if interval is not None else None,
        "ntp_timestamps": {
            "t1_local_send": result.t1,
            "t2_server_receive": result.t2,
            "t3_server_transmit": result.t3,
            "t4_local_receive": result.t4,
        },
    }


@dataclass
class CheckOutcome:
    """Result of one on-demand difference check (JSON-serializable)."""

    status: str
    label: str
    message: str
    tolerance_seconds: float
    accepted_mono: float
    finished_mono: float
    duration_seconds: float
    delta_low: float | None
    delta_high: float | None
    delta_mid: float | None
    reasons: list[str]
    changed_sources: list[str]
    revisions_before: list[int] | None
    revisions_after: list[int] | None
    primary: dict
    secondary: dict

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "label": self.label,
            "message": self.message,
            "tolerance_seconds": self.tolerance_seconds,
            "accepted_mono": self.accepted_mono,
            "finished_mono": self.finished_mono,
            "duration_seconds": self.duration_seconds,
            "delta_low": self.delta_low,
            "delta_high": self.delta_high,
            "delta_mid": self.delta_mid,
            "reasons": self.reasons,
            "changed_sources": self.changed_sources,
            "revisions_before": self.revisions_before,
            "revisions_after": self.revisions_after,
            "primary": self.primary,
            "secondary": self.secondary,
        }


class DifferenceChecker:
    """Runs one acceptance-triggered cross-check against a gateway's sources."""

    def __init__(
        self,
        gateway: GatewayClock,
        *,
        revision_fn: RevisionFn | None = None,
        mono: Callable[[], float] = time.monotonic,
    ) -> None:
        self._gateway = gateway
        self._revision_fn = revision_fn
        self._mono = mono

    def _revisions(self) -> tuple[int, int] | None:
        if self._revision_fn is None:
            return None
        rev_primary, rev_secondary = self._revision_fn()
        return int(rev_primary), int(rev_secondary)

    def run(self, tolerance_seconds: float) -> CheckOutcome:
        tol = float(tolerance_seconds)
        accepted = self._mono()

        # Configuration generations at acceptance.  Every SampleSource.configure
        # bumps its revision, including calls that write the same values and
        # change-then-revert sequences.
        rev_before = self._revisions()

        # The single acceptance-triggered UDP round, both sources concurrently.
        _started, primary, secondary = self._gateway.probe_pair_now()

        rev_after = self._revisions()
        finished = self._mono()

        primary_detail = _source_detail(PRIMARY, primary)
        secondary_detail = _source_detail(SECONDARY, secondary)

        reasons: list[str] = []
        changed_sources: list[str] = []
        if rev_before is not None and rev_after is not None and rev_before != rev_after:
            if rev_before[0] != rev_after[0]:
                changed_sources.append(PRIMARY)
            if rev_before[1] != rev_after[1]:
                changed_sources.append(SECONDARY)
            names = "、".join(_SOURCE_CN[n] for n in changed_sources)
            reasons.append(
                f"从受理到出结果期间{names}的样例源设置被修改"
                "（即使随后改回，本轮探测依据的设置也已不可信）"
            )

        timeout_sources = [
            name
            for name, result in ((PRIMARY, primary), (SECONDARY, secondary))
            if not result.ok
        ]
        if timeout_sources:
            names = "、".join(_SOURCE_CN[n] for n in timeout_sources)
            reasons.append(
                f"{names}在本轮探测时限内没有按时返回 NTP 报文"
                "（停答、超时或迟到作废均算超时）"
            )

        timing = {
            "tolerance_seconds": tol,
            "accepted_mono": accepted,
            "finished_mono": finished,
            "duration_seconds": finished - accepted,
            "revisions_before": list(rev_before) if rev_before is not None else None,
            "revisions_after": list(rev_after) if rev_after is not None else None,
            "changed_sources": changed_sources,
            "primary": primary_detail,
            "secondary": secondary_detail,
        }

        if reasons:
            message = "；".join(reasons) + "。请调整后重新发起核查。"
            return CheckOutcome(
                status=STATUS_RETRY,
                label=LABELS[STATUS_RETRY],
                message=message,
                delta_low=None,
                delta_high=None,
                delta_mid=None,
                reasons=reasons,
                **timing,
            )

        rng = difference_range(primary, secondary)
        if rng is None:
            reasons.append("两源返回的 NTP 时间戳不完整，无法计算时差范围")
            return CheckOutcome(
                status=STATUS_RETRY,
                label=LABELS[STATUS_RETRY],
                message="；".join(reasons) + "。请重新发起核查。",
                delta_low=None,
                delta_high=None,
                delta_mid=None,
                reasons=reasons,
                **timing,
            )

        delta_low, delta_high = rng
        delta_mid = (delta_low + delta_high) / 2.0
        status = classify_tolerance(tol, delta_low, delta_high)

        def ms(value: float) -> str:
            return f"{value * 1000:+.1f}"

        range_text = f"备源减主源时差范围 {ms(delta_low)} ~ {ms(delta_high)} ms"
        tol_text = f"±{tol * 1000:.0f} ms"
        if status == STATUS_PASS:
            message = (
                f"{range_text}，全部落在容许区间 {tol_text} 以内（含边界），判定达标；"
                "本次核查未触发校准。"
            )
        elif status == STATUS_EXCEEDED:
            message = (
                f"{range_text}，与容许区间 {tol_text} 没有交集，"
                "两源时差超限，值班员应判断是否需要校时。"
            )
        else:
            message = (
                f"{range_text}，与容许区间 {tol_text} 部分重叠但未全部落入，"
                "无法判定；可放宽容差或减小源延迟后重测。"
            )

        return CheckOutcome(
            status=status,
            label=LABELS[status],
            message=message,
            delta_low=delta_low,
            delta_high=delta_high,
            delta_mid=delta_mid,
            reasons=[],
            **timing,
        )
