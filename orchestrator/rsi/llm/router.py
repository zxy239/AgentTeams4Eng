"""Route LLM calls: subscription first, optional API fallback, every call recorded as a Run activity.

The router is split in three parts so a caller can run the (long) model session off the main thread:

* ``begin(run, req)``      main thread. Writes the ``intent`` event of the activity (key ``req.key``) and stores the
                            exact prompt as an artifact. Returns an ``LLMTicket``.
* ``execute(req, snap)``   any thread. Calls the backends, classifies errors, does the in-call retries/backoff and
                            the API fallback decision. It emits NOTHING and never touches the Run: everything it
                            needs from State comes in ``snap`` (``Router.snapshot(state)``), everything it learned goes
                            back in the returned ``AttemptOutcome``. Thread-safe (router-internal counters are locked).
* ``finish(run, ticket, outcome)``  main thread. Emits one ``llm_call`` event per backend attempt (failed ones too,
                            each carrying exactly that attempt's tokens and cost, so nothing is double counted), then
                            ``activity_completed`` (result stored as an artifact) or ``activity_failed``; returns the
                            ``LLMResult`` or raises the classified error.

``call(run, req, buffer_ok=...)`` = recorded result if the key is already completed, else begin + execute + finish in
the calling thread (the synchronous API used by tests and the CLI). The events are the same as with
``Run.activity(key, "llm", ..., store="artifact")``: a resumed run returns the recorded result and never calls the
model again for the same key; a pending intent (crash during the call) is re-executed under the same key.

Outcomes:
- success → ``LLMResult`` (recorded);
- ``rate_limit`` on the subscription → ``RateLimited`` (with a suggested ``retry_at``) when the GPU prefetch buffer is
  still fine (``buffer_ok``) or the API is not configured / not affordable; otherwise the same activity retries on
  the API backend. With ``fallback_if_wait_over_s`` the test is the wait instead of the buffer: a window that resets
  within that time is waited for, a longer wait moves the call to the API. The driver retries a ``RateLimited`` key later with a new attempt key (``key#2``);
- ``auth`` → ``AuthError`` (and a cool-down during which further calls fail fast without calling the model);
- transient ``api`` / ``crash`` → a few retries with backoff inside the activity, then ``LLMCallFailed``;
- ``schema`` → ``SchemaError``; ``timeout`` / ``max_turns`` / ``budget`` → ``LLMCallFailed`` (no blind retry: the
  session may already have edited the workspace).
A backend that raises (a bug, not a model-side failure) is recorded as ``activity_failed`` and the exception is
re-raised by ``finish``.

API spending with concurrent sessions: ``execute`` decides on the fallback from a State snapshot, so several workers
could each see the same remaining API budget. The router therefore reserves the estimated cost of every fallback
call in flight (``_api_reserved``, released by ``finish``) and adds it to the spent amount in ``api_allowed``.
"""
from __future__ import annotations

import copy
import dataclasses
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from rsi.core.run import ActivityFailed

from .base import (AuthError, LLMBackend, LLMCallFailed, LLMError, LLMRequest, LLMResult, RateLimited, SchemaError,
                   build_prompt)

ACTIVITY_KIND = "llm"


class ActivityAlreadyFailed(RuntimeError):
    """``begin`` on a key that is recorded as failed (the caller must use a new attempt key)."""


@dataclass
class RouterPolicy:
    api_usd_cap: float | None = None          # None → run_started.budget.api_usd_cap, else 0 (API disabled)
    est_cost_usd: float = 2.0                 # floor of the per-call API cost estimate
    est_from_ledger: bool = True              # raise the estimate to the role's average cost so far
    backoff_base_s: float = 120.0             # rate-limit backoff suggestion: base * factor**(n-1), capped
    backoff_factor: float = 2.0
    backoff_cap_s: float = 3600.0
    transient_retries: int = 2
    transient_backoff_s: float = 15.0
    transient_backoff_cap_s: float = 240.0
    retry_kinds: tuple[str, ...] = ("api", "crash")
    auth_cooldown_s: float = 600.0
    reset_margin_s: float = 60.0              # wait this long past a reported rate-limit window reset
    reset_wait_cap_s: float = 6 * 3600.0
    fallback_account_cooldown_s: float = 6 * 3600.0   # no API fallback for this long after "credit balance too low"
    # When set: once the subscription reports this share of its rate-limit window used, new calls go to the API until
    # the window resets (sessions already running keep the remaining headroom); a rejected call goes to the API at
    # once. Overrides fallback_if_wait_over_s and the buffer test. A dict sets it per rate-limit window
    # (``{five_hour: 0.75, seven_day: 0.9}``; a window it does not name counts only once it is used up).
    switch_at_utilization: float | dict[str, float] | None = None
    # When set (epoch seconds): every call goes to the API until then (while the API cap allows), the subscription
    # only as a fallback when the API is not allowed.
    api_only_until: float | None = None
    # With switch_at_utilization: when the subscription is past that share and the API is not allowed (credit cap
    # reached), wait for the window reset instead of using the rest of the subscription (it is reserved, e.g. for
    # the supervising session).
    reserve_above_utilization: bool = False
    # Headroom per subscription session already running: a long session keeps using the window after it started, so
    # a new call goes to the API once utilization + inflight * headroom reaches switch_at_utilization. A dict sets it
    # per window (a session uses a much smaller share of a seven_day window than of a five_hour one).
    inflight_headroom: float | dict[str, float] = 0.0
    # When set: on a subscription rate limit, wait if the window resets within this many seconds, otherwise continue
    # on the API fallback (if affordable) regardless of the GPU buffer. None: fall back only when the buffer runs dry.
    fallback_if_wait_over_s: float | None = None
    # When set: the API backend serves only these roles, and serves them first (while the API cap allows); every other
    # role stays on the subscription even when it is saturated (it waits instead). For a gateway that offers only some
    # of the models (dowser-A2m3: manager, reviewer, auditor, tuner, strategist on Sonnet through a gateway).
    api_roles: tuple[str, ...] | dict[str, str] = ()
    # Spending cap per API backend name ({"api": 100, "api:official": 350}); a backend not named here shares
    # ``api_usd_cap`` with the others (total API spend).
    api_caps: dict[str, float] | None = None
    # A role's route to the API ends at this time (epoch seconds) and the role returns to the subscription, e.g. while
    # the subscription's window is used up (dowser-A2m3b: the researcher on the official API until a 5-hour reset).
    api_until: dict[str, float] | None = None


ACCOUNT_RE = re.compile(r"credit balance is too low|insufficient credit|billing|payment required", re.I)


@dataclass
class LLMTicket:
    """What ``begin`` hands to ``execute``/``finish``: the prepared request and the stored prompt's sha."""
    req: LLMRequest
    context_sha: str


@dataclass
class AttemptOutcome:
    """Everything ``execute`` learned, for ``finish`` to record on the main thread.

    ``attempts``: every backend result in call order. Exactly one of ``result`` (success), ``error`` (classified
    failure) or ``exception`` (the backend raised) is set.
    """
    key: str
    attempts: list[LLMResult] = field(default_factory=list)
    result: LLMResult | None = None
    error: LLMError | None = None
    exception: Exception | None = None
    exception_trace: str = ""
    api_reserved_usd: float = 0.0
    api_reserved_on: str = "api"

    @property
    def ok(self) -> bool:
        return self.result is not None


def attempt_of(key: str) -> int:
    m = re.search(r"#(\d+)$", key)
    return int(m.group(1)) if m else 1


class Router:
    def __init__(self, primary: LLMBackend, fallback: LLMBackend | None = None,
                 policy: RouterPolicy | None = None, *, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.time, apis: dict[str, LLMBackend] | None = None):
        self.primary = primary
        self.fallback = fallback
        # API backends by name: the fallback and any further accounts that ``api_roles`` (a dict) routes roles to
        self.apis = {**({getattr(fallback, "name", "api"): fallback} if fallback is not None else {}),
                     **(apis or {})}
        self.policy = policy or RouterPolicy()
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._rl_streak = 0
        self._auth_blocked_until = 0.0
        self._fallback_off_until: dict[str, float] = {}   # API backend -> not used until (account problem: no credit, auth)
        self._primary_wait: tuple[float, float] = (0.0, 0.0)   # (retry_at, delay) of the rate limit that led to it
        self._sub_usage: tuple[float, float] = (0.0, 0.0)      # (utilization, reset ts) of the last reported window
        self._sub_windows: dict[str, tuple[float, float]] = {}  # rate-limit window -> (utilization, reset ts)
        self._sub_inflight = 0                                   # subscription sessions running now
        self._api_reserved: dict[str, float] = {}   # API backend -> estimated cost of its calls in flight

    # -- policy helpers --------------------------------------------------------------------------------------------
    @staticmethod
    def snapshot(state: dict) -> dict:
        """The part of State that ``execute`` reads (API budget and per-role cost history), copied so a worker
        thread never touches the live State."""
        led = state["ledger"]
        return {"run": {"budget": copy.deepcopy((state.get("run") or {}).get("budget") or {})},
                "ledger": {"api_usd": float(led["api_usd"]),
                           "llm": {"by_role": copy.deepcopy(led["llm"]["by_role"]),
                                   "by_backend": copy.deepcopy(led["llm"].get("by_backend") or {})}}}

    def api_cap(self, state: dict) -> float:
        if self.policy.api_usd_cap is not None:
            return float(self.policy.api_usd_cap)
        budget = (state.get("run") or {}).get("budget") or {}
        return float(budget.get("api_usd_cap", 0.0) or 0.0)

    def estimate_cost(self, state: dict, role: str) -> float:
        est = float(self.policy.est_cost_usd)
        if self.policy.est_from_ledger:
            g = state["ledger"]["llm"]["by_role"].get(role)
            if g and g.get("calls"):
                est = max(est, float(g["cost_usd"]) / g["calls"])
        return est

    def cancel(self, key: str) -> bool:
        """Cancel a running session (either backend); the call then ends with error kind ``cancelled``."""
        hit = False
        for b in (self.primary, *self.apis.values()):
            if b is not None and hasattr(b, "cancel"):
                hit = bool(b.cancel(key)) or hit
        return hit

    def observe_rate_limit(self, info: dict | None) -> None:
        """Record the subscription's reported usage (any thread; also fed from the log on restart)."""
        if not isinstance(info, dict):
            return
        util = info.get("utilization") or {}
        # resetsAt belongs to the window named by rateLimitType (five_hour by default). Another window's
        # utilization (seven_day) is not comparable with switch_at_utilization and does not reset then; a
        # rejection by any window still arrives as status "rejected".
        win = str(info.get("rateLimitType") or "five_hour")
        if isinstance(util, dict) and isinstance(util.get(win), (int, float)):
            vals = [float(util[win])]
        else:
            vals = [float(v) for v in util.values() if isinstance(v, (int, float))] if isinstance(util, dict) else []
        if str(info.get("status", "")).lower() == "rejected":
            vals.append(1.0)
        reset = info.get("resetsAt")
        if not vals or not isinstance(reset, (int, float)):
            return
        with self._lock:
            self._sub_usage = (max(vals), float(reset))
            self._sub_windows[win] = self._sub_usage
            for w, v in (util.items() if isinstance(util, dict) else ()):   # newer readings of windows whose reset
                if w != win and w in self._sub_windows and isinstance(v, (int, float)):   # is already known
                    self._sub_windows[w] = (float(v), self._sub_windows[w][1])

    @staticmethod
    def _per_window(v: float | dict[str, float] | None, win: str, default: float | None = None) -> float | None:
        if isinstance(v, dict):
            x = v.get(win, default)
            return None if x is None else float(x)
        return None if v is None else float(v)

    def saturated_until(self) -> float | None:
        """Reset time of the latest-resetting window used at or above its ``switch_at_utilization`` (plus the in-flight
        headroom), or None. A scalar threshold applies to every reported window."""
        if self.policy.switch_at_utilization is None:
            return None
        now = self._clock()
        with self._lock:
            wins = dict(self._sub_windows)
            running = self._sub_inflight
        until = None
        for win, (util, reset) in wins.items():
            thr = self._per_window(self.policy.switch_at_utilization, win, 1.0)   # unnamed: only when used up
            head = self._per_window(self.policy.inflight_headroom, win) or 0.0
            if thr is not None and now < reset and util + running * head >= thr:
                until = reset if until is None else max(until, reset)
        return until

    def subscription_saturated(self) -> bool:
        """A subscription window is used at or above its ``switch_at_utilization`` and has not reset yet."""
        return self.saturated_until() is not None

    def api_backend(self, role: str) -> LLMBackend | None:
        """The API backend a role's calls may use: ``api_roles`` as a dict routes roles to named backends, as a list
        lets only those roles use the fallback; empty: every role may use the fallback."""
        routes = self.policy.api_roles
        until = (self.policy.api_until or {}).get(role)
        if until is not None and self._clock() >= float(until):
            return None
        if isinstance(routes, dict):
            return self.apis.get(routes.get(role, ""))
        if routes and role not in routes:
            return None
        return self.fallback

    def api_allowed(self, state: dict, role: str) -> bool:
        b = self.api_backend(role)
        if b is None or not getattr(b, "available", lambda: True)():
            return False
        name = getattr(b, "name", "api")
        with self._lock:
            if self._clock() < self._fallback_off_until.get(name, 0.0):
                return False
            reserved = self._api_reserved.get(name, 0.0)
        caps = self.policy.api_caps or {}
        if name in caps:
            spent = float(((state["ledger"]["llm"].get("by_backend") or {}).get(name) or {}).get("cost_usd", 0.0))
            cap = float(caps[name])
        else:
            spent, cap = float(state["ledger"]["api_usd"]), self.api_cap(state)
        return spent + reserved + self.estimate_cost(state, role) <= cap

    def backoff_s(self, key: str, res: LLMResult | None = None) -> float:
        """Suggested wait: exponential in the attempt number, capped; if the stream reported when the rejected
        rate-limit window resets, wait until then (plus a margin) instead, up to ``reset_wait_cap_s``."""
        with self._lock:
            streak = self._rl_streak
        n = max(attempt_of(key), streak, 1)
        p = self.policy
        delay = float(min(p.backoff_cap_s, p.backoff_base_s * p.backoff_factor ** (n - 1)))
        info = (res.rate_limit_info if res is not None else None) or {}
        reset = info.get("resetsAt")
        if str(info.get("status", "")).lower() == "rejected" and isinstance(reset, (int, float)):
            until = float(reset) - self._clock() + p.reset_margin_s
            if until > 0:
                delay = float(min(p.reset_wait_cap_s, max(until, p.backoff_base_s)))
        return delay

    def auth_blocked(self) -> bool:
        with self._lock:
            return self._clock() < self._auth_blocked_until

    # -- split API -------------------------------------------------------------------------------------------------
    def prepare(self, run, req: LLMRequest, *, node_id: str | None = None) -> LLMRequest:
        if not req.key:
            raise ValueError("LLMRequest.key is required")
        return dataclasses.replace(req, run_dir=req.run_dir or str(run.dir), node_id=node_id or req.node_id)

    def recorded(self, run, key: str) -> LLMResult | None:
        rec = run.state["activities"].get(key)
        if rec is None:
            return None
        data = run.artifacts.get_json(rec["artifact"]) if rec.get("artifact") else rec["result"]
        return LLMResult.from_dict(data)

    def begin(self, run, req: LLMRequest) -> LLMTicket:
        """Main thread: auth cool-down check (fails fast without burning the key), ``intent`` event, prompt stored.
        ``req`` must come from ``prepare``; the key must not be completed or failed already."""
        if req.key in run.state["activities"]:
            raise ValueError(f"LLM activity {req.key} is already completed (use Router.recorded)")
        if req.key in run.state["failed_activities"]:
            raise ActivityAlreadyFailed(f"activity {req.key} already failed: "
                                        f"{run.state['failed_activities'][req.key]['error']}")
        if self.auth_blocked():
            raise AuthError("LLM authentication failed recently; not calling the model during the cool-down")
        run.emit("intent", {"key": req.key, "kind": ACTIVITY_KIND, "info": {"role": req.role,
                                                                           "node_id": req.node_id}})
        context_sha = run.artifacts.put_text(self.primary.redact(build_prompt(req)))
        return LLMTicket(req, context_sha)

    def execute(self, req: LLMRequest, snap: dict, *, buffer_ok: bool | Callable[[], bool]) -> AttemptOutcome:
        """Any thread: the backend calls with in-call retries and the fallback decision. Emits nothing."""
        out = AttemptOutcome(key=req.key)
        backend = self.primary
        transient = 0
        rl_delay: float | None = None   # the primary's rate-limit wait when the call moved to the fallback
        api_first = ((self.policy.api_only_until is not None and self._clock() < float(self.policy.api_only_until))
                     or req.role in self.policy.api_roles)
        saturated = self.subscription_saturated()
        api = self.api_backend(req.role)
        if (api_first or saturated) and self.api_allowed(snap, req.role):
            est = self.estimate_cost(snap, req.role)
            with self._lock:
                self._api_reserved[api.name] = self._api_reserved.get(api.name, 0.0) + est
            out.api_reserved_usd += est
            out.api_reserved_on = api.name
            backend = api                    # routed to the API, or the subscription is near its limit
        elif saturated and self.policy.reserve_above_utilization:
            reset = self.saturated_until() or self._clock()
            delay = max(self.policy.backoff_base_s, reset - self._clock() + self.policy.reset_margin_s)
            out.error = RateLimited("subscription past its reserved share and the API is not available; waiting "
                                    "for the window reset", retry_at=self._clock() + delay, delay_s=delay,
                                    self_imposed=True)
            return out
        try:
            while True:
                on_sub = backend is self.primary
                if on_sub:
                    with self._lock:
                        self._sub_inflight += 1
                try:
                    res = backend.call(req)
                finally:
                    if on_sub:
                        with self._lock:
                            self._sub_inflight -= 1
                out.attempts.append(res)
                if backend is self.primary:
                    self.observe_rate_limit(res.rate_limit_info)
                if not res.is_error:
                    with self._lock:
                        self._rl_streak = 0
                    out.result = res
                    return out
                kind = res.error_kind
                if (backend is not self.primary
                        and (kind == "auth" or ACCOUNT_RE.search(res.error_detail or ""))):
                    # an account problem on the fallback (no credit, revoked key): stop using it for a while and
                    # wait for the primary's window instead of failing the step
                    with self._lock:
                        self._fallback_off_until[backend.name] = self._clock() + self.policy.fallback_account_cooldown_s
                    delay = rl_delay if rl_delay is not None else self.policy.backoff_base_s
                    out.error = RateLimited(f"{res.backend} unavailable ({(res.error_detail or kind)[:120]}); "
                                            "waiting for the subscription", retry_at=self._clock() + delay,
                                            delay_s=delay, result=res)
                    return out
                if kind == "auth":
                    with self._lock:
                        self._auth_blocked_until = self._clock() + self.policy.auth_cooldown_s
                    out.error = AuthError(f"{res.backend} authentication failed: {res.error_detail[:200]}",
                                          result=res)
                    return out
                if kind == "rate_limit":
                    with self._lock:
                        self._rl_streak += 1
                    if self.policy.switch_at_utilization is not None:
                        ok = False                   # rejected: go to the API now (if allowed)
                    elif self.policy.fallback_if_wait_over_s is not None:
                        ok = self.backoff_s(req.key, res) <= float(self.policy.fallback_if_wait_over_s)
                    else:
                        ok = buffer_ok() if callable(buffer_ok) else bool(buffer_ok)
                    if backend is self.primary and not ok and self.api_allowed(snap, req.role):
                        est = self.estimate_cost(snap, req.role)
                        with self._lock:
                            self._api_reserved[api.name] = self._api_reserved.get(api.name, 0.0) + est
                        out.api_reserved_usd += est
                        out.api_reserved_on = api.name
                        backend, transient = api, 0
                        rl_delay = self.backoff_s(req.key, res)
                        continue
                    delay = self.backoff_s(req.key, res)
                    out.error = RateLimited(f"{res.backend} rate limited", retry_at=self._clock() + delay,
                                            delay_s=delay, result=res)
                    return out
                if kind in self.policy.retry_kinds and transient < self.policy.transient_retries:
                    transient += 1
                    self._sleep(min(self.policy.transient_backoff_cap_s,
                                    self.policy.transient_backoff_s * 2 ** (transient - 1)))
                    continue
                if kind == "schema":
                    out.error = SchemaError(f"structured output invalid: {res.error_detail[:300]}", result=res)
                    return out
                out.error = LLMCallFailed(f"{res.backend} call failed ({kind}): {res.error_detail[:300]}",
                                          error_kind=kind or "api", result=res)
                return out
        except Exception as e:  # a backend bug: recorded as activity_failed by finish, then re-raised there
            out.exception = e
            out.exception_trace = traceback.format_exc()[-4000:]
            return out

    def finish(self, run, ticket: LLMTicket, outcome: AttemptOutcome) -> LLMResult:
        """Main thread: record the attempts and the activity outcome; return the result or raise the error."""
        req = ticket.req
        if outcome.api_reserved_usd:
            with self._lock:
                on = outcome.api_reserved_on
                self._api_reserved[on] = max(0.0, self._api_reserved.get(on, 0.0) - outcome.api_reserved_usd)
        if req.key in run.state["activities"]:  # already recorded (defensive: never record twice)
            return self.recorded(run, req.key)
        for i, res in enumerate(outcome.attempts, start=1):
            self._record(run, req, res, i, ticket.context_sha)
        if outcome.result is not None:
            run.emit("activity_completed", {"key": req.key, "kind": ACTIVITY_KIND,
                                            "artifact": run.artifacts.put_json(outcome.result.to_dict())})
            return outcome.result
        err: BaseException = outcome.error if outcome.error is not None else outcome.exception
        if err is None:
            err = LLMCallFailed("LLM call produced no outcome", error_kind="crash")
        trace = outcome.exception_trace or "".join(traceback.format_exception_only(type(err), err))
        run.emit("activity_failed", {"key": req.key, "kind": ACTIVITY_KIND,
                                     "error": f"{type(err).__name__}: {err}"[:2000], "trace": trace[-4000:]})
        raise err

    # -- synchronous entry -----------------------------------------------------------------------------------------
    def call(self, run, req: LLMRequest, *, buffer_ok: bool | Callable[[], bool],
             node_id: str | None = None) -> LLMResult:
        req = self.prepare(run, req, node_id=node_id)
        res = self.recorded(run, req.key)
        if res is not None:
            return res
        if req.key in run.state["failed_activities"]:
            raise ActivityFailed(f"activity {req.key} already failed: "
                                 f"{run.state['failed_activities'][req.key]['error']}")
        ticket = self.begin(run, req)
        outcome = self.execute(req, self.snapshot(run.state), buffer_ok=buffer_ok)
        return self.finish(run, ticket, outcome)

    def _record(self, run, req: LLMRequest, res: LLMResult, n_try: int, context_sha: str) -> None:
        tokens = res.tokens()
        cost = float(res.cost_usd or 0.0)
        if not res.cost_known and str(res.backend).startswith("api") and (tokens["output_tokens"] or tokens["input_tokens"]):
            cost = max(cost, self.estimate_cost(run.state, req.role))  # conservative charge to the API ledger
        output_sha = run.artifacts.put_text(res.text) if res.text else None
        run.emit("llm_call", {
            "key": req.key, "attempt": n_try, "role": req.role, "backend": res.backend, "model": res.model,
            **tokens, "thinking_tokens": int((res.usage or {}).get("thinking_tokens", 0) or 0),
            "cost_usd": cost, "cost_known": res.cost_known, "is_error": res.is_error, "error_kind": res.error_kind,
            "context_sha": context_sha, "output_sha": output_sha, "raw_ref": res.raw_ref, "node_id": req.node_id,
            "duration_s": res.duration_s, "num_turns": res.num_turns, "n_tool_calls": len(res.tool_calls),
            "redacted": res.redacted, "rate_limit": res.rate_limit_info,
        })


__all__ = ["ACTIVITY_KIND", "ActivityAlreadyFailed", "AttemptOutcome", "LLMTicket", "Router", "RouterPolicy",
           "attempt_of"]
