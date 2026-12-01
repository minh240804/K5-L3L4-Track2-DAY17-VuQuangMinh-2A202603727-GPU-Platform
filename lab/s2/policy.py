"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on waiting queue depth and worker capacity, accounting for starting workers and cold start."""
    cur = obs.ready + obs.starting
    cap = max(1.0, obs.capacity)
    # Target draining waiting queue within ~2s SLO plus active load buffer
    slo_window = 2.0
    needed_active = math.ceil((obs.waiting + obs.running) / (cap * slo_window)) if obs.waiting > 0 else math.ceil(obs.running / cap)
    needed = max(MIN_WORKERS, min(MAX_WORKERS, needed_active))

    # Avoid spawning extra workers for tiny spikes that current ready+starting workers can clear quickly
    clear_time = obs.waiting / (max(1, obs.ready) * cap)
    if needed > cur and clear_time <= min(slo_window, max(1.0, obs.cold_s * 0.2)):
        needed = cur

    # Track recent demand peak to avoid premature scale-down (paying cold_s again)
    cooldown = max(15.0, min(35.0, obs.cold_s))
    hist = mem.setdefault("hist", [])
    hist.append((obs.t, needed))
    mem["hist"] = hist = [(t, w) for t, w in hist if obs.t - t <= cooldown]

    if needed >= cur:
        return needed

    # Only scale down gradually to the recent peak within the cooldown window
    recent_peak = max(w for _, w in hist)
    if obs.waiting > 0:
        return max(cur, recent_peak)
    return max(needed, recent_peak)


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
