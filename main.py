"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...days...], "values": [...amplitudes...]}
Writes {"label": ..., "onset_time": ...} to the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output).

Method (all deterministic, standard library only):
  1. Split off low "inactive floor" readings: the largest gap in log-value
     space below the 70th percentile, when it separates a low cluster whose
     median is at most 0.2 in absolute terms and at least 3x below the
     active median. The rest are "active" readings.
  2. Mark isolated sensor glitches (a single reading far from its neighbours
     while both neighbours are normal); glitches still count for rules A/B
     but are excluded from shape analysis.
  3. Rules A/B for insufficient_data (too few active readings / too short
     active span).
  4. Spike detector: an elevated region (smoothed > 1.45x baseline for
     >=3 readings spanning >=2 days) that stands well above where the
     series settles, followed by a return toward the baseline.
  5. Level change: end/start smoothed-median ratio >= 1.16. Rise vs step
     by the spread of the transition (rise: spread out; step: abrupt,
     mid-level crossing) and the end slope.
  6. Rule C: a 2-5 reading elevated tail at the very end, too short to
     confirm, is insufficient_data. Otherwise no_change.
"""

import json
import math
import os
from statistics import median

LOG3 = math.log(3.0)


def _median(xs):
    return median(xs)


def detect_floor(values):
    """Return a boolean list: True where the reading is an inactive floor
    reading. Uses the largest log-space gap below the 70th percentile."""
    n = len(values)
    if n < 8:
        return [False] * n
    logs = sorted(math.log(v) for v in values)
    p70 = logs[int(0.70 * (n - 1))]
    best_gap = 0.0
    best_i = -1
    for i in range(n - 1):
        if logs[i + 1] > p70:
            break
        gap = logs[i + 1] - logs[i]
        if gap > best_gap:
            best_gap = gap
            best_i = i
    if best_i < 0 or best_gap < 0.4:
        return [False] * n
    lo = logs[:best_i + 1]
    hi = logs[best_i + 1:]
    if not lo or not hi:
        return [False] * n
    med_lo = _median(lo)
    med_hi = _median(hi)
    if med_hi - med_lo < LOG3:
        return [False] * n
    if med_lo > math.log(0.2):
        return [False] * n
    thresh = math.exp(logs[best_i])
    return [v <= thresh for v in values]


def detect_glitches(ts, vs):
    """Mark isolated single-reading glitches among active readings."""
    n = len(vs)
    glitch = [False] * n
    if n < 5:
        return glitch
    logs = [math.log(v) for v in vs]
    for i in range(n):
        lo = max(0, i - 4)
        hi = min(n, i + 5)
        neigh = [logs[j] for j in range(lo, hi) if j != i]
        if len(neigh) < 4:
            continue
        m = _median(neigh)
        if abs(logs[i] - m) <= LOG3:
            continue
        ok = True
        for j in (i - 1, i + 1):
            if 0 <= j < n:
                lo2 = max(0, j - 4)
                hi2 = min(n, j + 5)
                neigh2 = [logs[k] for k in range(lo2, hi2) if k != j]
                if len(neigh2) >= 4 and abs(logs[j] - _median(neigh2)) > math.log(1.8):
                    ok = False
                    break
        if ok:
            glitch[i] = True
    return glitch


def rolling_median(vals, half=2):
    n = len(vals)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(_median(vals[lo:hi]))
    return out


class PrefixSums:
    """Prefix sums of y, y^2, t, t^2, t*y over log values."""

    def __init__(self, ts, ys):
        n = len(ys)
        self.sy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            y = ys[i]
            t = ts[i]
            self.sy[i + 1] = self.sy[i] + y
            self.syy[i + 1] = self.syy[i] + y * y
            self.st[i + 1] = self.st[i] + t
            self.stt[i + 1] = self.stt[i] + t * t
            self.sty[i + 1] = self.sty[i] + t * y

    def _seg(self, arr, a, b):
        return arr[b] - arr[a]

    def flat_sse(self, a, b):
        m = b - a
        if m <= 0:
            return 0.0
        sy = self._seg(self.sy, a, b)
        syy = self._seg(self.syy, a, b)
        return max(0.0, syy - sy * sy / m)

    def hinge_sse(self, a, b, base, t0):
        """SSE of y = base + s*(t - t0), s >= 0, over [a, b)."""
        m = b - a
        if m <= 0:
            return 0.0
        st = self._seg(self.st, a, b)
        stt = self._seg(self.stt, a, b)
        sty = self._seg(self.sty, a, b)
        sy = self._seg(self.sy, a, b)
        syy = self._seg(self.syy, a, b)
        su = st - m * t0
        suu = stt - 2.0 * t0 * st + m * t0 * t0
        suy = sty - t0 * sy - base * su
        syy0 = syy - 2.0 * base * sy + m * base * base
        if suu <= 1e-12:
            return max(0.0, syy0)
        s = suy / suu
        if s <= 0:
            return max(0.0, syy0)
        return max(0.0, syy0 - s * s * suu)


def _confirmed(act_t, onset):
    """Confirmation counts/spans for a change at `onset` (glitches count)."""
    pre = [x for x in act_t if x < onset]
    post = [x for x in act_t if x >= onset]
    if len(pre) < 6 or len(post) < 7:
        return False
    if len(pre) > 1 and pre[-1] - pre[0] < 10.0:
        return False
    if post[-1] - post[0] < 14.0:
        return False
    return True


def _spike_onset(ct, sm, b0):
    """Find a spike: elevated region followed by recovery.

    Returns (onset_time, peak_level, settle_level) or None."""
    k = len(ct)
    hi_thr = b0 + math.log(1.45)
    lo_thr = b0 + math.log(1.35)
    i = 0
    while i < k:
        if sm[i] > hi_thr:
            j = i
            peak = sm[i]
            while j < k and sm[j] > lo_thr:
                peak = max(peak, sm[j])
                j += 1
            if j - i >= 2 and ct[j - 1] - ct[i] >= 1.0:
                # recovery: >=3 later readings back near baseline
                rec = 0
                settle = []
                for r in range(j, k):
                    if sm[r] < lo_thr:
                        rec += 1
                        settle.append(sm[r])
                    elif rec >= 3:
                        break
                if rec >= 3:
                    settle_med = _median(settle)
                    # the spike must stand well above where it settles
                    if peak - settle_med > math.log(1.5):
                        return (ct[i], peak, settle_med)
            i = j
        else:
            i += 1
    return None


def _mid_crossing_onset(ct, sm, b0, b1):
    """Onset for an abrupt step: the midpoint of the bracket where the
    smoothed series crosses the mid level between baseline and end level
    for the last time (early transient bumps are ignored)."""
    k = len(ct)
    mid = (b0 + b1) / 2.0
    # Last index below the mid level whose following readings stay above.
    for i in range(k - 1, -1, -1):
        if sm[i] < mid:
            nxt = sm[i + 1:i + 6]
            if nxt and _median(nxt) > mid:
                return (ct[i] + ct[i + 1]) / 2.0 if i + 1 < k else ct[i]
    return ct[-1]


def _mid_crossing_index(ct, sm, b0, b1):
    """Index of the first reading above the mid level at the last
    sustained crossing (see _mid_crossing_onset)."""
    k = len(ct)
    mid = (b0 + b1) / 2.0
    for i in range(k - 1, -1, -1):
        if sm[i] < mid:
            nxt = sm[i + 1:i + 6]
            if nxt and _median(nxt) > mid:
                return i + 1
    return k - 1


def _departure_onset(ct, sm, b0, factor=1.3):
    """Onset for a gradual rise: the first sustained crossing of
    factor * baseline in the smoothed series, where the following
    readings stay elevated (so an early transient bump does not count).
    Returns the midpoint of the bracket, or None."""
    thr = b0 + math.log(factor)
    k = len(ct)
    for i in range(k):
        if sm[i] > thr and i + 1 < k and sm[i + 1] > thr:
            nxt = sm[i:i + 10]
            if len(nxt) >= 3 and _median(nxt) > thr:
                if i == 0:
                    return ct[0]
                return (ct[i - 1] + ct[i]) / 2.0
    return None


def _rise_onset(ct, sm, b0, factor=1.3):
    """Onset for a gradual rise: the departure crossing, pulled back
    toward the baseline along the fitted post-crossing log-slope (a
    rise takes time to climb from the baseline to the crossing level,
    so the crossing alone is systematically late). The pull-back is
    capped at 3 days so a pre-onset correlated bump cannot drag the
    onset far early."""
    cross = _departure_onset(ct, sm, b0, factor)
    if cross is None:
        return None
    # Fit the log-slope over the 20 days after the crossing.
    pts = [(ct[i], sm[i]) for i in range(len(ct))
           if cross <= ct[i] <= cross + 20.0]
    if len(pts) < 3:
        pts = [(ct[i], sm[i]) for i in range(len(ct)) if ct[i] >= cross]
    if len(pts) < 3:
        return cross
    n = len(pts)
    mt = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den <= 1e-9:
        return cross
    slope = sum((p[0] - mt) * (p[1] - my) for p in pts) / den
    if slope <= 0:
        return cross
    back = 0.5 * math.log(factor) / slope
    back = min(back, 3.0)
    onset = cross - back
    return max(onset, ct[0])


def _hinge_onset(ct, ly, ps):
    """Onset for a gradual rise: best hinge fit (flat baseline, then a
    log-linear rise) over the changepoint grid."""
    k = len(ct)
    best = (None, float("inf"))
    for c in range(6, k - 6):
        if ct[c - 1] - ct[0] < 10.0:
            continue
        if ct[-1] - ct[c] < 14.0:
            continue
        base = _median(ly[:c])
        sse = ps.flat_sse(0, c) + ps.hinge_sse(c, k, base, ct[c])
        if sse < best[1]:
            best = (c, sse)
    if best[0] is None:
        return None
    c = best[0]
    return (ct[c - 1] + ct[c]) / 2.0


def _transition_width(ct, sm, b0, b1):
    """Time between the smoothed series crossing 20% and 80% of the total
    log change, measured around the main (last sustained) mid-level
    crossing, as a fraction of the series span."""
    span = ct[-1] - ct[0]
    if span <= 0:
        return 1.0
    total = b1 - b0
    if total <= 0:
        return 1.0
    mc = _mid_crossing_index(ct, sm, b0, b1)
    lo_level = b0 + 0.2 * total
    hi_level = b0 + 0.8 * total
    t_lo = ct[mc]
    for i in range(mc, -1, -1):
        if sm[i] < lo_level:
            t_lo = ct[i]
            break
    t_hi = ct[mc]
    for i in range(mc, len(ct)):
        if sm[i] > hi_level:
            t_hi = ct[i]
            break
    return (t_hi - t_lo) / span


def _rule_c_tail(act_t, ct, sm, b0):
    """Rule C: a clear upward departure only at the very end, 2-5
    elevated active readings, too short to confirm."""
    k = len(ct)
    if k < 8:
        return False
    thr = b0 + math.log(1.35)
    j = k - 1
    while j >= 0 and sm[j] > thr:
        j -= 1
    tail_len = k - 1 - j
    if tail_len < 2 or tail_len > 5:
        return False
    first_tail = j + 1
    if first_tail == 0:
        return False
    pre = sm[:first_tail]
    if _median(pre) > b0 + math.log(1.15):
        return False
    # Times from the full active series (glitches kept), per the rule.
    first_tail_t = ct[first_tail]
    last_pre = None
    for x in act_t:
        if x < first_tail_t:
            last_pre = x
        else:
            break
    if last_pre is None:
        return False
    mid = (last_pre + first_tail_t) / 2.0
    return (act_t[-1] - mid) < 7.0


def classify(ts, vs):
    n = len(ts)
    floor = detect_floor(vs)
    act_idx = [i for i in range(n) if not floor[i]]
    act_t = [ts[i] for i in act_idx]
    act_v = [vs[i] for i in act_idx]
    m = len(act_idx)

    # Rule A: fewer than 15 active readings (glitches count).
    if m < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days.
    if act_t[-1] - act_t[0] < 14.0:
        return ("insufficient_data", None)

    glitch = detect_glitches(act_t, act_v)
    keep = [i for i in range(m) if not glitch[i]]
    ct = [act_t[i] for i in keep]
    cv = [act_v[i] for i in keep]
    if len(ct) < 15:
        ct, cv = act_t, act_v
    k = len(ct)
    ly = [math.log(v) for v in cv]
    sm = rolling_median(ly, 2)

    q = max(3, k // 5)
    b0 = _median(sm[:q])
    b1 = _median(sm[-q:])
    ratio = math.exp(b1 - b0)
    span = ct[-1] - ct[0]

    # --- spike ----------------------------------------------------------
    sp = _spike_onset(ct, sm, b0)
    if sp is not None and ratio < 1.45:
        onset = sp[0]
        # A spike needs a real baseline before it (a restart transient
        # at the very start of a series is not a spike).
        if _confirmed(act_t, onset):
            return ("spike_recovery", round(onset, 4))

    # --- level change ----------------------------------------------------
    if ratio >= 1.16:
        # Rise vs step: a rise is spread out and large; a small or
        # abrupt change is a step.
        width = _transition_width(ct, sm, b0, b1)
        tail = max(3, k // 4)
        t0, t1 = ct[-tail], ct[-1]
        slope = (sm[-1] - sm[-tail]) / (t1 - t0) if t1 > t0 else 0.0
        end_rise = slope * max(1.0, t1 - t0)
        is_rise = (width > 0.15 or end_rise > math.log(1.25)) and ratio >= 1.8
        if is_rise:
            onset = _rise_onset(ct, sm, b0)
            if onset is None:
                ps = PrefixSums(ct, ly)
                onset = _hinge_onset(ct, ly, ps)
            if onset is not None and _confirmed(act_t, onset):
                return ("sustained_rise", round(onset, 4))
            onset = _mid_crossing_onset(ct, sm, b0, b1)
            if _confirmed(act_t, onset):
                return ("sustained_rise", round(onset, 4))
        else:
            onset = _mid_crossing_onset(ct, sm, b0, b1)
            if _confirmed(act_t, onset):
                return ("step_stable", round(onset, 4))

    # --- rule C / no change ----------------------------------------------
    if _rule_c_tail(act_t, ct, sm, b0):
        return ("insufficient_data", None)
    return ("no_change", None)


def solve_case(data):
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        result = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
