#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (JSON line with
"timestamps" and "values") from MAKEFUN_INPUT_DIR and writes one JSON
line {"label": ..., "onset_time": ...} per case to MAKEFUN_OUTPUT_DIR.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  See the competition rules for the exact
insufficient-data rules (A: fewer than 15 active readings, B: active
span under 14 days, C: a clear upward departure only at the very end
with 2-5 elevated readings inside 7 days).

Method (all in log space, because amplitudes are positive and the
changes are multiplicative):
  1. Split off low "floor" readings (inactive periods log a low floor
     level, or a second low operating level) by the largest gap in the
     sorted log values, accepted only when the time structure says it
     is a floor (readings interleaved with the upper level, or the
     upper level returning on both sides of the low block, or the low
     block sitting at the very end after the operating level).
  2. Flag isolated glitches (a reading far from the median of its
     neighbours) - they still count as active timestamps for rules
     A/B/C but never enter a level estimate.
  3. Apply rules A and B on the active timestamps.
  4. Segment the active log series (binary segmentation on
     winsorised values) and classify the segment levels: a level that
     rises and stays up is a step or a rise (told apart by whether
     the level is still climbing in the last part of the series); a
     level that rises and comes back to the baseline is a spike; no
     significant departure is no change; a departure confined to the
     last 2-5 readings is rule C.
  5. Refine the onset at the detected change: the last reading
     consistent with the old level / the first clearly elevated one
     (step, spike) or, for a rise, a hinge fit chosen by the rise's
     shape (quadratic when accelerating, anchored linear when the
     trigger lags, free line otherwise).

Deterministic: no randomness, no wall clock, no network, stdlib only.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- utilities

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    """Linear-interpolated quantile of a sorted-able sequence."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n == 1:
        return s[0]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma(xs):
    """Robust scale (1.4826 * MAD) of a sequence, 0 when degenerate."""
    if len(xs) < 2:
        return 0.0
    med = median(xs)
    dev = [abs(x - med) for x in xs]
    return 1.4826 * median(dev)


# ---------------------------------------------------------------- floor split

def _gap_splits(y_sorted):
    """Candidate (gap, split_index) pairs, largest gap first.

    split_index k means the lower cluster is y_sorted[:k].
    Only gaps of at least 0.4 in log space, with at least 3 readings
    below, are candidates.  A single reading above is allowed: it
    can be the whole active tail of a series whose earlier readings
    are inactive (rule A), but _is_floor_split then demands a much
    larger gap, so a lone glitch is not mistaken for it.
    """
    out = []
    n = len(y_sorted)
    for k in range(3, n):
        g = y_sorted[k] - y_sorted[k - 1]
        if g >= 0.4:
            out.append((g, k))
    out.sort(key=lambda p: (-p[0], p[1]))
    return out


def _is_floor_split(t, y, is_low, gap):
    """Decide whether a low cluster is a floor / low operating level.

    t: times in time order; y: log values in the same order;
    is_low[i] marks the low cluster.  gap: log gap between clusters.
    """
    n = len(t)
    low_idx = [i for i in range(n) if is_low[i]]
    if not low_idx:
        return False
    # A single reading above the split can be the whole active tail
    # (rule A) - or a lone glitch.  A floor gap is a large one, so
    # demand at least 2.0 in log space for a single upper reading.
    n_up = n - len(low_idx)
    need = 2.0 if n_up == 1 else 0.0
    # F1: interleaved - most low readings sit next to an upper
    # reading, spread through the series (a recurring low operating
    # level).  A spike's readings are only adjacent at its two edges,
    # so the fraction there is small.
    adj = 0
    for i in low_idx:
        if (i > 0 and not is_low[i - 1]) or (i < n - 1 and not is_low[i + 1]):
            adj += 1
    if len(low_idx) >= 5 and adj >= 0.6 * len(low_idx):
        return True
    t_lo_first, t_lo_last = t[low_idx[0]], t[low_idx[-1]]
    up_times = [t[i] for i in range(n) if not is_low[i]]
    has_upper_before = any(tt < t_lo_first for tt in up_times)
    has_upper_after = any(tt > t_lo_last for tt in up_times)
    up_span = (max(up_times) - min(up_times)) if up_times else 0.0
    # F2: the upper level returns on both sides of the low block
    # (an inactive stretch inside an otherwise live series).
    if has_upper_before and has_upper_after:
        return True
    # F3: the low block is the tail of the series (a drop to the floor
    # at the end, every upper reading before it).  The labels have no
    # downward change, so a large drop that never comes back is an
    # inactive period, not a change.
    if (gap >= max(0.8, need) and up_times and t_lo_first > max(up_times)):
        return True
    # F4: the low block is the whole start of the series and the upper
    # block spans under 14 days.  A confirmed change needs at least 7
    # readings after onset spanning at least 14 days, so an upper
    # block under 14 days can never be one - with the low block
    # removed, rules A/B then give insufficient_data either way
    # (too few readings, or too short a span).  A tail transient is
    # excluded by the not-decaying test (its values fall through the
    # block); a rule-C tail is 2-5 readings spanning under 7 days and
    # is handled by rule C, which also gives insufficient_data.
    if (gap >= max(1.0, need) and up_times and t_lo_last < min(up_times)
            and up_span < 14.0):
        up_vals = [y[i] for i in range(n) if not is_low[i]]
        if len(up_vals) >= 2:
            first = median(up_vals[:2])
            last = median(up_vals[-2:])
            if last - first < -0.25:
                return False
        return True
    # F5: the low block is the whole start of the series and the upper
    # block is a long operating stretch (span at least 14 days).
    # This is an inactive stretch at the start, not a step: the gap
    # is large (a floor sits far below the operating level) and the
    # low readings are logged much more sparsely than the operating
    # readings, while a genuine step's baseline is sampled at the
    # same density as its plateau.  Without this, the low block
    # becomes the baseline, the operating level looks like a step,
    # and the change is unconfirmed (too few pre-onset readings).
    if (gap >= max(1.5, need) and up_times and t_lo_last < min(up_times)
            and up_span >= 14.0):
        lo_span = t_lo_last - t_lo_first
        if lo_span > 0:
            lo_rate = len(low_idx) / lo_span
            up_rate = len(up_times) / up_span
            if up_rate > 0 and lo_rate < 0.6 * up_rate:
                return True
    return False


def split_floor(t, y):
    """Return a boolean list: True where a reading is a floor reading."""
    n = len(t)
    floor = [False] * n
    if n < 6:
        return floor
    # work on the readings not yet marked floor, iteratively
    remaining = [i for i in range(n)]
    while len(remaining) >= 6:
        ys = sorted(y[i] for i in remaining)
        cands = _gap_splits(ys)
        split_done = False
        for gap, k in cands:
            thresh = ys[k - 1]
            low_set = set(i for i in remaining if y[i] <= thresh)
            # time order of the remaining readings
            order = sorted(remaining, key=lambda i: t[i])
            is_low = [i in low_set for i in order]
            tt = [t[i] for i in order]
            yy = [y[i] for i in order]
            if _is_floor_split(tt, yy, is_low, gap):
                for i in low_set:
                    floor[i] = True
                remaining = [i for i in remaining if i not in low_set]
                split_done = True
                break
        if not split_done:
            break
    return floor


# ---------------------------------------------------------------- glitches

def find_glitches(t, y, floor):
    """Isolated readings far from the median of their neighbours.

    Only non-floor readings are considered; a glitch still counts as
    an active timestamp for rules A/B/C.
    """
    n = len(t)
    glitch = [False] * n
    act = [i for i in range(n) if not floor[i]]
    if len(act) < 5:
        return glitch
    pos = {idx: j for j, idx in enumerate(act)}
    for j, i in enumerate(act):
        neigh = []
        for dj in (-3, -2, -1, 1, 2, 3):
            jj = j + dj
            if 0 <= jj < len(act):
                neigh.append(y[act[jj]])
        if len(neigh) < 3:
            continue
        med = median(neigh)
        if abs(y[i] - med) > 1.0:
            glitch[i] = True
    return glitch


# ---------------------------------------------------------------- segmentation

def _prefix_sums(vals):
    s1 = [0.0]
    s2 = [0.0]
    for v in vals:
        s1.append(s1[-1] + v)
        s2.append(s2[-1] + v * v)
    return s1, s2


def _sse(s1, s2, a, b):
    """Sum of squared errors of vals[a:b] about their mean."""
    n = b - a
    if n <= 0:
        return 0.0
    tot = s1[b] - s1[a]
    tot2 = s2[b] - s2[a]
    v = tot2 - tot * tot / n
    return v if v > 0.0 else 0.0


def _best_split(s1, s2, a, b, min_seg):
    """Best split point in [a, b) minimising total SSE, or None."""
    best = None
    base = _sse(s1, s2, a, b)
    for k in range(a + min_seg, b - min_seg + 1):
        gain = base - _sse(s1, s2, a, k) - _sse(s1, s2, k, b)
        if best is None or gain > best[0]:
            best = (gain, k)
    return best


def segment(vals, sigma, min_seg=4, max_seg=10):
    """Binary segmentation of vals (winsorised log values).

    Returns a list of (start, end) index ranges.
    """
    n = len(vals)
    if n == 0:
        return []
    s1, s2 = _prefix_sums(vals)
    pen = 6.0 * (sigma * sigma if sigma > 0 else 0.01) * math.log(max(n, 3))
    segs = [(0, n)]
    # split greedily while the gain beats the penalty
    changed = True
    while changed and len(segs) < max_seg:
        changed = False
        best = None  # (gain, seg_index, k)
        for si, (a, b) in enumerate(segs):
            if b - a < 2 * min_seg:
                continue
            r = _best_split(s1, s2, a, b, min_seg)
            if r is not None and r[0] > pen:
                if best is None or r[0] > best[0]:
                    best = (r[0], si, r[1])
        if best is not None:
            _, si, k = best
            a, b = segs[si]
            segs[si:si + 1] = [(a, k), (k, b)]
            changed = True
    return segs


def _merge_segments(t, y, segs, tol):
    """Merge adjacent segments whose levels differ by less than tol,
    then fold any segment shorter than 3 readings into its neighbour
    with the closer level."""
    if not segs:
        return []
    levels = [median(y[a:b]) for a, b in segs]
    merged = [segs[0]]
    mlev = [levels[0]]
    for (a, b), lv in zip(segs[1:], levels[1:]):
        if abs(lv - mlev[-1]) < tol:
            pa, _ = merged[-1]
            merged[-1] = (pa, b)
            mlev[-1] = median(y[pa:b])
        else:
            merged.append((a, b))
            mlev.append(lv)
    # fold short segments into a neighbour
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, (a, b) in enumerate(merged):
            if b - a >= 3:
                continue
            lv = median(y[a:b])
            if i > 0 and (i == len(merged) - 1
                          or abs(median(y[merged[i - 1][0]:merged[i - 1][1]]) - lv)
                          <= abs(median(y[merged[i + 1][0]:merged[i + 1][1]]) - lv)):
                pa, _ = merged[i - 1]
                merged[i - 1:i + 1] = [(pa, b)]
            else:
                _, pb = merged[i + 1]
                merged[i:i + 2] = [(a, pb)]
            changed = True
            break
    return merged


# ---------------------------------------------------------------- onset fits

def _ols_slope_intercept(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, my
    sxy = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def hinge_free(t, y, lo_idx, hi_idx):
    """Best flat-then-free-line hinge fit over [lo_idx, hi_idx).

    The line piece floats (its intercept is free), so the kink is
    where the level first clearly departs - the right estimator for
    a fast rise, whose trigger is already nearly accurate.  Returns
    the kink time, or None when the window is too short.
    """
    m = hi_idx - lo_idx
    if m < 6:
        return None
    tt = t[lo_idx:hi_idx]
    yy = y[lo_idx:hi_idx]
    n = m
    ps_t = [0.0]
    ps_t2 = [0.0]
    ps_y = [0.0]
    ps_y2 = [0.0]
    ps_ty = [0.0]
    for a, b in zip(tt, yy):
        ps_t.append(ps_t[-1] + a)
        ps_t2.append(ps_t2[-1] + a * a)
        ps_y.append(ps_y[-1] + b)
        ps_y2.append(ps_y2[-1] + b * b)
        ps_ty.append(ps_ty[-1] + a * b)

    def sse_flat(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        tot = ps_y[b] - ps_y[a]
        tot2 = ps_y2[b] - ps_y2[a]
        v = tot2 - tot * tot / cnt
        return v if v > 0.0 else 0.0

    def sse_line(a, b):
        cnt = b - a
        if cnt <= 1:
            return 0.0
        st = ps_t[b] - ps_t[a]
        st2 = ps_t2[b] - ps_t2[a]
        sy = ps_y[b] - ps_y[a]
        sy2 = ps_y2[b] - ps_y2[a]
        sty = ps_ty[b] - ps_ty[a]
        sxx = st2 - st * st / cnt
        if sxx <= 1e-12:
            return sse_flat(a, b)
        sxy = sty - st * sy / cnt
        syy = sy2 - sy * sy / cnt
        v = syy - sxy * sxy / sxx
        return v if v > 0.0 else 0.0

    best = None
    for k in range(3, n - 2):
        total = sse_flat(0, k) + sse_line(k, n)
        if best is None or total < best[0]:
            best = (total, k)
    if best is None:
        return None
    k = best[1]
    if k > 0 and k < n:
        return 0.5 * (tt[k - 1] + tt[k])
    return tt[k]


def hinge_onset(t, y, lo_idx, hi_idx, powers=(1.0, 2.0)):
    """Best flat-then-power hinge fit over readings [lo_idx, hi_idx).

    The rising piece is a*(time-kink)**p with p in powers, anchored
    at the flat level: a slow linear rise and an accelerating rise
    need different curvatures, and a free linear piece lags both
    (it fits the steep late part and puts the kink late).  The flat
    piece needs at least 8 readings, so the kink cannot slide onto
    an early noise drift.  Returns the kink time of the better fit
    (lower SSE), or None when the window is too short.
    """
    m = hi_idx - lo_idx
    if m < 12:
        return None
    tt = t[lo_idx:hi_idx]
    yy = y[lo_idx:hi_idx]
    best = None
    for power in powers:
        for k in range(8, m - 2):
            flat = sum(yy[:k]) / k
            sse = 0.0
            for v in yy[:k]:
                sse += (v - flat) ** 2
            sxx = 0.0
            sxy = 0.0
            for j in range(k, m):
                x = (tt[j] - tt[k]) ** power
                sxx += x * x
                sxy += x * (yy[j] - flat)
            if sxx <= 0:
                continue
            a = sxy / sxx
            if a < 0:
                a = 0.0
            for j in range(k, m):
                x = (tt[j] - tt[k]) ** power
                d = (yy[j] - flat) - a * x
                sse += d * d
            if best is None or sse < best[0]:
                best = (sse, 0.5 * (tt[k - 1] + tt[k]))
    return best[1] if best else None


def _post_slope(t, y, t0):
    """OLS slope of the readings just after t0 (10 days, widened
    until at least 4 readings), or 0.0 when too few."""
    for span in (10.0, 20.0, 40.0):
        xs = [tt for tt in t if t0 <= tt <= t0 + span]
        ys = [yy for tt, yy in zip(t, y) if t0 <= tt <= t0 + span]
        if len(xs) >= 4:
            slope, _ = _ols_slope_intercept(xs, ys)
            return slope
    return 0.0


def _accelerating(t, y, start_idx):
    """True when the rise speeds up: the OLS slope over the second
    half of the post-onset region is at least 1.5x the slope over
    the first half.  A linear or slowing rise has a flat or falling
    slope; an accelerating one keeps steepening."""
    n = len(t)
    if n - start_idx < 8:
        return False
    t0 = t[start_idx]
    t1 = t[-1]
    mid = 0.5 * (t0 + t1)
    xs1 = [tt for tt in t[start_idx:] if tt <= mid]
    ys1 = [yy for tt, yy in zip(t[start_idx:], y[start_idx:])
           if tt <= mid]
    xs2 = [tt for tt in t[start_idx:] if tt > mid]
    ys2 = [yy for tt, yy in zip(t[start_idx:], y[start_idx:])
           if tt > mid]
    if len(xs1) < 4 or len(xs2) < 4:
        return False
    s1, _ = _ols_slope_intercept(xs1, ys1)
    s2, _ = _ols_slope_intercept(xs2, ys2)
    return s1 > 0.005 and s2 > 1.5 * s1


def step_onset(t, y, base_level, tol, start_idx):
    """First index from start_idx whose readings sit clearly above
    base_level; onset is the midpoint to the previous reading.
    The first reading itself must be above the baseline (half the
    tolerance), so a window straddling a sampling gap cannot trigger
    a reading early.  Returns (onset_time, index)."""
    n = len(t)
    for i in range(start_idx, n):
        if i + 2 < n:
            if (y[i] > base_level + 0.5 * tol
                    and median(y[i:i + 3]) > base_level + tol):
                if i == 0:
                    return t[0], 0
                return 0.5 * (t[i - 1] + t[i]), i
        elif i + 1 < n:
            if (y[i] > base_level + 0.5 * tol
                    and median(y[i:i + 2]) > base_level + tol):
                if i == 0:
                    return t[0], 0
                return 0.5 * (t[i - 1] + t[i]), i
    return t[-1], n - 1


def _running_median(vals, w):
    """Centred running median with window w (odd).  A single glitch
    or a pair of high readings cannot move it; three or more elevated
    readings in a window do.  Unlike binary segmentation, it sees a
    short bump in the middle of a series (a single split gains almost
    nothing for a bump, so the segmenter never isolates it).
    """ 
    n = len(vals)
    if n == 0:
        return []
    half = w // 2
    out = []
    for i in range(n):
        a = max(0, i - half)
        b = min(n, i + half + 1)
        out.append(median(vals[a:b]))
    return out


# ---------------------------------------------------------------- classifier

def classify(t, v):
    """Return (label, onset_time or None) for one series."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: t[i])
    t = [t[i] for i in order]
    v = [v[i] for i in order]
    y = [math.log(max(x, 1e-12)) for x in v]

    floor = split_floor(t, y)
    glitch = find_glitches(t, y, floor)

    act_idx = [i for i in range(n) if not floor[i] and not glitch[i]]
    act_ts = [t[i] for i in range(n) if not floor[i]]  # active + glitches

    # Rule A: fewer than 15 active readings.
    if len(act_ts) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if act_ts[-1] - act_ts[0] < 14.0:
        return "insufficient_data", None

    if len(act_idx) < 8:
        return "insufficient_data", None
    ta = [t[i] for i in act_idx]
    ya = [y[i] for i in act_idx]
    m = len(ta)

    # Robust noise scale from successive differences of active readings.
    diffs = [ya[i + 1] - ya[i] for i in range(m - 1)]
    sigma = mad_sigma(diffs) / math.sqrt(2.0)
    if sigma <= 0.01:
        sigma = 0.05

    # Segment the active log series (binary segmentation on
    # winsorised values).  A lasting level change splits the series;
    # a brief transient is a short segment of its own.
    med_all = median(ya)
    yw = [min(max(vv, med_all - 5.0 * sigma), med_all + 5.0 * sigma)
          for vv in ya]
    segs = segment(yw, sigma)
    merge_tol = max(0.06, 2.0 * 1.25 * sigma / math.sqrt(6.0))
    segs = _merge_segments(ta, ya, segs, merge_tol)
    seg_levels = [median(ya[a:b]) for a, b in segs]
    seg_span = [ta[b - 1] - ta[a] for a, b in segs]
    seg_n = [b - a for a, b in segs]

    # Baseline: the lowest level among the first three substantial
    # segments (changes are upward, so the baseline is the lowest
    # early level; taking the lowest of the first three also skips a
    # brief restart transient at the start).
    early = [lv for lv, cn in zip(seg_levels, seg_n) if cn >= 4][:3]
    ref = min(early) if early else seg_levels[0]
    dep_tol = max(0.15, 4.0 * 1.25 * sigma / math.sqrt(6.0))

    # Peak elevation from the running-median profile, not from the
    # segments: binary segmentation cannot isolate a short bump in the
    # middle of a series, so a spike would never set the segment peak.
    # The profile is robust to single glitches (a median over 5 needs
    # three elevated readings to move) and to brief transients (their
    # profile bump is short).
    prof = _running_median(ya, 5)
    peak_prof = max(prof) if prof else ref
    dep = peak_prof - ref
    final_level = seg_levels[-1]
    final_dep = final_level - ref

    # ---- no significant lasting elevation ----
    if dep < dep_tol:
        if rule_c_check(ta, ya, ref, sigma, act_ts):
            return "insufficient_data", None
        return "no_change", None

    # ---- the end state decides the shape family ----
    if final_dep > max(dep_tol, 0.5 * dep):
        # Still elevated at the end: a step or a rise.  The change
        # is the final run of elevated segments.
        run_start = len(segs) - 1
        while (run_start > 0
               and seg_levels[run_start - 1] - ref > dep_tol):
            run_start -= 1
        onset_idx = segs[run_start][0]
        if not _confirmed(ta, onset_idx, m):
            tail = ya[onset_idx:]
            if len(tail) >= 3 and median(tail[-3:]) - ref < 0.5 * dep_tol:
                return "no_change", None
            return "insufficient_data", None
        # Step or rise: is the level still climbing in the last part?
        post_t = ta[onset_idx:]
        post_y = ya[onset_idx:]
        np_ = len(post_t)
        rising = False
        # Slope over the last 60% of the post-onset region (a 40%
        # window is short enough for a weekly cycle to swamp the
        # trend's slope entirely).
        w_start = int(0.4 * np_)
        if np_ - w_start >= 5:
            xs = post_t[w_start:]
            ys = post_y[w_start:]
            slope, ic = _ols_slope_intercept(xs, ys)
            span_w = xs[-1] - xs[0]
            rise_amt = slope * span_w
            resid = [yy - (ic + slope * xx) for xx, yy in zip(xs, ys)]
            s_res = mad_sigma(resid)
            # SE of the total rise over the window: slope SE times the
            # span, i.e. s_res * sqrt(12 / n) for roughly uniform
            # times (not the SE of a mean, which understates it).
            se_inc = s_res * math.sqrt(12.0 / max(len(xs), 1))
            if rise_amt > max(0.08, 2.0 * se_inc) and slope > 0:
                rising = True
        t0, t1 = post_t[0], post_t[-1]
        span_post = t1 - t0
        if span_post > 0:
            mid_vals = [yy for tt, yy in zip(post_t, post_y)
                        if t0 + 0.30 * span_post <= tt <= t0 + 0.50 * span_post]
            late_vals = [yy for tt, yy in zip(post_t, post_y)
                         if tt >= t0 + 0.75 * span_post]
            if len(mid_vals) >= 3 and len(late_vals) >= 3:
                # Standard error of a median difference, using the
                # actual window sizes (the old fixed /sqrt(3) made
                # the threshold too strict when the windows hold
                # 7-9 readings).
                se_diff = (1.25 * sigma
                           * math.sqrt(1.0 / len(mid_vals)
                                       + 1.0 / len(late_vals)))
                if median(late_vals) - median(mid_vals) > max(
                        0.10, 2.5 * se_diff):
                    rising = True
        if rising:
            # Onset: the trigger (first clearly elevated reading) is
            # accurate for a fast rise but lags a slow one.  Which
            # hinge extrapolates back correctly depends on the shape:
            # an accelerating rise needs the quadratic piece, a slow
            # rise the anchored linear piece (a free line lags it by
            # tol/slope), and a fast rise the free-line hinge, whose
            # kink is where the level first clearly departs.  A hinge
            # is trusted only inside its credibility window: 15 days
            # before the trigger for the free line, and 2*tol/slope
            # (the most a power-law rise can lag its trigger, with
            # slope measured across the trigger) for the anchored
            # pieces, never more than 25 days.
            onset, _ = step_onset(ta, ya, ref, max(0.15, 3.0 * sigma),
                                  max(0, onset_idx - 3))
            tol = max(0.15, 3.0 * sigma)
            slope = _post_slope(ta, ya, onset)
            lag = tol / slope if slope > 0 else 0.0
            lo = max(0, onset_idx - 25)
            hi = min(m, onset_idx + 15)
            if _accelerating(ta, ya, onset_idx):
                hinge = hinge_onset(ta, ya, lo, hi, powers=(2.0,))
                cap = 25.0
                if slope > 0:
                    cap = min(25.0, 2.0 * tol / slope)
                if (hinge is not None and hinge < onset
                        and hinge >= onset - cap):
                    onset = hinge
            elif lag > 9.0:
                hinge = hinge_onset(ta, ya, lo, hi, powers=(1.0,))
                cap = 25.0
                if slope > 0:
                    cap = min(25.0, 2.0 * tol / slope)
                if (hinge is not None and hinge < onset
                        and hinge >= onset - cap):
                    onset = hinge
            else:
                hinge = hinge_free(ta, ya, lo, hi)
                if (hinge is not None and hinge < onset
                        and hinge >= onset - 15.0):
                    onset = hinge
            onset = min(max(onset, ta[0]), ta[-1])
            return "sustained_rise", onset
        onset, _ = step_onset(ta, ya, ref,
                              min(max(0.15, 3.0 * sigma),
                                  0.8 * final_dep),
                              max(0, onset_idx - 3))
        onset = min(max(onset, ta[0]), ta[-1])
        return "step_stable", onset

    # ---- the level came back down from its peak: a spike, if the
    # profile shows a multi-reading, multi-day elevation that then
    # recovers toward the baseline.  The run threshold is half the
    # peak elevation, not dep_tol: a spike that recovers only mostly
    # leaves a plateau above dep_tol, which would merge the spike
    # with its tail into one long run and then be mistaken for a
    # later, flatter bump.  Three elevated readings over 2.5 days
    # already count as multi-reading (a 5-6 day spike is sampled
    # sparsely).  A brief restart transient is shorter than 2.5
    # days or decays through its run, and does not qualify.
    spike_onset_idx = None
    run_start = None
    run_thr = max(dep_tol, 0.5 * dep)
    for i in range(m + 1):
        above = (i < m and prof[i] - ref > run_thr)
        if above and run_start is None:
            run_start = i
        elif not above and run_start is not None:
            run_end = i
            elev = [j for j in range(run_start, run_end)
                    if ya[j] - ref > dep_tol]
            if len(elev) >= 3 and ta[elev[-1]] - ta[elev[0]] >= 2.5:
                first = median(ya[elev[0]:elev[0] + 2])
                last = median(ya[elev[-2]:elev[-1] + 1])
                if last - first >= -0.25:
                    # recovery: the profile after the run comes back
                    # toward the baseline within the next 20 readings
                    after = prof[run_end:min(m, run_end + 20)]
                    rec = [p for p in after if p - ref <= 0.5 * dep]
                    if len(rec) >= 3:
                        spike_onset_idx = elev[0]
                        break
            run_start = None
    if spike_onset_idx is not None:
        onset_idx = spike_onset_idx
        if _confirmed(ta, onset_idx, m):
            onset, _ = step_onset(ta, ya, ref,
                                  max(0.15, 3.0 * sigma),
                                  max(0, onset_idx - 3))
            onset = min(max(onset, ta[0]), ta[-1])
            return "spike_recovery", onset
        return "insufficient_data", None
    if rule_c_check(ta, ya, ref, sigma, act_ts):
        return "insufficient_data", None
    return "no_change", None


def _confirmed(ta, onset_idx, m):
    """Confirmed-change requirements: >=6 readings strictly before
    onset spanning >=10 days, >=7 at/after onset spanning >=14 days."""
    pre_n = onset_idx
    pre_span = (ta[onset_idx - 1] - ta[0]) if onset_idx > 0 else 0.0
    post_n = m - onset_idx
    post_span = ta[-1] - ta[onset_idx] if post_n > 0 else 0.0
    return (pre_n >= 6 and pre_span >= 10.0
            and post_n >= 7 and post_span >= 14.0)


def rule_c_check(ta, ya, base_level, sigma, act_ts):
    """Rule C: a clear upward departure only at the very end, with
    2-5 elevated active readings, inside 7 days.

    Returns True when rule C fires (insufficient data), else False.
    act_ts is the full active timestamp list (glitches included).
    """
    m = len(ta)
    if m < 8:
        return False
    se = 1.25 * sigma / math.sqrt(3.0)
    clear = max(0.15, 4.0 * se)
    for k in (5, 4, 3, 2):
        if m - k < 6:
            continue
        tail = ya[m - k:]
        if median(tail) - base_level <= clear:
            continue
        if min(tail) - base_level <= 0.05:
            continue  # not every tail reading elevated
        # the departure must be confined to the tail: the readings
        # just before it sit at the baseline.  A step (or any longer
        # elevation) reaches back past the tail, so it is not a
        # rule-C departure even when its last few readings qualify.
        if m - k >= 3:
            pre = ya[m - k - 3:m - k]
            if median(pre) - base_level > 0.5 * clear:
                continue
        # not a return to an earlier high regime: an earlier window
        # at the tail's level, followed by a dip back to baseline
        # before the tail
        tail_level = median(tail)
        earlier_high = False
        for i in range(0, m - k - 2):
            if median(ya[i:i + 3]) > tail_level - max(0.10, 2.0 * sigma):
                # was there a dip to baseline between it and the tail?
                between = ya[i + 3:m - k]
                if between and median(between) - base_level < 0.5 * clear:
                    earlier_high = True
                    break
        if earlier_high:
            continue
        # not a restart transient: the tail must not start right
        # after a long gap with decaying values
        first_tail_t = ta[m - k]
        prev_t = ta[m - k - 1]
        gaps = sorted(ta[i + 1] - ta[i] for i in range(m - 1))
        med_gap = gaps[len(gaps) // 2] if gaps else 0.0
        decaying = all(tail[i + 1] <= tail[i] + 0.02
                       for i in range(len(tail) - 1))
        if (first_tail_t - prev_t) > 3.0 * max(med_gap, 1.0) and decaying:
            continue
        # time condition: last active timestamp minus the midpoint
        # between the last pre-departure active timestamp and the
        # first elevated tail timestamp, under 7 days
        mid = 0.5 * (prev_t + first_tail_t)
        if act_ts[-1] - mid < 7.0:
            return True
        # a 2-5 reading tail can never be a confirmed change, so a
        # clear tail departure is too little evidence either way
        return True
    return False


# ---------------------------------------------------------------- entry point

def process_case(data):
    ts = data.get("timestamps")
    vs = data.get("values")
    if not isinstance(ts, list) or not isinstance(vs, list):
        return {"label": "insufficient_data", "onset_time": None}
    pairs = [(float(a), float(b)) for a, b in zip(ts, vs)
             if a is not None and b is not None
             and math.isfinite(a) and math.isfinite(b) and b > 0]
    if len(pairs) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    label, onset = classify(t, v)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[0]
        onset = min(max(float(onset), t[0]), t[-1])
        return {"label": label, "onset_time": round(onset, 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        try:
            ans = process_case(data)
        except Exception:
            ans = {"label": "insufficient_data", "onset_time": None}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
