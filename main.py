import json
import math
import os
from pathlib import Path
from statistics import median


def window_medians(items, width=5):
    radius = width // 2
    result = []
    for i in range(len(items)):
        result.append(median(items[max(0, i - radius):min(len(items), i + radius + 1)]))
    return result


def tail_insufficient(times, active, logs, smooth, split, noise):
    n = len(smooth)
    if split < n - 6:
        return False
    for count in range(2, 6):
        start = n - count
        if start < 6:
            continue
        baseline = median(smooth[:start])
        level = baseline + max(noise * 3, 0.13)
        tail = [logs[active[i]] for i in range(start, n)]
        if smooth[start - 1] > level or min(tail) <= level or tail[-1] < tail[0] - noise * 2:
            continue
        earlier = smooth[:start]
        run = longest = 0
        for value in earlier:
            run = run + 1 if value > level else 0
            longest = max(longest, run)
        if longest >= 2:
            continue
        midpoint = (times[active[start - 1]] + times[active[start]]) / 2
        if times[active[-1]] - midpoint < 7:
            return True
    return False


def fitted_onset(times, active, smooth, baseline, noise, split):
    width = 12
    start = max(0, split // 3)
    stop = min(split + 1, len(smooth) - width + 1)
    intervals = [times[active[i]] - times[active[i - 1]] for i in range(1, len(active))]
    typical_gap = median(intervals) if intervals else 0
    for j in range(start, stop):
        xs = [times[active[i]] for i in range(j, j + width)]
        if any(xs[i] - xs[i - 1] > typical_gap * 3 for i in range(1, width)):
            continue
        ys = smooth[j:j + width]
        mx, my = sum(xs) / width, sum(ys) / width
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
        intercept = my + slope * (xs[0] - mx)
        residual = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
        variance = sum((y - my) ** 2 for y in ys)
        fit = 1 - residual / variance if variance else 0.0
        if slope > max(noise * 0.5, 0.006) and fit > 0.84 and abs(intercept - baseline) < 0.045 and abs(ys[0] - baseline) < 0.05 and ys[-1] > baseline + max(noise * 4, 0.10) and max(abs(ys[i] - ys[i - 1]) for i in range(1, width)) < (ys[-1] - ys[0]) * 0.55:
            crossing = xs[0] + (baseline - intercept) / slope
            return min(range(j, j + width), key=lambda i: abs(times[active[i]] - crossing))
    return None


def weekly_onset(times, active, smooth, baseline, noise, split):
    intervals = [times[active[i]] - times[active[i - 1]] for i in range(1, len(active))]
    if not intervals:
        return None
    typical_gap = median(intervals)
    if typical_gap > 1.5:
        return None
    adjacent = sum(abs(smooth[i] - smooth[i - 1]) for i in range(1, len(smooth))) / (len(smooth) - 1)
    weekly = sum(abs(smooth[i] - smooth[i - 7]) for i in range(7, len(smooth))) / (len(smooth) - 7)
    if weekly > adjacent * 0.65:
        return None
    averaged = [sum(smooth[max(0, i - 3):min(len(smooth), i + 4)]) / len(smooth[max(0, i - 3):min(len(smooth), i + 4)]) for i in range(len(smooth))]
    width = 14
    for i in range(max(0, split // 3), min(split, len(smooth) - width + 1)):
        xs = [times[active[j]] for j in range(i, i + width)]
        if max(xs[j] - xs[j - 1] for j in range(1, width)) > typical_gap * 3:
            continue
        ys = averaged[i:i + width]
        mx, my = sum(xs) / width, sum(ys) / width
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
        intercept = my + slope * (xs[0] - mx)
        residual = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
        variance = sum((y - my) ** 2 for y in ys)
        fit = 1 - residual / variance if variance else 0.0
        if slope > max(noise * 0.3, 0.004) and fit > 0.48 and abs(intercept - baseline) < 0.12 and abs(ys[0] - baseline) < 0.10 and ys[-1] > baseline + 0.10:
            crossing = xs[0] + (baseline - intercept) / slope
            return min(range(i, i + width), key=lambda j: abs(times[active[j]] - crossing))
    return None


def transient_spike(times, active, smooth, baseline, noise):
    n = len(smooth)
    if n < 15:
        return None
    peak_pos = max(range(6, n - 6), key=smooth.__getitem__)
    rise = smooth[peak_pos] - baseline
    if rise <= max(noise * 5, 0.22):
        return None
    elevated = baseline + max(noise * 3, 0.13)
    start = next((i for i in range(peak_pos + 1) if smooth[i] >= elevated), None)
    if start is None or peak_pos - start < 3 or times[active[peak_pos]] - times[active[start]] < 2:
        return None
    recovery = baseline + max(noise * 3, rise * 0.42)
    if median(smooth[n // 2:]) > recovery:
        return None
    for end in range(peak_pos + 1, n - 6):
        if smooth[end] > recovery or sum(x <= recovery for x in smooth[end:end + 7]) < 6:
            continue
        if times[active[end + 6]] - times[active[end]] < 7:
            continue
        if start < 6 or times[active[start - 1]] - times[active[0]] < 10:
            continue
        if n - start < 7 or times[active[-1]] - times[active[start]] < 14:
            continue
        return start
    return None


def classify(times, values):
    n = len(values)
    logs = [math.log(v) for v in values]
    ordered = sorted(logs)
    floor_cut = None
    best_gap = 0.0
    for i in range(1, n):
        gap = ordered[i] - ordered[i - 1]
        low_share = i / n
        if gap > best_gap and gap > math.log(3.5) and 0.025 <= low_share <= 0.6:
            best_gap, floor_cut = gap, (ordered[i - 1] + ordered[i]) / 2

    active = [i for i, x in enumerate(logs) if floor_cut is None or x > floor_cut]
    if floor_cut is not None:
        low = [i for i, x in enumerate(logs) if x <= floor_cut]
        longest = run = 0
        low_set = set(low)
        for i in range(n):
            run = run + 1 if i in low_set else 0
            longest = max(longest, run)
        if longest < 3 or longest < len(low) * 0.30:
            active = list(range(n))

    if len(active) < 15:
        return "insufficient_data", None
    if times[active[-1]] - times[active[0]] < 14:
        return "insufficient_data", None

    raw = [logs[i] for i in active]
    smooth = window_medians(raw)
    m = len(smooth)
    differences = [abs(smooth[i] - smooth[i - 1]) for i in range(1, m)]
    noise = median(differences) * 1.3 if differences else 0.0
    noise = max(noise, 0.015)
    baseline = median(smooth[:max(6, m // 4)])

    prefix = [0.0]
    for x in smooth:
        prefix.append(prefix[-1] + x)
    best_score, split = 0.0, -1
    edge = max(6, m // 100)
    for k in range(edge, m - edge + 1):
        left = prefix[k] / k
        right = (prefix[m] - prefix[k]) / (m - k)
        score = abs(right - left) * math.sqrt(k * (m - k) / m)
        if score > best_score:
            best_score, split = score, k

    if split < 0:
        return "no_change", None
    excursion = transient_spike(times, active, smooth, baseline, noise)
    if excursion is not None:
        return "spike_recovery", times[active[excursion]]
    before, after = smooth[:split], smooth[split:]
    base = median(before)
    delta = median(after) - base
    if tail_insufficient(times, active, logs, smooth, split, noise):
        return "insufficient_data", None
    if delta <= max(noise * 2.5, 0.13):
        return "no_change", None

    early_end = max(6, split // 2)
    onset_level = baseline + max(noise * 2, min(delta * 0.2, 0.25))
    onset_pos = split
    while onset_pos > 0 and smooth[onset_pos - 1] >= onset_level:
        onset_pos -= 1
    fit_onset = fitted_onset(times, active, smooth, baseline, noise, split)
    if fit_onset is not None:
        onset_pos = fit_onset
    else:
        cycle_onset = weekly_onset(times, active, smooth, baseline, noise, split)
        if cycle_onset is not None:
            if max(abs(smooth[i] - smooth[i - 1]) for i in range(max(1, split - 2), min(m, split + 3))) > max(0.30, delta * 0.7):
                cycle_onset = max(cycle_onset, split - 4)
            onset_pos = cycle_onset
    onset_time = times[active[onset_pos]]
    pre_count = onset_pos
    post_count = m - onset_pos

    if 2 <= post_count <= 5:
        tail_first = times[active[onset_pos]]
        last_pre = times[active[onset_pos - 1]] if onset_pos else tail_first
        midpoint = (last_pre + tail_first) / 2
        if times[active[-1]] - midpoint < 7:
            return "insufficient_data", None
        return "no_change", None

    if post_count < 7:
        return "no_change", None

    if pre_count < 6 or times[active[onset_pos - 1]] - times[active[0]] < 10:
        return "no_change", None
    if times[active[-1]] - onset_time < 14:
        return "no_change", None
    if m < 15 or times[active[-1]] - times[active[0]] < 14:
        return "insufficient_data", None

    post = smooth[onset_pos:]
    q = max(2, len(post) // 4)
    early = median(post[:q])
    late = median(post[len(post) // 2:])
    peak = max(post)
    rise = peak - base
    tail_start = onset_pos + (m - onset_pos) // 2
    xs = [times[active[i]] for i in range(tail_start, m)]
    ys = smooth[tail_start:]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    end_slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    if rise > max(noise * 3, delta * 0.55) and late <= base + max(noise * 3, rise * 0.65) and peak - late > rise * 0.4 and early > base + noise and end_slope <= max(noise * 0.08, 0.001):
        peak_pos = onset_pos + post.index(peak)
        peak_time = times[active[peak_pos]]
        if peak_time - onset_time >= 2 and times[active[-1]] - peak_time >= 2:
            early_peak = max(smooth[split:min(m, split + 5)])
            fraction = 0.65 if early_peak - smooth[split] < 0.15 and peak - smooth[split] > 0.2 else 0.15
            onset_level = base + max(noise * 3, rise * fraction)
            onset_pos = next((j for j in range(split, m) if smooth[j] >= onset_level), onset_pos)
            onset_time = times[active[onset_pos]]
            if onset_pos < 6 or times[active[onset_pos - 1]] - times[active[0]] < 10:
                return "no_change", None
            if m - onset_pos < 7 or times[active[-1]] - onset_time < 14:
                return "no_change", None
            return "spike_recovery", onset_time

    trend = late - early
    if end_slope > max(noise * 0.08, 0.001) and trend > max(noise * 0.65, delta * 0.18) and late > base + delta * 0.55:
        if fit_onset is not None:
            onset_pos = fit_onset
            onset_time = times[active[onset_pos]]
        if onset_pos < 6 or times[active[onset_pos - 1]] - times[active[0]] < 10:
            return "no_change", None
        if m - onset_pos < 7 or times[active[-1]] - onset_time < 14:
            return "no_change", None
        return "sustained_rise", onset_time
    return "step_stable", onset_time


def main():
    source = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    target = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.glob("*.in")):
        data = json.loads(path.read_text(encoding="utf-8"))
        label, onset = classify(data["timestamps"], data["values"])
        result = json.dumps({"label": label, "onset_time": onset}, separators=(",", ":"), allow_nan=False)
        (target / (path.stem + ".out")).write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
