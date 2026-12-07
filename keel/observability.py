"""Module 0x06 — observability: when it breaks at 3 a.m., logs and metrics are all you have.

    logs     one JSON line per event: searchable ("all errors of user alice"), and NO secrets in them
    metrics  numbers Prometheus scrapes from GET /metrics: how many requests, how slow
    p95      the latency 95% of users get: averages hide the slow ones

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import json
import math
import re
import threading

# =====================================================================================================
# TASK 1 — a JSON log line that can't leak a key
#
# log_line(event, **fields) -> a one-line JSON string, keys sorted:  {"event": event, **fields}
#   redaction (an API key in a log file IS a leaked key):
#   - a field whose NAME contains "key", "token", "secret" or "password" (any case) -> value "***"
#   - in every string VALUE, replace anything matching  sk-[A-Za-z0-9_-]{8,}  with "sk-***"
#     (keys pasted inside an error message or a prompt)
# =====================================================================================================

def log_line(event, **fields):  # TASK 0x06.1
    for field, value in fields.items():
        if any(word in field.lower() for word in ("key", "token", "secret", "password")):
            fields[field] = "***"
        elif isinstance(value, str):
            fields[field] = re.sub(r"sk-[A-za-z0-9_-]{8,}", "sk-***", value)
    data = {"event": event, **fields}
    return json.dumps(data, sort_keys=True)


# =====================================================================================================
# TASK 2 — metrics in the Prometheus text format
#
# Metrics():
#   inc(name, **labels)          a counter +1, one counter per (name, labels)   e.g. inc("requests_total", status="200")
#   observe(name, seconds)       a histogram with BUCKETS: count how many values are <= each bucket bound
#   render() -> str              the text Prometheus reads, one sample per line:
#       requests_total{status="200"} 3                     (labels sorted by name; no labels -> just  name 3)
#       latency_seconds_bucket{le="0.1"} 1                 (one line per bucket, CUMULATIVE: values <= le)
#       latency_seconds_bucket{le="+Inf"} 4                (+Inf = all values)
#       latency_seconds_count 4
#       latency_seconds_sum 2.75
#   Thread-safe (a Lock).
# =====================================================================================================

BUCKETS = (0.1, 0.5, 1.0, 2.0, 5.0)


class Metrics:
    def __init__(self):  # TASK 0x06.2
        self.counter = {}
        self.histograms = {}
        self.lock = threading.Lock()


    def inc(self, name, **labels):  # TASK 0x06.2
        label_tuple = tuple(sorted(labels.items()))
        key = (name, label_tuple)
        with self.lock:
            self.counter[key] = self.counter.get(key, 0) + 1

    def observe(self, name, seconds):  # TASK 0x06.2
        with self.lock:
            if name not in self.histograms:
                self.histograms[name] = {
                    "count": 0, 
                    "sum": 0.0,
                    "buckets": {bound: 0 for bound in BUCKETS}
                }

            histogram = self.histograms[name]
            histogram["count"] += 1
            histogram["sum"] += seconds

            for bound in BUCKETS:
                if seconds <= bound:
                    histogram['buckets'][bound] += 1


    def render(self):  # TASK 0x06.2
        with self.lock:
            lines = []

            for (name, label_tuple), count in sorted(self.counter.items()):
                if label_tuple:
                    labels = ",".join(
                        f'{key}="{value}"'
                        for key, value in label_tuple
                    )
                    lines.append(f"{name}{{{labels}}} {count}")
                else:
                    lines.append(f"{name} {count}")

            for name, histogram in sorted(self.histograms.items()):
                for bound in BUCKETS:
                    count = histogram["buckets"][bound]
                    lines.append(
                        f'{name}_bucket{{le="{bound}"}} {count}'
                    )
                lines.append(
                    f'{name}_bucket{{le="+Inf"}} {histogram["count"]}'
                )
                lines.append(f'{name}_count {histogram["count"]}')
                lines.append(f'{name}_sum {histogram["sum"]:g}')
        return "\n".join(lines) + ("\n" if lines else "")


# =====================================================================================================
# TASK 3 — percentiles
#
# percentile(values, p) -> float     (nearest-rank method)
#   sort the values; rank = ceil(p / 100 * n); return the value at that rank (rank 1 = the smallest).
#   p = 0 -> the smallest value.  Empty list -> raise ValueError.
#   Example: [1, 2, 3, ..., 100], p=95 -> 95.
# =====================================================================================================

def percentile(values, p):
    if values == []:
        raise ValueError("Empty list")
    
    values = sorted(values)
    rank = math.ceil(p / 100 * len(values))
    if p == 0 or rank == 1:
        return values[0]
    return values[rank - 1]
   