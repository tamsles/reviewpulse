"""`reviewpulse monitor summary` (spec 05, MON-02).

Groups events by (loaded_release_id, source). Groups with fewer than `min_events`
events only report counts. There are no real impressions or clicks, so nothing here
measures online recommendation quality (C-12).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

INSUFFICIENT = "INSUFFICIENT_DATA"


def _summarize_group(events: list[dict[str, Any]], min_events: int) -> dict[str, Any]:
    """Latency covers all requests; the two rates cover HTTP 200 responses only."""
    status_class = [e["http_status"] // 100 for e in events]
    out: dict[str, Any] = {
        "status": INSUFFICIENT,
        "requests": len(events),
        "http_2xx": status_class.count(2),
        "http_4xx": status_class.count(4),
        "http_5xx": status_class.count(5),
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "fallback_rate": None,
        "empty_rate": None,
    }
    if len(events) < min_events:
        return out
    out["status"] = "OK"
    p50, p95 = np.percentile([e["latency_ms"] for e in events], [50, 95])
    out["latency_p50_ms"], out["latency_p95_ms"] = float(p50), float(p95)
    ok = [e for e in events if e["http_status"] == 200]
    if ok:
        out["fallback_rate"] = sum(1 for e in ok if e["fallback_used"]) / len(ok)
        out["empty_rate"] = sum(1 for e in ok if e["returned_item_count"] == 0) / len(ok)
    return out


def summarize(events: list[dict[str, Any]], min_events: int = 20) -> dict[str, Any]:
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for e in events:
        groups[(e["loaded_release_id"], e["source"])].append(e)
    rows = [
        {"loaded_release_id": release_id, "source": source, **_summarize_group(group, min_events)}
        for (release_id, source), group in sorted(
            groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
        )
    ]
    return {"total_events": len(events), "groups": rows}
