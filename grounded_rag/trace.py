"""Per-query trace: what each stage did and how long it took (returned by the API, printed by ``ask --trace``)."""
from __future__ import annotations

import time
from contextlib import contextmanager


class Trace:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.stages: list[dict] = []
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str, **info):
        t = time.perf_counter()
        entry = {"stage": name, **info}
        try:
            yield entry
        finally:
            entry["ms"] = round(1000 * (time.perf_counter() - t), 2)
            if self.enabled:
                self.stages.append(entry)

    def to_dict(self) -> dict:
        return {"total_ms": round(1000 * (time.perf_counter() - self._t0), 2), "stages": self.stages}


def format_trace(trace: dict) -> str:
    lines = [f"trace · total {trace['total_ms']:.1f} ms"]
    for s in trace["stages"]:
        extra = {k: v for k, v in s.items() if k not in {"stage", "ms", "hits"}}
        lines.append(f"  {s['stage']:<10} {s['ms']:>8.1f} ms  {extra if extra else ''}".rstrip())
        for h in s.get("hits", [])[:10]:
            scores = " ".join(f"{k}={h[k]:.3f}" for k in ("score", "bm25", "dense", "rerank") if h.get(k) is not None)
            lines.append(f"      · {h['doc']} > {h['section'][:60]}  {scores}")
    return "\n".join(lines)
