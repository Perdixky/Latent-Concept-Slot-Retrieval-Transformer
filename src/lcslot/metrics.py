"""Metric aggregation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MetricAverager:
    totals: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def update(self, values: dict[str, float]) -> None:
        for name, value in values.items():
            self.totals[name] = self.totals.get(name, 0.0) + float(value)
            self.counts[name] = self.counts.get(name, 0) + 1

    def averages(self) -> dict[str, float]:
        return {
            name: total / self.counts[name]
            for name, total in self.totals.items()
            if self.counts.get(name, 0) > 0
        }


def duplicate_preservation_count(groups) -> int:
    seen: set[int] = set()
    duplicates = 0
    for group in groups:
        for item in group.items:
            index = item.entry.index
            if index in seen:
                duplicates += 1
            seen.add(index)
    return duplicates
