"""Recording container and spike-train helpers shared by every dataset loader."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import numpy as np


@dataclass
class Recording:
    """One recording of one experimental unit (a well, a chip, a dish).

    Spike times are in seconds from the start of the recording; [t0, t1] is the observation window
    (the nominal recording span, not first-to-last spike), so silent stretches at either end count.
    """
    dataset: str                       # e.g. "tampere_rat"
    unit: str                          # e.g. well label "A8"
    stage: str                         # "baseline" | "post" | "single"
    condition: str                     # treatment label for this unit, e.g. "Gabazine", "Control"
    trains: Dict[str, np.ndarray]      # electrode id -> sorted spike times (s)
    t0: float
    t1: float
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ basic properties
    @property
    def duration(self) -> float:
        return float(self.t1 - self.t0)

    @property
    def electrodes(self) -> List[str]:
        return sorted(self.trains)

    @property
    def n_spikes(self) -> int:
        return int(sum(v.size for v in self.trains.values()))

    def pooled(self, electrodes: Iterable[str] | None = None) -> np.ndarray:
        """All spike times of the chosen electrodes, sorted."""
        keys = list(electrodes) if electrodes is not None else self.electrodes
        parts = [self.trains[k] for k in keys if k in self.trains and self.trains[k].size]
        if not parts:
            return np.empty(0)
        out = np.concatenate(parts)
        out.sort()
        return out

    def pooled_with_ids(self, electrodes: Iterable[str] | None = None) -> Tuple[np.ndarray, np.ndarray]:
        """(times, electrode index) for the chosen electrodes, sorted by time. Index refers to the
        position in the sorted list of chosen electrodes."""
        keys = sorted(electrodes) if electrodes is not None else self.electrodes
        times, ids = [], []
        for i, k in enumerate(keys):
            tr = self.trains.get(k, np.empty(0))
            times.append(tr)
            ids.append(np.full(tr.size, i, dtype=np.int32))
        if not times:
            return np.empty(0), np.empty(0, dtype=np.int32)
        t = np.concatenate(times)
        e = np.concatenate(ids)
        order = np.argsort(t, kind="stable")
        return t[order], e[order]

    # ------------------------------------------------------------------ derived recordings
    def window(self, t0: float, t1: float) -> "Recording":
        """Restrict to [t0, t1) (absolute times kept)."""
        t0 = max(float(t0), self.t0)
        t1 = min(float(t1), self.t1)
        trains = {k: v[(v >= t0) & (v < t1)] for k, v in self.trains.items()}
        return Recording(self.dataset, self.unit, self.stage, self.condition, trains, t0, t1,
                         dict(self.meta))

    def subset(self, electrodes: Iterable[str]) -> "Recording":
        keep = set(electrodes)
        trains = {k: v for k, v in self.trains.items() if k in keep}
        return Recording(self.dataset, self.unit, self.stage, self.condition, trains, self.t0,
                         self.t1, dict(self.meta))

    def firing_rates(self) -> Dict[str, float]:
        d = self.duration
        return {k: (v.size / d if d > 0 else 0.0) for k, v in self.trains.items()}


def active_electrodes(rec: Recording, min_rate_hz: float) -> List[str]:
    """Electrodes whose mean rate over the recording is at least `min_rate_hz`."""
    return sorted(k for k, r in rec.firing_rates().items() if r >= min_rate_hz)


def binned_counts(rec: Recording, bin_s: float, electrodes: Iterable[str] | None = None
                  ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Spike counts per electrode per bin.

    Returns (counts[n_electrodes, n_bins], bin_edges, electrode_order). Bins tile [t0, t1); a last
    partial bin is dropped so that every bin has the same width.
    """
    keys = sorted(electrodes) if electrodes is not None else rec.electrodes
    n_bins = int(np.floor(rec.duration / bin_s + 1e-9))
    edges = rec.t0 + np.arange(n_bins + 1) * bin_s
    counts = np.zeros((len(keys), n_bins), dtype=np.int32)
    for i, k in enumerate(keys):
        tr = rec.trains.get(k)
        if tr is None or tr.size == 0 or n_bins == 0:
            continue
        idx = np.floor((tr - rec.t0) / bin_s).astype(np.int64)
        idx = idx[(idx >= 0) & (idx < n_bins)]
        np.add.at(counts[i], idx, 1)
    return counts, edges, keys
