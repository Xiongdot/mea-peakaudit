"""Event windows in 10-ms bins for the attribution of Table II: an event rule written independently of netresp."""
import numpy as np


def events(x, gap, on):
    """Six electrodes per half; 50-ms occupancy, onset at >=on, offset at <=1.

    Starts whose events lack a subsequent offset are dropped. Runs with gap < gap
    bins are joined. This rule is deliberately separate from the implementation in
    netresp (netresp.peaknull.outer_events), so that Table II does not rest on it.
    """
    counts = np.c_[np.zeros(len(x), dtype=int), np.cumsum(x, axis=1)]
    recent = counts[:, 1:] - counts[:, np.maximum(0, np.arange(x.shape[1]) - 4)]
    active = (recent > 0).sum(axis=0)
    boundary = np.flatnonzero(np.r_[True, (active[1:] >= on) != (active[:-1] >= on)])
    starts = boundary[active[boundary] >= on]
    stops = np.flatnonzero(active <= 1)
    if len(starts) == 0:
        return []
    stop_index = np.searchsorted(stops, starts)
    valid = stop_index < len(stops)
    if not valid.any():
        return []
    starts, ends = starts[valid], stops[stop_index[valid]]
    distinct = np.r_[True, ends[1:] != ends[:-1]]
    starts, ends = starts[distinct], ends[distinct]
    split = np.flatnonzero(starts[1:] - ends[:-1] >= gap) + 1
    return list(zip(starts[np.r_[0, split]], ends[np.r_[split - 1, len(ends) - 1]]))
