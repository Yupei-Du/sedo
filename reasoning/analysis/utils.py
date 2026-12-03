"""Shared OOD reporting intervals and count aggregation."""

import pandas as pd

# First OOD horizon, start of far OOD, exclusive end, fine bin width.
BINS = {"gsm": (26, 41, 61, 5), "quickselect": (140, 300, 380, 40),
        "maze": (200, 500, 650, 50)}


def summarize(frame, task, groups, **aggregations):
    """Aggregate the same observations at the three reporting resolutions."""
    low, middle, high, width = BINS[task]
    tables = []
    for scope, edges in [("ood", [low, high]), ("paper", [low, middle, high]),
                         ("fine", range(low, high + 1, width))]:
        horizons = pd.cut(frame.horizon, edges, right=False)
        table = frame.groupby([horizons, *groups], observed=True).agg(**aggregations)
        tables.append(table.reset_index().assign(scope=scope))
    return pd.concat(tables, ignore_index=True)
