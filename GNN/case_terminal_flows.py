"""Recover original source-terminal AC flows from a pandapower conversion."""
from __future__ import annotations

import numpy as np


def source_terminal_flows(net, branches: list[dict]) -> np.ndarray:
    """Return terminal MW/Mvar in original circuit orientation, including parallel circuits."""
    lookup = net._from_ppc_lookups["branch"]
    if sorted(lookup.index) != list(range(len(branches))):
        raise ValueError("Source and converted branch inventories disagree.")
    flows = np.empty((len(branches), 4))
    terminals = np.array([(b["from_bus"], b["to_bus"]) for b in branches])
    for kind, rows in lookup.groupby("element_type"):
        sides = {"line": ("from", "to"), "impedance": ("from", "to"), "trafo": ("hv", "lv")}.get(kind)
        if sides is None:
            raise ValueError(f"Unverified converted branch type {kind}.")
        first, second = sides
        ends = net[kind].loc[rows.element, [f"{first}_bus", f"{second}_bus"]].to_numpy()
        results = net[f"res_{kind}"].loc[rows.element, [
            f"p_{first}_mw", f"q_{first}_mvar", f"p_{second}_mw", f"q_{second}_mvar"]].to_numpy()
        original = terminals[rows.index]
        forward = (ends == original).all(axis=1)
        reversed_ends = (ends[:, ::-1] == original).all(axis=1)
        if not np.all(forward | reversed_ends):
            raise ValueError("A converted branch lost its source terminal identity.")
        flows[rows.index] = np.where(forward[:, None], results, results[:, [2, 3, 0, 1]])
    if not np.isfinite(flows).all():
        raise ValueError("Incomplete AC terminal flows.")
    return flows
