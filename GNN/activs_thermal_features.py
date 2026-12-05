"""Label-free scheduled features and stable source branch order for intact ACTIVSg2000."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .activs_source import load_activs
from .activs_thermal_probe import design, source_units
from .ieee_benchmark import BUS_FEATURES, _features, _rated_thermal
from .thermal_reference import DCThermalReference

FEATURES = [f"{side}_{f}" for side in ("from", "to") for f in BUS_FEATURES] + [
    "continuous_rating_mva", "is_cross_voltage_impedance", "base_thermal_loading_percent",
    "dc_base_ac_thermal_loading_percent"]

THERMAL_ARCHITECTURE = "activsg2000_intact_thermal_residual_sage_v1"
THERMAL_TARGET = {"normal_rate": "MATPOWER rateA, maximum terminal MVA", "limit_percent": 100,
                  "tolerance_percentage_points": 1e-8, "condition": "intact"}


def code_hashes() -> dict[str, str]:
    """Identify the numerical schedule, feature, model and training implementation."""
    names = ("activs_thermal_probe.py", "activs_thermal_learning.py", "activs_thermal_features.py",
             "thermal_reference.py", "activs_source.py", "ieee_benchmark.py", "gnn_clean.py")
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}


class ThermalStudyCase:
    """Prepare one solved intact source reference and build proposed operating points."""

    def __init__(self, path: Path):
        self.base, self.source = load_activs(path)
        self.units = source_units(path, self.base)
        self.physics = DCThermalReference.from_solved_base(self.base)
        x, _, self.a, self.b = _features(self.base, 1.0, False)
        template, self.base_loading = _rated_thermal(self.base, x, self.a, self.b, "activsg2000")
        if list(self.physics.entity_ids) != template.entity_ids:
            raise ValueError("AC targets and the DC approximation have different branch order.")
        if not np.allclose(self.physics.zero_change_loading_percent, self.base_loading, rtol=1e-8, atol=1e-8):
            raise ValueError("Reference branch loadings disagree at zero scheduling change.")
        self.static = template.x[:, -2:].numpy()
        self.edges = template.edge_index

    def branches(self) -> pd.DataFrame:
        """Return original MATPOWER row and terminal IDs in the model's source-aligned order."""
        rows = pd.concat([self.base[k] for k in ("line", "impedance")], ignore_index=True)
        source_ids = rows.source_branch_row.to_numpy(dtype=int) + 1
        if set(source_ids) != set(range(1, len(rows)+1)):
            raise ValueError("Incomplete source MATPOWER branch-row mapping.")
        return pd.DataFrame({"matpower_branch_row_1based": source_ids,
                             "source_from_bus": rows.from_bus.to_numpy(dtype=int),
                             "source_to_bus": rows.to_bus.to_numpy(dtype=int),
                             "converted_entity_id": self.physics.entity_ids,
                             "source_rate_a_mva": rows.source_rate_a_mva.to_numpy(),
                             "intact_base_loading_percent": self.base_loading})

    def scheduled(self, seed: int, index: int) -> tuple[Data, Any, np.ndarray, dict]:
        """Build source-ordered branch features using the base and proposed schedules alone."""
        if min(seed, index) < 0:
            raise ValueError("Scenario seed and index must be nonnegative.")
        net = deepcopy(self.base)
        p, record = design(net, self.source, self.units, seed, index)
        for kind in ("gen", "sgen"):
            pos, rows = self.units["members"][kind]
            net[kind].loc[rows, "p_mw"] = p[pos]
        x, _, _, _ = _features(net, record["system_load_scale"], False)
        ref, row = self.units["members"]["ext_grid"]
        x[net.bus.index.get_indexer(net.ext_grid.loc[row, "bus"]), 4] += p[ref]
        loading = np.asarray(self.physics.predict(net), dtype=float)
        features = np.column_stack((x[self.a], x[self.b], self.static, self.base_loading, loading))
        if features.shape != (len(self.a), len(FEATURES)) or not np.isfinite(features).all():
            raise ValueError("Invalid scheduled thermal features.")
        graph = Data(x=torch.tensor(features, dtype=torch.float32), edge_index=self.edges,
                     scenario_id=f"intact-{index:06d}", physics_loading=torch.from_numpy(loading.copy()))
        return graph, net, p, record
