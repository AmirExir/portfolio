"""Drive the same visible study and document selectors as an AEGLab browser session."""
import json

import pandas as pd
from streamlit.testing.v1 import AppTest

from GNN.aeg_navigation import AREAS


def go_to(app: AppTest, section: str) -> AppTest:
    """Select the study area and then its document view, preserving the session."""
    area = next(name for name, views in AREAS.items() if section in views)
    control = app.radio(key="aeg_work_area")
    if control.value != area:
        control.set_value(area).run()
    if len(AREAS[area]) > 1:
        view = next(r for r in app.radio if r.label == f"{area} view")
        if view.value != section:
            view.set_value(section).run()
    return app


def drawing_spec(app: AppTest) -> dict:
    """Read the real Plotly figure sent to the interactive network component."""
    for element in app.get("component_instance"):
        args = json.loads(element.proto.json_args)
        if args.get("mode") == "drawing":
            return json.loads(args["figure"])
    raise AssertionError("No interactive network drawing was rendered")


def record_table(app: AppTest) -> pd.DataFrame:
    """Read the actual source-aligned records sent to the interactive equipment table."""
    for element in app.get("component_instance"):
        args = json.loads(element.proto.json_args)
        if args.get("mode") == "sheet":
            table = json.loads(args["frame"])
            return pd.DataFrame(table["data"], columns=table["columns"])
    raise AssertionError("No interactive equipment table was rendered")
