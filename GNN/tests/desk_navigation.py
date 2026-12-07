"""Drive the same visible study and document selectors as an AEGLab browser session."""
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
