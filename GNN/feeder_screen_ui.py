"""Interactive inference from locally saved public-feeder power-flow screens."""
from __future__ import annotations

import hashlib
from importlib import util
from pathlib import Path

import streamlit as st

from GNN.model_artifact import load_package
from GNN.network_screen_link import SEED_HELP, inspect_screen
from GNN.gnn_device_ui import device_picker, show_run_device
from GNN.gnn_comparison import compare_alerts
from GNN.demo_assets import screen_directory
from GNN import predict_radial
from GNN.residual_screen import load_screen
from GNN.study_charts import feeder_voltage_map, source_feeder_layout, verified_feeder_plot

cached_layout = st.cache_data(max_entries=8, show_spinner=False)(source_feeder_layout)


@st.cache_data(max_entries=16, show_spinner=False)
def checkpoint_metadata(path: Path, digest: str) -> dict:
    """Read the validated operating contract only when the selected package changes."""
    _, metadata = load_screen(path)
    if metadata['artifact_sha256'] != digest:
        raise ValueError('Checkpoint changed while loading. Select it again.')
    return metadata


def clear_result() -> None:
    """Remove an obsolete or failed run from the current session."""
    st.session_state.pop('feeder_result', None)
    st.session_state.pop('feeder_configuration', None)


def render_feeder(*, embedded: bool = False) -> None:
    """Render the case-specific screen on the app page or within the AEGLab study desk."""
    (st.subheader if embedded else st.title)('Feeder screening')
    if not embedded:
        st.markdown("[Open a case in AEGLab ↗](./AEGLab)")
    st.write('Estimate bus voltages or equipment loading for a new operating point on a public test feeder.')
    screen_dir = screen_directory("feeder")
    try:
        checkpoints = sorted(p.name for p in screen_dir.glob('*.gmodel') if p.is_file())
    except OSError as exc:
        clear_result()
        st.error(f'Cannot read the checkpoint directory {screen_dir}. {exc}')
        return
    if not checkpoints:
        clear_result()
        st.info(f'No physical screen checkpoints were found in {screen_dir}. Set GNN_SCREEN_DIR to a completed '
                'GNN.run_ac_study output directory, or run a study to create checkpoints.')
        return
    example = "mv_oberrhein-thermal.gmodel"
    default_model = checkpoints.index(example) if embedded and example in checkpoints else 0
    selected = st.selectbox('Physical screen checkpoint', checkpoints, index=default_model)
    path = screen_dir / selected
    try:
        digest = hashlib.sha256(load_package(path)).hexdigest()
        meta = checkpoint_metadata(path, digest)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        clear_result()
        st.error(f'Cannot use checkpoint {selected}. {exc}')
        return

    mode = meta['mode']
    case = meta['case']
    if mode == 'voltage':
        metric, unit, radius_unit = 'vm_pu', 'pu', 'pu'
        target = 'Bus voltage'
        criteria = 'Study violation below 0.95 pu or above 1.05 pu. Equality falls inside the study band.'
    else:
        metric, unit, radius_unit = 'loading_percent', '% of rated current', 'percentage points'
        target = 'Branch thermal loading'
        criteria = 'Study violation above 100% of continuous rated current on an active line or two-winding transformer.'
    columns = st.columns(3)
    columns[0].metric('Source case', case)
    columns[1].metric('Prediction target', target)
    columns[2].metric('Unit', unit)
    st.caption(criteria)
    with st.expander('Model and case provenance'):
        st.text(f'Model SHA-256  {digest}\nSource SHA-256  {meta["source_case_sha256"]}')
        st.write('Independent scenario draws on a fixed balanced, intact feeder topology. Calibration applies to the study sampling distribution.')

    if util.find_spec('pandapower') is None:
        clear_result()
        st.error('Feeder screening requires pandapower. Install GNN/requirements-ac.txt in the Streamlit environment and reload this page.')
        return
    featured = embedded and selected == example and "mv_oberrhein-1803-195" in meta["training"]["splits"].get("test", [])
    if featured:
        st.caption("The example starts at the highest-demand operating point in this checkpoint’s test split.")
    cols = st.columns(2)
    seed = cols[0].number_input('Operating-point seed', min_value=0, value=1803 if featured else 302, step=1, help=SEED_HELP)
    index = cols[1].number_input('Scenario index', min_value=0, value=195 if featured else 0, step=1)
    verify = st.checkbox('Verify against AC power flow', value=embedded, help='Solve the selected operating point and compare each prediction with the reference.')
    device = device_picker('feeder_seeded_compute')
    config = (str(path), digest, seed, index, verify, device)
    if st.session_state.get('feeder_configuration') != config:
        clear_result()
    if st.button('Run feeder screen', type='primary'):
        clear_result()
        try:
            with st.spinner('Scoring the operating point…'):
                rows = predict_radial.predict_feeder(path, case, seed=int(seed), scenario_index=int(index), verify_ac=verify, device=device)
            if set(rows.model_sha256) != {digest}:
                raise ValueError('The checkpoint changed during scoring. Run the selected checkpoint again.')
            st.session_state['feeder_result'] = rows
            st.session_state['feeder_configuration'] = config
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            st.error(f'Feeder screening failed. {exc}')

    if 'feeder_result' in st.session_state:
        rows = st.session_state['feeder_result']
        inspect_screen(case, f"feeder_{mode}", seed, index, embedded=embedded)
        show_run_device(rows)
        st.caption(f"{case} · seed {int(seed)} · scenario {int(index)} · {rows.training_run_split.iloc[0]} operating point")
        counts = st.columns(4)
        counts[0].metric('Equipment scored', len(rows))
        counts[1].metric('Predicted violations', int(rows.point_violation.sum()))
        counts[2].metric('Band intersects violation', int(rows.review_band_intersects_violation.sum()))
        counts[3].metric('Requires AC review', int(rows.requires_ac_review.sum()))
        if meta['radius'] is None:
            st.caption('Calibration produced an unbounded review interval. Every entity is flagged.')
        else:
            st.caption(f'The review band extends {meta["radius"]:.4g} {radius_unit} on each side of a prediction. '
                       'A flag means that band reaches outside the study limits.')
        if rows.outside_physical_range.any():
            st.warning(f'{int(rows.outside_physical_range.sum())} estimates fall outside the physical range. Inspect the AC reference for these records.')
        table_cols = {'entity_id': 'Entity ID', f'radial_{metric}': f'Radial estimate ({unit})',
                      f'predicted_{metric}': f'Prediction ({unit})', 'point_violation': 'Predicted violation',
                      'review_band_intersects_violation': 'Band intersects violation',
                      'outside_physical_range': 'Outside physical range',
                      'pre_solve_requires_ac_review': 'Flagged before AC solve', 'requires_ac_review': 'Requires AC review'}
        if verify:
            if embedded:
                comparison = compare_alerts(rows.point_violation, rows.ac_violation)
                st.caption(f"Dispatch verification · {comparison.detected:,} detected · {comparison.false_alerts:,} false alarms · "
                           f"{comparison.missed:,} missed · {comparison.score_summary()}")
            error_key = 'error_pu' if mode == 'voltage' else 'error_percentage_points'
            verified = st.columns(3)
            verified[0].metric('AC violations', int(rows.ac_violation.sum()))
            verified[1].metric('Missed by point prediction', int((rows.ac_violation & ~rows.point_violation).sum()))
            verified[2].metric('Mean absolute error', f'{rows[error_key].abs().mean():.4g} {radius_unit}')
            view = st.radio("Voltage comparison", ["Agreement with AC", "Feeder topology"], horizontal=True
                            ) if mode == "voltage" else "Agreement with AC"
            if view == "Feeder topology":
                try:
                    layout = cached_layout(case, meta["source_case_sha256"])
                    st.plotly_chart(feeder_voltage_map(rows, layout), use_container_width=True)
                    st.caption("Segments join the endpoints of energized through-connections at source bus coordinates. "
                               "Co-located terminals can overlap. Hover over a bus to see both voltages in pu.")
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    st.warning(f"The electrical results are available in the table. Cannot display the source layout. {exc}")
            else:
                st.subheader("Prediction against AC power flow")
                st.plotly_chart(verified_feeder_plot(rows, mode), use_container_width=True)
                st.caption("Each marker is one equipment observation. The diagonal shows exact agreement. "
                           "Dotted lines mark the study limits. Hover to identify a bus or branch.")
            table_cols.update({f'ac_{metric}': f'AC reference ({unit})', 'ac_violation': 'AC violation',
                               error_key: f'Prediction minus AC ({radius_unit})'})
        display = rows
        if embedded and mode == "thermal":
            sort_by = "ac_loading_percent" if verify else "predicted_loading_percent"
            display = rows.sort_values(sort_by, ascending=False, kind="stable")
            if len(display):
                peak = display.iloc[0]
                reference = f" · AC {peak.ac_loading_percent:.2f}%" if verify else ""
                st.caption(f"Peak loading · {peak.entity_id} · GNN {peak.predicted_loading_percent:.2f}%{reference}")
        st.dataframe(display.loc[:, list(table_cols)].rename(columns=table_cols), hide_index=True, use_container_width=True)
        st.download_button('Download equipment predictions', rows.to_csv(index=False).encode('utf-8'),
                           file_name=f'{case}-{mode}-seed{seed}-{index}.csv', mime='text/csv')
