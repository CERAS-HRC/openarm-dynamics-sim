"""The FEA Inputs tab reads a finished queue's computed inputs without recomputing loads."""
import csv
import json

import numpy as np

from arm_design import dashboard, fea_inputs as fi
from arm_design.analysis import edges, save_aggregate
from arm_design.fea import METRICS

GOV_HEADER = ['sample', 'phase', 'selected_for', 'role', 'from', 'point_x_m', 'point_y_m', 'point_z_m',
              *METRICS[:6], 'accel_x_m_s2', 'accel_y_m_s2', 'accel_z_m_s2', 'mass_kg',
              'omega_x_rad_s', 'omega_y_rad_s', 'omega_z_rad_s',
              'alpha_x_rad_s2', 'alpha_y_rad_s2', 'alpha_z_rad_s2', 'force_residual_N', 'moment_residual_Nm']


def _case_rows(sample, phase, selected_for, applied):
    """A fixed (reaction) row + apply rows that balance to zero, as governing-cases.csv stores them."""
    body = [0, 0, -9.81, 0.54, 0, 0, 0, 0, 0, 0, 0.0, 0.0]
    total = np.sum([a[1] for a in applied], axis=0)
    rows = [[sample, phase, selected_for, 'fixed (reaction check)', 'rs00', 0, 0, 0, *(-total), *body]]
    for other, load in applied:
        rows.append([sample, phase, selected_for, 'apply', other, .01, .02, .03, *load, *body])
    return rows


def _collect_ids(component, found):
    props = component.to_plotly_json().get('props', {}) if hasattr(component, 'to_plotly_json') else {}
    if isinstance(props.get('id'), dict):
        found.append(props['id'])
    children = props.get('children')
    for child in (children if isinstance(children, (list, tuple)) else [children]):
        if hasattr(child, 'to_plotly_json'):
            _collect_ids(child, found)
    return found


def _write_queue(tmp_path):
    queue = tmp_path/'queue-20990101-000000-test'
    (queue/'fea-inputs'/'l5').mkdir(parents=True)
    (queue/'fea-inputs'/'lever_to_l5').mkdir(parents=True)
    (queue/'queue.json').write_text(json.dumps({'options': {'force_n': 100.0, 'moment_nm': 10.0},
        'steps': [{'label': 'Aggressive sweeps · 0 kg · seed 0', 'folder': '01-sweep'},
                  {'label': 'Static + contact (bounds) · 0 kg · seed 0', 'folder': '02-bounds'}]}))

    def row(part, conn, **over):
        base = {f'{m}_{s}': 0.0 for m in METRICS[:6] for s in ('minimum', 'maximum')}
        base.update(part=part, connection=conn, force_N_maximum=0.0, force_test='T1', moment_Nm_maximum=0.0, moment_test='T1')
        base.update(over); return base
    summary = {'rows': [row('l5', 'l5 <- rs00', force_N_maximum=655., moment_Nm_maximum=59.),
                        row('l5', 'l5 <- l6', Fz_N_minimum=-822., Fz_N_maximum=682., force_N_maximum=828., force_test='T2'),
                        row('lever_to_l5', 'lever_to_l5 <- rs00_2', force_N_maximum=557.)],
               'spreads': {}, 'problems': [], 'tests': ['T1', 'T2']}
    (queue/'summary.json').write_text(json.dumps(summary))
    with (queue/'fea-inputs'/'l5'/'governing-cases.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(GOV_HEADER)
        # A replayable campaign case (phase carries the sweep/trial id) ...
        for r in _case_rows(0, 'Aggressive sweeps · 0 kg · seed 0: sweep 7: A -> B: sweep',
                            'min Fz_N -822 at l5 <- l6', [('l6', [10, 20, -822, 1, 2, 3]), ('lever_to_l5', [5, 0, 300, 0, 0, 0])]):
            w.writerow(r)
        # ... and a static bounds case (no sweep id, not replayable).
        for r in _case_rows(1, 'Static + contact (bounds) · 0 kg · seed 0 · clamped: clamped at tip: 9',
                            'max force_N 557 at l5 <- lever_to_l5', [('l6', [100, 200, 681, 4, 5, 6]), ('lever_to_l5', [50, 0, 150, 0, 0, 0])]):
            w.writerow(r)
    with (queue/'fea-inputs'/'lever_to_l5'/'governing-cases.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(GOV_HEADER)
        for r in _case_rows(0, 'Aggressive sweeps · 0 kg · seed 0: sweep 7: A -> B: sweep',
                            'max force_N 557 at lever_to_l5 <- rs00_2', [('lever', [0, 0, 557, 0, 0, 0])]):
            w.writerow(r)
    meta = {'interfaces': [
        {'label': 'l5 <- rs00', 'part': 'l5', 'kind': 'mate'},
        {'label': 'l5 <- l6', 'part': 'l5', 'kind': 'mate', 'role': 'bearing', 'linkage': 0},
        {'label': 'l5 <- lever_to_l5', 'part': 'l5', 'kind': 'mate', 'role': 'motor', 'linkage': 0},
        {'label': 'lever_to_l5 <- rs00_2', 'part': 'lever_to_l5', 'kind': 'mate', 'role': 'crank support', 'linkage': 0},
        {'label': 'lever_to_l5 <- lever', 'part': 'lever_to_l5', 'kind': 'mate', 'role': 'crank pin', 'linkage': 0}],
        'parts': [{'name': 'l5', 'bodies': ['l5', 'rs00_2', 'lever_to_l5', 'lever'], 'mass_kg': 0.54},
                  {'name': 'lever_to_l5', 'bodies': ['lever_to_l5'], 'mass_kg': 0.0, 'massless': True}]}
    run = queue/'01-sweep'/'campaign-0001'
    run.mkdir(parents=True)
    (run/'metadata.json').write_text(json.dumps(meta))
    (run/'model.mjb').write_bytes(b'')  # presence only, for model_source
    (run/'run.json').write_text(json.dumps(dict(scenario='campaign', status='complete', trials=1, counted=1,
                                                interfaces=meta['interfaces'])))
    nbins = len(edges())-1
    counts = np.zeros((5, 8, nbins), dtype=np.int64); counts[1, 2, 10] = 7
    agg = dict(count=7, counts=counts, total=np.zeros((5, 8)), squares=np.zeros((5, 8)),
               minimum=np.full((5, 8), -5.0), maximum=np.full((5, 8), 9.0))
    save_aggregate(run, 'random', 'accepted', agg, 1, 1)
    return queue, meta


def test_envelope_cases_and_instructions(tmp_path):
    queue, meta = _write_queue(tmp_path)
    assert fi.queue_parts(queue) == ['l5', 'lever_to_l5']
    assert fi.envelope_extreme(queue, 'l5', 'l5 <- l6', 'Fz_N') == (-822., 682.)
    cases = fi.cases(queue, 'l5')
    assert len(cases) == 2
    for c in cases:
        assert abs(c['residual_n']) < 1e-9
        total = np.sum([[float(r[m]) for m in METRICS[:6]] for r in c['rows']], axis=0)
        assert np.allclose(total, 0, atol=1e-6)
    fixed, applied = fi.instructions_compact(meta, 'l5')
    assert fixed == 'rs00'
    assert [m for m, _ in applied] == ['l6', 'lever_to_l5']
    assert 'swivel-bearing' in dict(applied)['l6'] and 'crank/motor' in dict(applied)['lever_to_l5']


def test_envelope_stats_overrides_observed_with_full_envelope(tmp_path):
    queue, meta = _write_queue(tmp_path)
    combined, contributors, missing = fi.combined_stats(queue)
    assert not missing and len(contributors) == 1 and combined['count'] == 7
    stats = fi.envelope_stats(queue, 'l5', combined, meta['interfaces'])
    fz = METRICS.index('Fz_N')
    # Observed min/max for l5<-l6 now reflect the cross-test envelope (incl. static bounds)...
    assert stats['minimum'][1, fz] == -822. and stats['maximum'][1, fz] == 682.
    # ... while the distribution counts that drive the percentile sliders are preserved.
    assert stats['counts'][1, fz, 10] == 7


def test_replayable_cases_resolves_campaign_and_skips_bounds(tmp_path):
    queue, meta = _write_queue(tmp_path)
    picks = fi.replayable_cases(queue, 'l5')
    assert len(picks) == 1  # the bounds case has no sweep id
    c = picks[0]
    assert c['trial'] == 7 and c['metric'] == 'Fz_N' and c['extreme'] == 'minimum'
    assert c['interface'] == 1  # index of 'l5 <- l6'
    assert c['path'].endswith('01-sweep/campaign-0001')
    assert fi.model_source(queue) is not None


def test_extreme_rows_are_sortable_and_resolve_the_setting_trial(tmp_path):
    queue, meta = _write_queue(tmp_path)
    rows = fi.extreme_rows(queue, 'l5')
    # The signed min/max of every non-zero component, sortable by value.
    low = min(rows, key=lambda r: r['value'])
    assert low['value'] == -822. and low['connection'] == 'l5 <- l6' and low['metric'] == 'Fz_N'
    assert low['extreme'] == 'minimum' and low['play'] == '▶ replay' and low['trial'] == 7
    assert low['interface'] == 1 and low['path'].endswith('01-sweep/campaign-0001')
    # The matching max had no setting case in the fixture -> shown but not replayable.
    hi = next(r for r in rows if r['connection'] == 'l5 <- l6' and r['metric'] == 'Fz_N' and r['extreme'] == 'maximum')
    assert hi['value'] == 682. and hi['play'] == 'static' and not hi['path']


def test_fea_table_namespaces_ids_and_shows_envelope(tmp_path):
    queue, meta = _write_queue(tmp_path)
    stats = fi.envelope_stats(queue, 'l5', fi.combined_stats(queue)[0], meta['interfaces'])
    table, _, _ = dashboard.fea_table(meta['interfaces'], stats, [], 'l5', queue, 'time', scope='fea',
                                      reset_id='fea-reset-tail-percentiles')
    ids = _collect_ids(table, [])
    metrics = {i['metric'] for i in ids}
    # Every slider/readout/data id is namespaced so it cannot collide with the Viewer's.
    assert metrics and all('|fea' in m for m in metrics)
    assert not any(m in METRICS[:6] for m in metrics)
    # Viewer scope keeps the bare metric id (regression guard for the shared refactor).
    viewer, _, _ = dashboard.fea_table(meta['interfaces'], stats, [], 'l5', queue, 'time')
    assert 'Fx_N' in {i['metric'] for i in _collect_ids(viewer, [])}


def test_dashboard_builds_and_serves_csv(tmp_path):
    queue, meta = _write_queue(tmp_path)
    assert dashboard.fea_instruction_view(queue, 'l5') is not None
    assert dashboard.fea_cases_view(queue, 'l5') is not None
    client = dashboard.create_app(str(tmp_path)).server.test_client()
    r = client.get(f'/fea-inputs.csv?queue={queue}&part=l5')
    assert r.status_code == 200 and 'attachment' in r.headers['Content-Disposition']
    assert r.data.decode().splitlines()[0] == ','.join(GOV_HEADER)
    assert client.get(f'/fea-inputs.csv?queue={queue}&part=all').status_code == 200
    assert client.get('/fea-inputs.csv?queue=/etc&part=all').status_code == 404
