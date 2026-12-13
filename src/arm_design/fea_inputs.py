"""Read a finished Test queue's computed FEA inputs for the dashboard: per-part screening
envelope, balanced load cases, linkage-aware application instructions, a combined screening
histogram, and CSV exports. Never computes loads: it only reads what the queue already wrote
(summary.json, fea-inputs/<part>/governing-cases.csv) plus each run's distribution aggregate."""
import csv
import io
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .analysis import edges, empty_aggregate, fold_aggregate, load_aggregate
from .fea import METRICS

ROLE_NOTES = {
    'bearing': 'combined J6 swivel-bearing pair — apply at the given midpoint, do not split',
    'motor': 'crank/motor drive force into this part',
    'rocker pin': 'lever rocker-pin force',
    'crank support': 'crank mount at the motor',
    'crank pin': 'crank-to-lever pin',
    'lever crank end': 'lever end at the crank pin',
    'lever rocker end': 'lever end at the rocker pin',
}


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def summary(queue):
    return read_json(Path(queue)/'summary.json', {}) or {}


def queue_caps(queue):
    opts = (read_json(Path(queue)/'queue.json', {}) or {}).get('options', {})
    return dict(force_n=opts.get('force_n'), moment_nm=opts.get('moment_nm'))


# The tool/end-effector is not a structural part to size; hide it from the FEA tab.
HIDDEN_PARTS = {'base_2'}


def queue_parts(queue):
    """Parts that have FEA inputs, in summary order with any stragglers appended."""
    rows, seen, parts = summary(queue).get('rows', []), set(HIDDEN_PARTS), []
    for r in rows:
        if r['part'] not in seen:
            seen.add(r['part']); parts.append(r['part'])
    folder = Path(queue)/'fea-inputs'
    if folder.exists():
        for p in sorted(folder.iterdir()):
            if p.is_dir() and (p/'governing-cases.csv').exists() and p.name not in seen:
                seen.add(p.name); parts.append(p.name)
    return parts


def part_rows(queue, part):
    return [r for r in summary(queue).get('rows', []) if r['part'] == part]


def envelope_extreme(queue, part, connection, metric):
    """(minimum, maximum) from the cross-test envelope for one connection/component, or (None, None)."""
    for r in part_rows(queue, part):
        if r['connection'] == connection:
            return r.get(f'{metric}_minimum'), r.get(f'{metric}_maximum')
    return None, None


def cases(queue, part):
    """Balanced simultaneous load cases from governing-cases.csv, grouped by sample."""
    path = Path(queue)/'fea-inputs'/part/'governing-cases.csv'
    if not path.exists():
        return []
    groups = OrderedDict()
    with path.open() as f:
        for row in csv.DictReader(f):
            groups.setdefault(row['sample'], []).append(row)
    out = []
    for sample, rows in groups.items():
        head = rows[0]
        out.append(dict(sample=sample, phase=head['phase'], selected_for=head['selected_for'],
                        residual_n=float(head['force_residual_N']), residual_nm=float(head['moment_residual_Nm']),
                        rows=rows))
    return out


def metadata(queue):
    """One run's metadata.json (same model across the queue) for interface roles and part masses."""
    for pattern in ('*/campaign-*/metadata.json', '*/restrained-*/metadata.json',
                    '*/*/fea-*/metadata.json', '*/bounds-*/*/metadata.json'):
        found = next(Path(queue).glob(pattern), None)
        if found:
            data = read_json(found)
            if data:
                return data
    return {}


def part_interfaces(meta, part):
    def name(r):
        return r.get('part') or r['label'].split(' <- ')[0]
    return [r for r in meta.get('interfaces', []) if r.get('kind', 'mate') == 'mate' and name(r) == part]


def distribution_runs(queue):
    """Run folders under the queue that carry per-trial distributions (campaign/restrained)."""
    found = []
    for pattern in ('*/campaign-*/run.json', '*/restrained-*/run.json'):
        found += [p.parent for p in Path(queue).glob(pattern)]
    return sorted(found)


def combined_stats(queue, warm=None):
    """Sum every distribution run's cached aggregate into one stats dict for screening.

    Reads only the run-level aggregate caches (fast). `warm(run, stage, accepted)` may be passed
    to build a missing cache on demand. Returns (stats_or_None, contributors, missing_run_names).
    Bounds runs carry no distribution and are intentionally absent."""
    total, contributors, missing = None, [], []
    for run in distribution_runs(queue):
        info = read_json(run/'run.json', {}) or {}
        stage = 'enumeration' if info.get('scenario') == 'restrained' else 'random'
        stamp = (info.get('trials', 0), info.get('counted', 0))
        stats = load_aggregate(run, stage, 'accepted', *stamp)
        if stats is None and warm is not None:
            warm(run, stage, 'accepted')
            stats = load_aggregate(run, stage, 'accepted', *stamp)
        if stats is None:
            missing.append(run.name); continue
        if not stats['count']:
            continue
        contributors.append(run.name)
        total = total or empty_aggregate()
        fold_aggregate(total, stats)
    return total, contributors, missing


def model_source(queue):
    """A path under the queue that has both model.mjb and metadata.json (for the CAD view)."""
    for pattern in ('*/campaign-*', '*/restrained-*', '*/*/fea-*', '*/bounds-*/*'):
        for p in sorted(Path(queue).glob(pattern)):
            if (p/'model.mjb').exists() and (p/'metadata.json').exists():
                return p
    return None


def instructions_compact(meta, part):
    """(fixed_support_label, [(applied_mate_label, role_note), ...]) for a tight FIX/APPLY table."""
    ifaces = part_interfaces(meta, part)
    if not ifaces:
        return None, []
    applied = [(r['label'].split(' <- ')[-1], ROLE_NOTES.get(r.get('role'), '')) for r in ifaces[1:]]
    return ifaces[0]['label'].split(' <- ')[-1], applied


def envelope_stats(queue, part, combined, interfaces):
    """A stats dict for the percentile table: dynamic counts from `combined`, but observed min/max
    overridden with the full cross-test envelope (so static bounds extremes still show)."""
    n, nbins = len(interfaces), len(edges())-1
    counts = combined['counts'] if combined is not None else np.zeros((n, 8, nbins), dtype=np.int64)
    minimum = combined['minimum'].copy() if combined is not None else np.zeros((n, 8))
    maximum = combined['maximum'].copy() if combined is not None else np.zeros((n, 8))
    by_conn = {r['connection']: r for r in part_rows(queue, part)}
    for i, ref in enumerate(interfaces):
        row = by_conn.get(ref['label'])
        if not row:
            continue
        for j, metric in enumerate(METRICS):
            lo, hi = row.get(f'{metric}_minimum'), row.get(f'{metric}_maximum')
            if lo is not None:
                minimum[i, j] = lo
            if hi is not None:
                maximum[i, j] = hi
    return dict(count=int(combined['count']) if combined is not None else 0, counts=counts,
                total=np.zeros((n, 8)), squares=np.zeros((n, 8)), minimum=minimum, maximum=maximum)


def _step_folders(queue):
    state = read_json(Path(queue)/'queue.json', {}) or {}
    return {step['label']: step['folder'] for step in state.get('steps', []) if step.get('folder')}


def _run_folder(queue, step_folder):
    runs = sorted(p for p in Path(queue).glob(f'{step_folder}/campaign-*') if p.is_dir())
    return runs[0] if runs else None


_SWEEP = re.compile(r'^(.*): sweep (\d+):')
_REASON = re.compile(r'(min|max)\s+(\S+)\s+\S+\s+at\s+(.+?)(?:;|$)')


def replayable_cases(queue, part):
    """Governing cases that map to a replayable trial: parse the phase for the sweep/trial id and
    the test label, resolve the campaign run folder, and read the connection/metric from selected_for.
    Static bounds cases carry no sweep id and are omitted."""
    folders, meta = _step_folders(queue), metadata(queue)
    labels = {r['label']: i for i, r in enumerate(meta.get('interfaces', []))}
    out = []
    for case in cases(queue, part):
        phase = _SWEEP.match(case['phase'])
        reason = _REASON.search(case['selected_for'])
        if not phase or not reason:
            continue
        label, trial = phase.group(1), int(phase.group(2))
        folder = folders.get(label)
        run = _run_folder(queue, folder) if folder else None
        side, metric, connection = reason.group(1), reason.group(2), reason.group(3).strip()
        if run is None or connection not in labels or metric not in METRICS:
            continue
        out.append(dict(label=f"{case['selected_for']} · trial {trial}", path=str(run), trial=trial,
                        interface=labels[connection], metric=metric,
                        extreme='minimum' if side == 'min' else 'maximum'))
    return out


def extreme_rows(queue, part):
    """One sortable row per connection/component signed extreme, each carrying the trial that set it
    so the table can replay it. Free-pin zeros are dropped; bounds-set extremes aren't replayable."""
    meta, folders = metadata(queue), _step_folders(queue)
    labels = {r['label']: i for i, r in enumerate(meta.get('interfaces', []))}
    # (side, metric, connection) -> the governing case that set that extreme.
    setter = {}
    for case in cases(queue, part):
        for reason in case['selected_for'].split(';'):
            m = _REASON.search(reason)
            if m:
                setter.setdefault((m.group(1), m.group(2), m.group(3).strip()), case)
    rows = []
    for r in part_rows(queue, part):
        conn, iface = r['connection'], labels.get(r['connection'])
        for metric in METRICS[:6]:
            for side, field in (('min', 'minimum'), ('max', 'maximum')):
                value = r.get(f'{metric}_{field}')
                if value is None or abs(value) < 1e-9:
                    continue
                case = setter.get((side, metric, conn))
                phase = _SWEEP.match(case['phase']) if case else None
                test = phase.group(1) if phase else (case['phase'].split(':')[0] if case else '—')
                run = _run_folder(queue, folders.get(phase.group(1))) if phase else None
                replayable = run is not None and iface is not None
                rows.append(dict(connection=conn, component=metric.replace('_', ' '), extreme=field,
                                 value=round(float(value), 3), absvalue=round(abs(float(value)), 3), test=test,
                                 play='▶ replay' if replayable else 'static',
                                 path=str(run) if replayable else '', trial=int(phase.group(2)) if replayable else -1,
                                 interface=iface if iface is not None else -1, metric=metric,
                                 case_sample=str(case['sample']) if case else ''))
    return rows


def case_row_index(queue, part):
    """{case sample: index in extreme_rows of that case's biggest-magnitude extreme} for 'go to table'."""
    rows = extreme_rows(queue, part)
    pos = {(r['connection'], r['metric'], r['extreme']): i for i, r in enumerate(rows)}
    out = {}
    for c in cases(queue, part):
        best = (-1.0, None)
        for reason in c['selected_for'].split(';'):
            m = _REASON.search(reason)
            if not m:
                continue
            key = (m.group(3).strip(), m.group(2), 'minimum' if m.group(1) == 'min' else 'maximum')
            if key in pos and rows[pos[key]]['absvalue'] > best[0]:
                best = (rows[pos[key]]['absvalue'], pos[key])
        if best[1] is not None:
            out[str(c['sample'])] = best[1]
    return out


def part_csv_text(queue, part):
    path = Path(queue)/'fea-inputs'/part/'governing-cases.csv'
    return path.read_text() if path.exists() else ''


def consolidated_csv_text(queue):
    """Every part's governing cases concatenated with a leading `part` column."""
    out, writer, header = io.StringIO(), None, None
    for part in queue_parts(queue):
        path = Path(queue)/'fea-inputs'/part/'governing-cases.csv'
        if not path.exists():
            continue
        with path.open() as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            continue
        if writer is None:
            writer = csv.writer(out); header = ['part'] + rows[0]; writer.writerow(header)
        for row in rows[1:]:
            writer.writerow([part] + row)
    return out.getvalue()
