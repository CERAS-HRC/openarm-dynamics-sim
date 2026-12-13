"""Static, offline FEA report for a finished Test queue. Writes a self-contained folder: one HTML
page per structural part (CAD mesh, signed envelopes, percentile tables, balanced cases, a sortable
extremes table, and 3D trial replay with a synced force chart), the baked replay data, CSV exports,
and a launcher. It only reads what the queue already produced; it never computes loads.

Browser note: Plotly charts and the CAD mesh open by double-clicking the HTML, but the 3D replay
uses ES-module imports + fetch, which browsers block over file://. The generated `view.command`
serves the folder locally so replay works too."""
import glob
import json
import re
import shutil
from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from .analysis import edges
from .fea import METRICS
from .fea_inputs import (case_row_index, cases, combined_stats, consolidated_csv_text, envelope_stats,
                         extreme_rows, instructions_compact, metadata, model_source,
                         part_csv_text, part_rows, queue_parts)
from .fea_view import mesh_figure
from .trial_playback import model_geometry, playback, rest_payload

ASSETS = Path(__file__).with_name('assets')
TAIL = 0.995
CSS = """
body{background:#0b141f;color:#cbd8e5;font-family:Arial,Helvetica,sans-serif;margin:0;padding:24px;max-width:1150px;margin:0 auto}
a{color:#25c9a3}h1{font-size:22px}h2{font-size:17px;margin-top:30px;border-bottom:1px solid #26394a;padding-bottom:6px}
h3{font-size:14px;margin:18px 0 6px}.note{color:#9fb0c0;font-size:12px;line-height:1.5}
table{border-collapse:collapse;width:100%;font-size:12px;margin:8px 0}th,td{border:1px solid #26394a;padding:7px 9px;text-align:left}
th{background:#1c3045;color:#dde8f3;cursor:pointer}td{background:#101b29}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.fix{color:#ffcf70;font-weight:700}.apply{color:#25c9a3;font-weight:700}.static{color:#8aa0b4}
.fea-goto{display:inline-block;margin-left:8px;padding:2px 8px;border:1px solid #35516b;border-radius:5px;color:#25c9a3;text-decoration:none;font-size:11px}
tr.hit td{outline:2px solid #25c9a3}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.overview{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:16px;align-items:start}
@media(max-width:900px){.grid,.overview{grid-template-columns:1fr}}
button{background:#163d3c;color:#e7fff9;border:1px solid #25c9a3;border-radius:6px;padding:6px 12px;cursor:pointer;font-size:12px}
.pill{background:#1c3045;border:1px solid #35516b;border-radius:5px;padding:3px 7px;font-size:11px}
#trial-player{margin-top:10px;min-height:200px}.replay-trace{margin-top:10px;width:100%;min-height:210px}
.trial-replay{background:#0b141f}.replay-layout{display:grid;grid-template-columns:1.4fr 1fr;gap:12px}.replay-viewport{height:360px;background:#101b29;border:1px solid #26394a}
.replay-readout table{font-size:11px}.replay-toolbar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}.replay-clock{font-size:12px}
input[type=range]{width:100%}
/* FEA percentile table + histogram — matches the Load Lab dashboard. */
.fea-overview{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,1fr);gap:16px;align-items:start;margin:12px 0}
.fea-view{min-width:0}.fea-view h3{margin:0 0 6px;border:0}
@media(max-width:1050px){.fea-overview{grid-template-columns:minmax(0,1fr)}}
.link-summary{overflow-x:auto;margin:0}
.link-summary table{width:100%;border-collapse:collapse;font-size:12px;table-layout:fixed;margin:0}
.link-summary th,.link-summary td{padding:7px 8px;text-align:left;border:1px solid #26394a;white-space:normal;vertical-align:middle;cursor:auto}
.link-summary th{background:#1c3045;color:#dde8f3}.link-summary td{background:#101b29}.link-summary thead th{font-size:11px}
.link-summary .tail-extreme{font-variant-numeric:tabular-nums}
.fea-table-toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:14px 0 8px}
.fea-table-toolbar .fea-mate{margin:0;font-size:13px;font-weight:600}
.fea-table-toolbar #reset-tail-percentiles{margin:0;padding:5px 9px;font-size:11px;white-space:nowrap}
.load-value{display:block;width:100%;padding:2px 0;margin:0;border:0;border-radius:2px;background:transparent;color:inherit;font:inherit;text-align:right;text-decoration:underline dotted #6d8b9c;text-underline-offset:4px;cursor:pointer}
.load-value:hover,.load-value:focus-visible{background:#203e4a;color:#fff;outline:1px solid #25c9a3}
.load-preview-popover{position:fixed;z-index:10000;pointer-events:none;width:388px;max-width:calc(100vw - 16px);padding:12px;background:#101b29;color:#d9e5ef;border:1px solid #587083;border-radius:8px;box-shadow:0 8px 32px #0009;font-size:12px;line-height:1.5}
.load-preview-popover strong,.load-preview-popover small{display:block}.load-preview-popover small{color:#a4b8cc;margin-top:5px}
.load-preview-popover img{display:block;width:100%;height:155px;object-fit:contain;margin:4px 0}
.preview-statistics{font-variant-numeric:tabular-nums;color:#fff}
.tail-controls{display:flex;align-items:center;gap:10px;min-width:0}
.tail-readout{flex:0 0 100px;min-width:0}.tail-value{font-size:12px;font-weight:600;white-space:nowrap}
.tail-maximum{flex-direction:row-reverse}.tail-maximum .tail-value{text-align:left}
.tail-slider{flex:1;min-width:65px;padding:0 5px}
.tail-slider input[type=range]{width:100%;accent-color:#25c9a3;margin:4px 0 0;padding:0}
.tail-slider input[type=range]:disabled{opacity:.4}
.tail-marks{display:flex;justify-content:space-between;font-size:9px;color:#99aec2}
.tail-observed{font-size:12px;font-weight:600;white-space:nowrap}.tail-empty{color:#99aec2;font-size:11px}
.chart-controls{max-width:640px;margin:22px 0 8px}.chart-controls label{display:block;font-size:11px;letter-spacing:.08em;color:#91a8bd;margin:0 0 8px}
#histogram-section{scroll-margin-top:16px}.fea-histogram{min-height:320px;border:1px solid #26394a;border-radius:8px;overflow:hidden;margin-bottom:8px}
.part-index{list-style:none;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;max-width:720px}
.part-index li{margin:0}.part-index a{display:block;padding:16px 18px;border:1px solid #35516b;border-radius:8px;background:#101b29;text-decoration:none;font-size:15px;font-weight:600}
.part-index a:hover{border-color:#25c9a3;background:#163d3c;color:#e7fff9}
"""


def _fig(fig, div_id):
    return pio.to_html(fig, include_plotlyjs=False, full_html=False, div_id=div_id,
                       config={'displayModeBar': False, 'responsive': True})


def _signed_figs(interfaces, stats, part):
    mates = [(i, r) for i, r in enumerate(interfaces) if r.get('kind', 'mate') == 'mate'
             and (r.get('part') or r['label'].split(' <- ')[0]) == part]
    plots = []
    for offset, title in ((0, f'{part} · signed forces (N)'), (3, f'{part} · signed moments (Nm)')):
        f = go.Figure()
        labels = [f"{r['label']} · {METRICS[j].split('_')[0]}" for _, r in mates for j in range(offset, offset+3)]
        for field, name, color in (('minimum', 'Observed minimum', '#ffb45b'), ('maximum', 'Observed maximum', '#25c9a3')):
            values = [float(stats[field][i, j]) for i, _ in mates for j in range(offset, offset+3)]
            f.add_bar(y=labels, x=values, orientation='h', name=name, marker_color=color,
                      text=[f'{v:+.3g}' for v in values], textposition='auto')
        bound = max((abs(v) for t in f.data for v in t.x), default=1) or 1
        f.update_layout(title=dict(text=title, font_size=14), template='plotly_dark', paper_bgcolor='#101b29',
                        plot_bgcolor='#101b29', barmode='group', height=300, margin=dict(l=185, r=20, t=48, b=35),
                        legend=dict(orientation='h', y=1.02, yanchor='bottom', font_size=9),
                        yaxis=dict(autorange='reversed', tickfont_size=10), font=dict(color='#cbd8e5'))
        f.update_xaxes(range=[-1.15*bound, 1.15*bound], zeroline=True, zerolinewidth=2, zerolinecolor='#e5edf5')
        plots.append(f)
    return plots


def _table(headers, rows, num_cols=()):
    head = ''.join(f'<th class="{"num" if h in num_cols else ""}">{escape(str(h))}</th>' for h in headers)
    body = ''
    for row in rows:
        body += '<tr>' + ''.join(
            f'<td class="{cls} {"num" if h in num_cols else ""}">{val}</td>'
            for h, (val, cls) in zip(headers, row)) + '</tr>'
    return f'<table class="sortable"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _instructions_html(meta, part):
    fixed, applied = instructions_compact(meta, part)
    if not fixed:
        return '<p class="note">No FEA interfaces for this part.</p>'
    rows = [[(f'<span class="fix">FIX</span>', ''), (escape(fixed), ''), ('support · at the part origin; FEA solves its reaction', '')]]
    for mate, note in applied:
        rows.append([('<span class="apply">APPLY</span>', ''), (escape(mate), ''), (escape(note or "this case's force & moment at its point"), '')])
    return _table(['Do', 'Point', 'How'], rows) + ('<p class="note">Apply all rows of one case together (same instant). '
            'Loads act ON this part in its local XYZ frame. Observed min/max are the worst across every test, '
            'including the static bounds cases.</p>')


def _fea_data(part, stats, interfaces):
    """Per-part payload for fea_histograms.js: the dashboard's loaded-mate rows with the full signed
    bin counts, so the offline table reproduces its sliders, hover previews and click histogram."""
    mates = [(i, r) for i, r in enumerate(interfaces) if r.get('kind', 'mate') == 'mate'
             and (r.get('part') or r['label'].split(' <- ')[0]) == part]
    if not mates:
        return None
    support = mates[0][1]['label'].split(' <- ')[-1]
    out = []
    for i, ref in (mates[1:] or mates):
        role = ('Apply at ' + ref['label'].split(' <- ')[-1] + (f" · {ref['role']}" if 'role' in ref else '')
                if len(mates) > 1 else 'Support reaction only')
        rows = [dict(metric=metric, label=metric.replace('_', ' '),
                     low=float(stats['minimum'][i, j]), high=float(stats['maximum'][i, j]),
                     counts=[int(x) for x in stats['counts'][i, j]]) for j, metric in enumerate(METRICS[:6])]
        out.append(dict(i=i, label=ref['label'], role=role, rows=rows))
    note = (f'Assumed support: {support}. Limits at the loaded connection; each minimum/maximum is a separate case. '
            'Independent extrema are not one simultaneous load case. Values act ON this link in its local XYZ frame.')
    if len(mates) == 1:
        note = (f'Only one mounting connection: {support}. These limits are support reactions, not loads to apply to a '
                'fixed face. External/contact and body loads are available in the recorded FEA exports.')
    if any('linkage' in r for _, r in mates):
        note += (' Lever-driven joint: bearing rows are both swivel bearings combined, midway between them; apply them '
                 'together with the lever row from the SAME instant. Use fea-cases for complete simultaneous cases.')
    return dict(edges=[float(x) for x in edges()], tailDefault=TAIL, support=support, note=note, mates=out)


def _cases_html(queue, part):
    rows = extreme_rows(queue, part)
    targets = case_row_index(queue, part)
    out = []
    for c in cases(queue, part):
        sample = str(c['sample'])
        trs = []
        for r in c['rows']:
            point = ', '.join(f"{float(r[f'point_{a}_m']):.4g}" for a in 'xyz')
            force = ', '.join(f"{float(r[m]):+.4g}" for m in METRICS[:3])
            moment = ', '.join(f"{float(r[m]):+.4g}" for m in METRICS[3:6])
            kind = 'FIX' if r['role'].startswith('fixed') else 'APPLY'
            trs.append([(f'<span class="{"fix" if kind=="FIX" else "apply"}">{kind}</span>', ''), (escape(r['from']), ''),
                        (point, 'num'), (force, 'num'), (moment, 'num')])
        goto = ''
        if sample in targets:
            ri = targets[sample]
            label = escape(f"{rows[ri]['connection']} · {rows[ri]['component']} {rows[ri]['extreme']} {rows[ri]['value']:+.5g}")
            goto = f" <a class=\"fea-goto\" href=\"#fea-extremes-top\" onclick=\"gotoRow({ri},'{sample}','{label}')\">↑ show in table</a>"
        out.append(f'<details><summary>Case {escape(sample)} · {escape(c["selected_for"])}</summary>'
                   f'<p class="note">{escape(c["phase"])} · residual {c["residual_n"]:.1e} N / {c["residual_nm"]:.1e} Nm{goto}</p>'
                   + _table(['Role', 'From', 'Point (x,y,z)', 'Force', 'Moment'], trs,
                            num_cols=('Point (x,y,z)', 'Force', 'Moment')) + '</details>')
    return ''.join(out) or '<p class="note">No governing load cases for this part.</p>'


def _cases_data(queue, part):
    """{sample: {...}} for client-side 'load to apply' display when a row is clicked."""
    out = {}
    for c in cases(queue, part):
        out[str(c['sample'])] = dict(phase=c['phase'], res=f"{c['residual_n']:.1e} N / {c['residual_nm']:.1e} Nm",
            rows=[dict(role='FIX' if r['role'].startswith('fixed') else 'APPLY', frm=r['from'],
                       point=[round(float(r[f'point_{a}_m']), 5) for a in 'xyz'],
                       force=[round(float(r[m]), 4) for m in METRICS[:3]],
                       moment=[round(float(r[m]), 4) for m in METRICS[3:6]]) for r in c['rows']])
    return out


def _extremes_html(queue, part, baked):
    headers = ['Connection', 'Component', 'Min/Max', 'Value', '|Value|', 'Set by', 'Replay']
    num = {3, 4}
    head = ''.join(f'<th class="{"num" if i in num else ""}">{h}</th>' for i, h in enumerate(headers))
    trs = []
    for orig, r in sorted(enumerate(extreme_rows(queue, part)), key=lambda t: -t[1]['absvalue']):
        key = f"{part}|{r['trial']}"
        playable = r['play'] == '▶ replay' and key in baked
        action = (f'<button onclick="event.stopPropagation();playTrial(\'{baked[key]}\')">▶ replay</button>'
                  if playable else '<span class="static">static</span>')
        label = escape(f"{r['connection']} · {r['component']} {r['extreme']} {r['value']:+.5g}")
        cells = [escape(r['connection']), escape(r['component']), escape(r['extreme']),
                 f"{r['value']:+.5g}", f"{r['absvalue']:.5g}", escape(r['test']), action]
        tds = ''.join(f'<td class="{"num" if i in num else ""}">{c}</td>' for i, c in enumerate(cells))
        trs.append(f"<tr id=\"xr-{orig}\" style=\"cursor:pointer\" onclick=\"showCase('{escape(str(r['case_sample']))}','{label}')\">{tds}</tr>")
    return f'<table class="sortable"><thead><tr>{head}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


def _three_global(src):
    """Turn the ES-module three.module.js into a classic script exposing window.THREE, so the offline
    report can load it with a plain <script> tag (ES-module import is blocked over file://)."""
    m = re.search(r'export\{([^}]*)\}', src)
    if not m:
        raise ValueError('Unexpected three.module.js: no export statement to rewrite.')
    pairs = []
    for entry in m.group(1).split(','):
        local, _, exported = entry.strip().partition(' as ')
        pairs.append(f'{(exported or local).strip()}:{local.strip()}')
    return src[:m.start()] + ';window.THREE={' + ','.join(pairs) + '};' + src[m.end():]


def _orbit_global(src):
    """OrbitControls.js, rewritten to read window.THREE and attach itself there instead of import/export."""
    m = re.search(r"import\s*\{([^}]*)\}\s*from\s*['\"]\./three\.module\.js['\"];", src)
    if not m:
        raise ValueError('Unexpected OrbitControls.js: no three import to rewrite.')
    names = ','.join(n.strip() for n in m.group(1).split(',') if n.strip())
    src = src[:m.start()] + f'const {{{names}}} = window.THREE;' + src[m.end():]
    return src.replace('export { OrbitControls };', 'window.THREE.OrbitControls = OrbitControls;')


def _bake_replays(queue, part, out_dir):
    """One payload per distinct trial that set any replayable extreme for this part; highlight = its
    biggest-magnitude extreme. Baked as a JS file (window.ARM_REPLAY) so a click loads it with an injected
    <script>, not fetch. Returns {f'{part}|{trial}': filename}."""
    rows = [r for r in extreme_rows(queue, part) if r['play'] == '▶ replay']
    best = {}
    for r in rows:
        key = r['trial']
        if key not in best or r['absvalue'] > best[key]['absvalue']:
            best[key] = r
    baked = {}
    for trial, r in best.items():
        try:
            payload = playback(r['path'], trial, part, r['interface'], r['metric'], r['extreme'])
        except (ValueError, OSError):
            continue
        payload['path'] = 'model'  # use the single preloaded geometry
        name = f'{part}-{trial}.js'
        (out_dir/'data'/'replay'/name).write_text('window.ARM_REPLAY=' + json.dumps(payload) + ';')
        baked[f'{part}|{trial}'] = f'data/replay/{name}'
    return baked


def _page(part, body):
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(part)} · FEA inputs</title>
<style>{CSS}</style><script src="assets/plotly.min.js"></script>
<script src="assets/vendor/three.global.js"></script><script src="assets/vendor/OrbitControls.global.js"></script></head><body>
<p><a href="index.html">← all parts</a></p>{body}
<script src="assets/00_preview_utils.js"></script><script src="assets/trial_playback.js"></script>
<script src="assets/fea_histograms.js"></script>
<script src="data/model.js"></script>
<script>
if(window.ARM_MODEL){{window.armTrialReplay.preload('model',window.ARM_MODEL);
  if(window.REST)window.armTrialReplay.load(window.REST,'trial-player');}}
function playTrial(f){{var s=document.createElement('script');s.src=f;
  s.onload=function(){{window.armTrialReplay.load(window.ARM_REPLAY,'trial-player');s.remove();}};
  s.onerror=function(){{document.getElementById('trial-player').textContent='Replay data could not be loaded ('+f+').';}};
  document.body.appendChild(s);}}
function showCase(sample,label){{var c=(window.CASES||{{}})[sample],el=document.getElementById('extreme-case');
  if(!c){{el.textContent='No balanced case for this extreme.';return;}}
  var s=function(a){{return a.map(function(x){{return (x>=0?'+':'')+x;}}).join(', ');}};
  var h='<h4>Load to apply · '+label+'</h4><p class="note">From '+c.phase+'. Apply ALL rows together (one instant); balances to '+c.res+'.</p>'
    +'<table><thead><tr><th>Role</th><th>From</th><th>Point (x,y,z)</th><th>Force</th><th>Moment</th></tr></thead><tbody>';
  c.rows.forEach(function(r){{h+='<tr><td class="'+(r.role=='FIX'?'fix':'apply')+'">'+r.role+'</td><td>'+r.frm
    +'</td><td class="num">'+r.point.join(', ')+'</td><td class="num">'+s(r.force)+'</td><td class="num">'+s(r.moment)+'</td></tr>';}});
  el.innerHTML=h+'</tbody></table>';}}
function gotoRow(i,sample,label){{showCase(sample,label);var r=document.getElementById('xr-'+i);
  if(r){{document.querySelectorAll('tr.hit').forEach(x=>x.classList.remove('hit'));r.classList.add('hit');r.scrollIntoView({{block:'center'}});}}}}
document.querySelectorAll('table.sortable th').forEach((th,ci)=>th.onclick=()=>{{
  const tb=th.closest('table').querySelector('tbody'),rows=[...tb.rows];
  const num=th.classList.contains('num'),dir=th._d=-(th._d||-1);
  rows.sort((a,b)=>{{const x=a.cells[ci].innerText,y=b.cells[ci].innerText;
    return (num?(parseFloat(x)||0)-(parseFloat(y)||0):x.localeCompare(y))*dir;}});
  rows.forEach(r=>tb.appendChild(r));}});
</script></body></html>"""


def generate(queue, out):
    queue, out = Path(queue), Path(out)
    (out/'data'/'replay').mkdir(parents=True, exist_ok=True)
    (out/'assets'/'vendor').mkdir(parents=True, exist_ok=True)
    (out/'csv').mkdir(exist_ok=True)
    meta = metadata(queue)
    interfaces = meta.get('interfaces', [])
    model = model_source(queue)
    if model is None:
        raise ValueError('No model.mjb in the queue; cannot build the report.')
    # Assets: one plotly.js + the shared player + classic (global) 3D libraries so replay runs from file://.
    shutil.copy(glob.glob(str(Path(pio.__file__).parents[1]/'package_data/plotly*.min.js'))[0], out/'assets'/'plotly.min.js')
    for name in ('00_preview_utils.js', 'trial_playback.js', 'fea_histograms.js'):
        shutil.copy(ASSETS/name, out/'assets'/name)
    (out/'assets'/'vendor'/'three.global.js').write_text(_three_global((ASSETS/'vendor'/'three.module.js').read_text()))
    (out/'assets'/'vendor'/'OrbitControls.global.js').write_text(_orbit_global((ASSETS/'vendor'/'OrbitControls.js').read_text()))
    shutil.copy(ASSETS/'vendor'/'THREE-LICENSE.txt', out/'assets'/'vendor'/'THREE-LICENSE.txt')
    # Geometry as a global-assigning script (window.ARM_MODEL): a <script> tag loads it without fetch.
    (out/'data'/'model.js').write_text('window.ARM_MODEL=' + json.dumps(model_geometry(str(Path(model)/'model.mjb'), 0)) + ';')
    # Combined dynamic distribution (warm per-run caches via the dashboard's aggregator).
    from . import dashboard
    combined, _, _ = combined_stats(queue, warm=lambda run, stage, acc: dashboard.aggregate(str(run), stage, acc))
    (out/'csv'/'all-parts-fea-cases.csv').write_text(consolidated_csv_text(queue))

    parts = queue_parts(queue)
    for part in parts:
        stats = envelope_stats(queue, part, combined, interfaces)
        cad = _fig(mesh_figure(meta, None, part, Path(model)), f'cad-{part}')
        sf, sm = (_fig(f, f'{n}-{part}') for n, f in zip(('sf', 'sm'), _signed_figs(interfaces, stats, part)))
        baked = _bake_replays(queue, part, out)
        rest = rest_payload(str(model), part)
        rest['path'] = 'model'
        (out/'csv'/f'{part}-fea-cases.csv').write_text(part_csv_text(queue, part))
        fea = _fea_data(part, stats, interfaces)
        body = f"""<h1>{escape(part)} · FEA inputs</h1>
<p class="note">Every test in this queue combined. Loads in {escape(part)}'s local XYZ frame. Read-only snapshot.</p>
<h2>How to apply in FEA</h2>{_instructions_html(meta, part)}
<h2>Percentiles & observed extremes</h2>
<div class="fea-overview"><div class="link-summary" id="fea-limits"></div>
<div class="fea-view"><h3>CAD · loading points & axes</h3>{cad}</div></div>
<p class="note">Slide outward to include more loads: left for negative, right for positive. Hover any value for its tail
statistics and a mini distribution; click it to open the full histogram below. Percentiles are binned estimates;
observed min/max are exact and include the static bounds cases. Test coverage is not an operating duty cycle.</p>
<h2>Signed component envelopes</h2>
<p class="note">Left of zero is negative; right is positive, in this link's local XYZ frame. Independent extrema are not
one simultaneous FEA case.</p>
<div class="grid">{sf}{sm}</div>
<div class="chart-controls" id="histogram-section"><label>HISTOGRAM · LOAD COMPONENT</label>
<p class="note">Hover a value above for a mini distribution; click it to open that component here, split into negative and
positive/zero panels with the selected percentile or extreme marked. Percentages use the full distribution; bins are logarithmic.</p></div>
<div id="histogram" class="fea-histogram"></div>
<h2 id="fea-extremes-top">Extremes & replay</h2>
<p class="note">Sorted by magnitude. Click a header to re-sort. Click a <b>row</b> to see the exact balanced load
to apply for that extreme; click ▶ replay to watch the trial that set it (jumps to the peak frame, with a synced
force chart). Static bounds extremes have no trajectory.</p>
{_extremes_html(queue, part, baked)}
<div id="extreme-case" class="note">Click a row above to see the exact balanced load to apply.</div>
<script>window.CASES={json.dumps(_cases_data(queue, part))};window.REST={json.dumps(rest)};window.FEA={json.dumps(fea)};</script>
<div id="trial-player"></div>
<h2>All balanced load cases to solve</h2>
<p class="note">Apply every row of one case together (same instant); each balances to ≈0. Use “↑ show in table”
to jump to a case’s governing extreme. Downloads:
<a href="csv/{escape(part)}-fea-cases.csv">this part</a> · <a href="csv/all-parts-fea-cases.csv">all parts</a>.</p>
{_cases_html(queue, part)}"""
        (out/f'{part}.html').write_text(_page(part, body))

    links = ''.join(f'<li><a href="{escape(p)}.html">{escape(p)}</a></li>' for p in parts)
    (out/'index.html').write_text(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FEA inputs · {escape(queue.name)}</title>
<style>{CSS}</style></head><body><h1>FEA inputs</h1>
<p class="note">Static report for <span class="pill">{escape(queue.name)}</span>. Works fully offline — no install, no
server, Mac or Windows. Just open this page in a browser and click a part. Each page has the worst loads, percentile
sliders and histograms, the CAD with load points and axes, the balanced load cases, and interactive 3D trial replay.</p>
<h2>Open a part</h2>
<ul class="part-index">{links}</ul></body></html>""")

    (out/'README.txt').write_text(
        'FEA inputs — offline report.\n\n'
        'HOW TO OPEN: double-click index.html (or any <part>.html). It opens in your web browser.\n'
        'Everything works with no install and no server — tables, percentile sliders, histograms, CAD and the\n'
        '3D trial replay — on both macOS and Windows. If the browser does not open automatically, right-click\n'
        'index.html and choose "Open With" > your browser.\n')
    return out
