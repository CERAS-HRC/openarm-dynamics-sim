/* Offline FEA percentile table + signed histogram. Mirrors the Load Lab dashboard's
   percentile sliders, hover preview and click-to-open histogram with no server, from the
   counts baked into window.FEA. Plain script (no ES modules / fetch) so it works by
   double-clicking the HTML; needs the global Plotly shipped alongside. */
(function () {
    const NEG = '#ffb45b', POS = '#25c9a3';
    const F = window.FEA;
    if (!F || !F.mates || !F.mates.length) return;
    const E = F.edges, NB = E.length - 1, TAIL = F.tailDefault || 0.995;
    const sum = c => c.reduce((a, b) => a + b, 0);
    const cells = [];                       // every tail control, for reset-all

    /* ---- numeric formatting matching Python's %g ---- */
    function fmtG(x, p) {
        if (x === 0) return '0';
        if (!isFinite(x)) return x > 0 ? 'inf' : '-inf';
        const neg = x < 0, a = Math.abs(x), exp = Math.floor(Math.log10(a));
        let s;
        if (exp < -4 || exp >= p) {
            let [m, e] = a.toExponential(p - 1).split('e');
            if (m.indexOf('.') >= 0) m = m.replace(/\.?0+$/, '');
            const ei = parseInt(e, 10);
            s = m + 'e' + (ei < 0 ? '-' : '+') + String(Math.abs(ei)).padStart(2, '0');
        } else {
            s = a.toFixed(Math.max(0, p - 1 - exp));
            if (s.indexOf('.') >= 0) s = s.replace(/\.?0+$/, '');
        }
        return neg ? '-' + s : s;
    }
    const sg = (x, p) => (x >= 0 ? '+' : '') + fmtG(x, p);       // signed, like '{x:+.Ng}'

    function ssLeft(a, v) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; } return lo; }
    function ssRight(a, v) { let lo = 0, hi = a.length; while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] <= v) lo = m + 1; else hi = m; } return lo; }
    const binOf = v => Math.max(0, Math.min(NB - 1, ssRight(E, v) - 1));
    const cumsum = a => { const o = []; let s = 0; for (const x of a) { s += x; o.push(s); } return o; };

    /* ---- ports of load_histograms.py ---- */
    function tailPercentile(counts, side, q, minimum, maximum) {
        const negative = side === 'minimum';
        const idx = [];
        for (let k = 0; k < NB; k++) if ((negative ? E[k + 1] <= 0 : E[k] >= 0) && counts[k] > 0) idx.push(k);
        if (negative) idx.reverse();
        const sel = idx.map(k => counts[k]), n = sel.reduce((a, b) => a + b, 0);
        if (!n) return null;
        const cum = cumsum(sel), rank = Math.min(idx.length - 1, ssLeft(cum, q * n)), index = idx[rank];
        const lo = Math.max(E[index], minimum), hi = Math.min(E[index + 1], maximum);
        const frac = Math.max(0, Math.min(1, (q * n - (rank ? cum[rank - 1] : 0)) / counts[index]));
        let value = negative ? hi - frac * (hi - lo) : lo + frac * (hi - lo);
        const exact = q === 1 || minimum === maximum, tot = sum(counts);
        if (q === 1) value = negative ? minimum : maximum;
        return { value, interval: [lo, hi], bin: index, exact, share: n / tot,
                 tail_fraction: minimum === maximum ? 0 : (1 - q) * n / tot };
    }

    function percentileText(counts) {
        const tot = sum(counts);
        if (!tot) return 'No samples in this selection.';
        const cum = cumsum(counts);
        const est = q => {
            const index = Math.min(NB - 1, ssLeft(cum, q * cum[cum.length - 1])), a = E[index], b = E[index + 1];
            if (!isFinite(a)) return '≤ ' + sg(b, 3);
            if (!isFinite(b)) return '≥ ' + sg(a, 3);
            return sg((a + b) / 2, 3);
        };
        return `Median ≈ ${est(.5)} · P5–P95 ≈ ${est(.05)} to ${est(.95)} (binned estimates)`;
    }

    function previewSvg(counts, value, tailSide) {
        const selected = binOf(value), zero = ssLeft(E, 0);
        const used = []; for (let k = 0; k < counts.length; k++) if (counts[k]) used.push(k);
        const lo = Math.min(selected, zero - 1, ...used), hi = Math.max(selected, zero, ...used);
        const width = 360, height = 155, left = 24, right = 12, top = 20, bottom = 30;
        const step = (width - left - right) / (hi - lo + 1), plotH = height - top - bottom;
        const highest = Math.max(Math.max(...counts), 1);
        const p = [`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`,
                   '<rect width="100%" height="100%" fill="#101b29"/>'];
        for (let index = lo; index <= hi; index++) {
            const bar = plotH * counts[index] / highest, color = E[index + 1] <= 0 ? NEG : POS;
            p.push(`<rect x="${(left + (index - lo) * step).toFixed(2)}" y="${(height - bottom - bar).toFixed(2)}" width="${Math.max(.4, step - .5).toFixed(2)}" height="${bar.toFixed(2)}" fill="${color}"/>`);
        }
        if (tailSide) {
            const [a, b] = tailSide === 'minimum' ? [lo, selected] : [selected, hi];
            p.push(`<rect x="${(left + (a - lo) * step).toFixed(2)}" y="${top}" width="${((b - a + 1) * step).toFixed(2)}" height="${plotH}" fill="#fff" opacity=".12"/>`);
        }
        const xzero = left + (zero - lo) * step;
        p.push(`<path d="M${xzero.toFixed(2)} ${top}V${height - bottom}" stroke="#a7b9ca" stroke-dasharray="3 3"/>`);
        const x = left + (selected - lo + .5) * step;
        p.push(`<path d="M${x.toFixed(2)} ${top}V${height - bottom}" stroke="#fff" stroke-width="2"/>`);
        p.push(`<text x="${x.toFixed(2)}" y="12" fill="#fff" text-anchor="middle" font-size="10">${sg(value, 4)}</text>`,
               `<text x="${left}" y="${height - 8}" fill="${NEG}" font-size="11">Negative</text>`,
               `<text x="${xzero.toFixed(2)}" y="${height - 8}" fill="#d9e5ef" text-anchor="middle" font-size="10">0</text>`,
               `<text x="${width - right}" y="${height - 8}" fill="${POS}" text-anchor="end" font-size="11">Positive / zero</text>`, '</svg>');
        return 'data:image/svg+xml;base64,' + btoa(p.join(''));
    }

    /* ---- hover popover (standalone port of load_preview.js) ---- */
    let active = null, popup = null;
    function hidePopover() {
        if (active) active.removeAttribute('aria-describedby');
        if (popup) popup.remove();
        popup = active = null;
    }
    function showPopover(button) {
        if (active === button || !button._preview) return;
        hidePopover();
        const d = button._preview;
        active = button;
        popup = document.createElement('div');
        popup.id = 'load-preview-popover';
        popup.className = 'load-preview-popover';
        popup.setAttribute('role', 'tooltip');
        const title = el('strong', '', d.title);
        const weight = el('div', '', d.weight + ' · logarithmic bins');
        const image = document.createElement('img');
        image.src = d.image;
        image.alt = d.kind === 'percentile' ? 'Signed distribution with percentile threshold and shaded outer tail'
                                            : 'Signed distribution with zero and the hovered extreme marked';
        const summary = el('div', 'preview-statistics', d.summary);
        const scope = el('small', '', d.scope);
        const hint = el('small', '', 'Click to open this component in the larger histogram.');
        popup.append(title, weight, image, summary, scope, hint);
        document.body.appendChild(popup);
        button.setAttribute('aria-describedby', popup.id);
        const b = button.getBoundingClientRect(), w = popup.offsetWidth, h = popup.offsetHeight;
        popup.style.left = Math.min(Math.max(8, b.left + b.width / 2 - w / 2), Math.max(8, window.innerWidth - w - 8)) + 'px';
        popup.style.top = (b.bottom + 8 + h <= window.innerHeight ? b.bottom + 8 : Math.max(8, b.top - h - 8)) + 'px';
    }
    document.addEventListener('pointerover', e => { const b = e.target.closest('.load-value'); if (b) showPopover(b); });
    document.addEventListener('pointerout', e => { if (active && active.contains(e.target) && !active.contains(e.relatedTarget)) hidePopover(); });
    document.addEventListener('focusin', e => { const b = e.target.closest('.load-value'); if (b) showPopover(b); });
    document.addEventListener('focusout', e => { if (active && active.contains(e.target)) hidePopover(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') hidePopover(); });
    window.addEventListener('scroll', hidePopover, { passive: true });
    window.addEventListener('resize', hidePopover);

    /* ---- the signed histogram (port of figures()+split_histogram for a component) ---- */
    function openHistogram(ctx, focus) {
        if (!window.Plotly) return;
        const counts = ctx.counts, tot = sum(counts);
        const used = []; for (let k = 0; k < NB; k++) if (counts[k]) used.push(k);
        const lo = used.length ? Math.max(0, used[0] - 1) : 0, hi = used.length ? Math.min(NB, used[used.length - 1] + 2) : NB;
        const ids = []; for (let k = lo; k < hi; k++) ids.push(k);
        const data = [], occ = [[], []];
        for (const col of [0, 1]) {
            const xs = [], ys = [], text = [];
            for (const k of ids) {
                const keep = col === 0 ? E[k + 1] <= 0 : E[k] >= 0;
                if (!keep) continue;
                const y = 100 * counts[k] / Math.max(1, tot);
                xs.push(k); ys.push(y); text.push(`${sg(E[k], 4)} … ${sg(E[k + 1], 4)}`);
                if (y) occ[col].push(k);
            }
            data.push({ type: 'bar', x: xs, y: ys, text, name: 'Selected run', customdata: xs,
                xaxis: col === 0 ? 'x' : 'x2', yaxis: 'y', marker: { color: col === 0 ? NEG : POS },
                hovertemplate: '%{text}<br>%{y:.3g}%<extra></extra>' });
        }
        const domains = [[0, 0.455], [0.545, 1]];
        const layout = {
            template: undefined, paper_bgcolor: '#101b29', plot_bgcolor: '#101b29',
            font: { family: 'Arial', color: '#cbd8e5' }, title: { text: `Distribution · ${ctx.label}`, font: { size: 15 } },
            height: 320, margin: { l: 65, r: 20, t: 90, b: 70 }, barmode: 'group', showlegend: false,
            yaxis: { domain: [0, 1], title: { text: '% of simulated time' }, rangemode: 'tozero', gridcolor: '#26394a', zerolinecolor: '#26394a' },
            xaxis: { domain: domains[0], anchor: 'y', gridcolor: '#26394a', title: { text: ctx.metricLabel + ' · signed bins' }, tickangle: -25 },
            xaxis2: { domain: domains[1], anchor: 'y', gridcolor: '#26394a', title: { text: ctx.metricLabel + ' · signed bins' }, tickangle: -25 },
            annotations: [
                { text: 'Negative (< 0)', xref: 'paper', x: 0.2275, yref: 'paper', y: 1, yanchor: 'bottom', showarrow: false, font: { size: 13, color: '#cbd8e5' } },
                { text: 'Positive / zero (≥ 0)', xref: 'paper', x: 0.7725, yref: 'paper', y: 1, yanchor: 'bottom', showarrow: false, font: { size: 13, color: '#cbd8e5' } },
            ], shapes: [],
        };
        for (const col of [0, 1]) {
            const axis = col === 0 ? 'xaxis' : 'xaxis2', o = occ[col];
            if (o.length) {
                const ticks = o.filter((_, n) => n % Math.max(1, Math.floor(o.length / 5)) === 0);
                layout[axis].tickmode = 'array'; layout[axis].tickvals = ticks;
                layout[axis].ticktext = ticks.map(k => `${sg(E[k], 3)} … ${sg(E[k + 1], 3)}`);
                layout[axis].range = [Math.min(...o) - 0.7, Math.max(...o) + 0.7];
            } else {
                layout.annotations.push({ text: 'No samples on this side', xref: 'paper', x: col === 0 ? 0.2275 : 0.7725,
                    yref: 'paper', y: 0.45, showarrow: false, font: { color: '#99aec2' } });
            }
        }
        if (focus) {
            const col = (focus.kind === 'percentile' && focus.side === 'minimum') || focus.value < 0 ? 0 : 1;
            const ax = col === 0 ? 'x' : 'x2', index = binOf(focus.value);
            layout.shapes.push({ type: 'line', xref: ax, x0: index, x1: index, yref: 'paper', y0: 0, y1: 1, line: { color: '#fff', dash: 'dot' } });
            const label = focus.kind === 'percentile' ? `P${fmtG(100 * focus.q, 6)} ${col === 0 ? 'negative' : 'positive / zero'} threshold`
                                                       : `Selected ${focus.side}`;
            layout.annotations.push({ text: `${label}: ${sg(focus.value, 5)}`, xref: 'paper', x: col === 0 ? 0.2275 : 0.7725,
                yref: 'paper', y: 0.98, yanchor: 'top', showarrow: false, bgcolor: '#101b29', font: { color: '#fff' } });
            if (focus.kind === 'percentile' && focus.q < 1) {
                const bounds = layout[col === 0 ? 'xaxis' : 'xaxis2'].range || [index - 0.7, index + 0.7];
                const [a, b] = col === 0 ? [bounds[0], index] : [index, bounds[1]];
                layout.shapes.push({ type: 'rect', xref: ax, x0: a, x1: b, yref: 'paper', y0: 0, y1: 1, fillcolor: '#ffffff', opacity: 0.12, line: { width: 0 } });
            }
            const dom = domains[col];
            layout.shapes.push({ type: 'rect', xref: 'paper', x0: dom[0], x1: dom[1], yref: 'paper', y0: 0, y1: 1, line: { color: '#d9e5ef', width: 1 }, fillcolor: 'rgba(0,0,0,0)' });
        }
        window.Plotly.react('histogram', data, layout, { displayModeBar: false, responsive: true });
    }

    /* ---- table rendering ---- */
    function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined) n.textContent = text; return n; }

    function observedButton(ctx, side, value) {
        const b = el('button', 'load-value tail-observed', sg(value, 5));
        b.type = 'button';
        b._preview = { title: ctx.title, image: previewSvg(ctx.counts, value), summary: percentileText(ctx.counts),
            weight: 'Simulated time · % of physics samples', scope: 'Test coverage, not real-world occurrence frequency.' };
        b.setAttribute('aria-label', `${ctx.metric} observed ${side} ${sg(value, 5)}; preview distribution or click to open histogram`);
        b._focus = { side, value };
        b._ctx = ctx;
        return b;
    }

    function renderReadout(cell, q) {
        const { ctx, side } = cell, result = tailPercentile(ctx.counts, side, q, ctx.low, ctx.high);
        cell.readout.replaceChildren();
        if (!result) { cell.readout.append(el('div', 'tail-empty', `No ${side === 'minimum' ? 'negative' : 'positive / zero'} samples`)); return; }
        const sign = side === 'minimum' ? 'negative' : 'positive / zero';
        const summary = `P${fmtG(100 * q, 6)} of ${sign} samples · bin ${sg(result.interval[0], 5)} to ${sg(result.interval[1], 5)}. `
            + `${result.exact ? 'Exact observed value.' : 'Approximate threshold interpolated within the bin.'} `
            + `${fmtG(100 * result.share, 3)}% of the distribution is on this side. `
            + `Target tail: ${fmtG(100 * (1 - q), 6)}% of this side; ≈${fmtG(100 * result.tail_fraction, 3)}% of all samples. `
            + 'Ties may change the fraction strictly beyond the threshold.';
        const b = el('button', 'load-value tail-value', `${result.exact ? '' : '≈ '}${sg(result.value, 5)} · P${fmtG(100 * q, 6)}`);
        b.type = 'button'; b.title = summary;
        b._preview = { title: ctx.title, image: previewSvg(ctx.counts, result.value, result.tail_fraction ? side : null),
            summary, weight: 'Simulated time · % of physics samples', scope: 'Test coverage, not real-world occurrence frequency.', kind: 'percentile' };
        b.setAttribute('aria-label', `${ctx.metric} ${sign} percentile ${fmtG(100 * q, 6)}: ${sg(result.value, 5)}. Open histogram`);
        b._focus = { kind: 'percentile', side, q, value: result.value };
        b._ctx = ctx;
        cell.readout.append(b);
    }

    function tailControl(ctx, side) {
        const wrap = el('td', 'tail-cell'), controls = el('div', `tail-controls tail-${side}`);
        const readout = el('div', 'tail-readout');
        const sliderWrap = el('div', 'tail-slider'); sliderWrap.setAttribute('role', 'group');
        sliderWrap.setAttribute('aria-label', `${ctx.metric} ${side} tail percentile`);
        const input = document.createElement('input');
        input.type = 'range'; input.min = '0.5'; input.max = '1'; input.step = '0.001'; input.value = String(TAIL);
        if (side === 'minimum') input.dir = 'rtl';
        if (tailPercentile(ctx.counts, side, TAIL, ctx.low, ctx.high) === null) input.disabled = true;
        const marks = el('div', 'tail-marks'); marks.append(el('span', '', '50%'), el('span', '', '100%'));
        sliderWrap.append(input, marks);
        controls.append(readout, sliderWrap);
        wrap.append(controls);
        const cell = { ctx, side, readout, input };
        input.addEventListener('input', () => renderReadout(cell, parseFloat(input.value)));
        renderReadout(cell, TAIL);
        cells.push(cell);
        return wrap;
    }

    const host = document.getElementById('fea-limits');
    if (!host) return;
    const COLW = ['9%', '12%', '33.5%', '33.5%', '12%'];
    let first = null;
    F.mates.forEach((mate, n) => {
        const toolbar = el('div', 'fea-table-toolbar');
        toolbar.append(el('p', 'fea-mate', mate.role));
        if (n === 0) { const reset = el('button', '', 'Reset all to 99.5%'); reset.type = 'button'; reset.id = 'reset-tail-percentiles'; reset.addEventListener('click', () => cells.forEach(c => { c.input.value = String(TAIL); renderReadout(c, TAIL); })); toolbar.append(reset); }
        host.append(toolbar);
        const table = el('table');
        const colgroup = el('colgroup'); COLW.forEach(w => { const col = el('col'); col.style.width = w; colgroup.append(col); }); table.append(colgroup);
        const thead = el('thead'), htr = el('tr');
        ['Component', 'Observed min', '← Negative tail', 'Positive / zero tail →', 'Observed max'].forEach(h => htr.append(el('th', '', h)));
        thead.append(htr); table.append(thead);
        const tbody = el('tbody');
        mate.rows.forEach(row => {
            const ctx = { counts: row.counts, low: row.low, high: row.high, label: mate.label,
                title: `${row.label} · ${mate.label}`, metric: row.metric, metricLabel: row.label };
            const tr = el('tr');
            tr.append(el('th', '', row.label));
            const omin = el('td', 'tail-extreme'); omin.append(observedButton(ctx, 'minimum', ctx.low)); tr.append(omin);
            tr.append(tailControl(ctx, 'minimum'));
            tr.append(tailControl(ctx, 'maximum'));
            const omax = el('td', 'tail-extreme'); omax.append(observedButton(ctx, 'maximum', ctx.high)); tr.append(omax);
            tbody.append(tr);
            if (!first) first = ctx;
        });
        table.append(tbody); host.append(table);
    });
    if (F.note) host.append(el('p', 'note', F.note));

    document.addEventListener('click', e => {
        const b = e.target.closest('.load-value');
        if (!b || !b._ctx) return;
        hidePopover();
        const focus = b._focus.kind === 'percentile'
            ? (() => { const r = tailPercentile(b._ctx.counts, b._focus.side, b._focus.q, b._ctx.low, b._ctx.high); return r ? { kind: 'percentile', side: b._focus.side, q: b._focus.q, value: r.value } : null; })()
            : b._focus;
        openHistogram(b._ctx, focus);
        const section = document.getElementById('histogram-section');
        if (section) section.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth', block: 'start' });
    });

    if (first) openHistogram(first, null);   // show a default distribution before any click
})();
