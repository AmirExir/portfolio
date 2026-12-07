'use strict';

const select = document.querySelector('#study');
const panel = document.querySelector('#study-panel');
const formatNumber = new Intl.NumberFormat('en-US');
const formatRate = (value) => (value == null ? '—' : (value * 100).toFixed(1) + '%');
const sources = 'https://github.com/AmirExir/portfolio/blob/main/';
const studies = new Map();

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function makeTable(headers, values, caption) {
  const table = element('table');
  table.setAttribute('aria-label', caption);
  const header = table.createTHead().insertRow();
  for (const label of headers) {
    const cell = element('th', label);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = table.createTBody();
  for (const row of values) {
    const tr = body.insertRow();
    for (const value of row) tr.insertCell().textContent = value;
  }
  return table;
}

function studyLink(study) {
  const link = element('a', 'Study method and reproduction instructions ↗');
  if (/^GNN\/[A-Z_0-9]+\.md$/.test(study.guide)) link.href = sources + study.guide;
  const line = element('p', null, 'source-line');
  line.append(link);
  return line;
}

function showStudy(study) {
  const header = element('div', null, 'study-header');
  const title = element('div');
  title.append(element('h3', study.case), element('p', study.solver));
  header.append(title, element('p', study.scope));
  panel.replaceChildren(header);
  if (study.rows.length) {
    const tableBox = element('div', null, 'table-scroll evidence-table');
    const headers = ['Method', 'Target', 'Detected / actual', 'False alerts', 'Misses', 'Precision', 'Recall', 'Violation F1', 'Accuracy'];
    const showLoadingError = study.id === 'tx_residual';
    if (showLoadingError) headers.push('Loading MAE (pp)');
    const values = study.rows.map((row) => [
      row.method,
      row.target,
      formatNumber.format(row.tp) + ' / ' + formatNumber.format(row.actual),
      formatNumber.format(row.fp),
      formatNumber.format(row.fn),
      formatRate(row.precision),
      formatRate(row.recall),
      2 * row.tp + row.fp + row.fn > 0
        ? ((2 * row.tp) / (2 * row.tp + row.fp + row.fn)).toFixed(3)
        : '—',
      formatRate(row.observations > 0 ? (row.tp + row.tn) / row.observations : null),
      ...(showLoadingError ? [Number.isFinite(row.mae) ? row.mae.toFixed(3) : '—'] : []),
    ]);
    tableBox.append(makeTable(headers, values, study.title));
    panel.append(tableBox);
    const c = study.coverage;
    let count =
      'Held out: ' +
      formatNumber.format(c.test_cases) +
      (study.id === 'annual_feeder' ? ' hours.' : ' cases.');
    if (c.attempted != null)
      count +=
        ' AC references accepted: ' +
        formatNumber.format(c.accepted) +
        ' of ' +
        formatNumber.format(c.attempted) +
        ' attempted.';
    panel.append(element('p', count, 'note'));
  } else {
    const m = study.measurements;
    const list = element('div', null, 'dynamic-metrics');
    for (const [label, value] of [
      ['Monitored 230 kV buses', m.monitored_buses],
      ['Slowest post-fault return to 0.90 pu', m.slowest_recovery_s.toFixed(3) + ' s'],
      [
        'Weakest intact mode',
        m.minimum_damping_percent.toFixed(2) + '% at ' + m.mode_frequency_hz.toFixed(3) + ' Hz',
      ],
    ]) {
      const item = element('div');
      item.append(element('strong', value), element('span', label));
      list.append(item);
    }
    panel.append(list);
  }
  panel.append(element('p', study.criteria, 'note'), studyLink(study));
}

function showMonthly(study) {
  const months = [...new Set(study.monthly.map((row) => row.month))].sort();
  const labels = months.map((month) =>
    new Date(month + '-01T12:00:00Z').toLocaleString('en-US', { month: 'short', timeZone: 'UTC' }),
  );
  const series = ['Voltage', 'Thermal'].map((target) =>
    months.map((month) => study.monthly.find((row) => row.month === month && row.target === target)),
  );
  document.querySelector('#monthly-table').append(
    makeTable(
      ['Month (UTC)', 'Hours', 'Voltage recall', 'Thermal recall'],
      months.map((month, i) => [
        month,
        series[0][i].hours,
        formatRate(series[0][i].recall),
        formatRate(series[1][i].recall),
      ]),
      '2019 monthly recall and accepted hours',
    ),
  );
  const chart = document.querySelector('#monthly-chart');
  const surface = element('canvas');
  surface.setAttribute('aria-hidden', 'true');
  chart.append(surface);
  const ctx = surface.getContext('2d');
  if (!ctx) return;
  function draw() {
    const w = chart.clientWidth,
      h = chart.clientHeight;
    if (!w || !h) return;
    const dpi = Math.min(window.devicePixelRatio || 1, 3);
    surface.width = Math.round(w * dpi);
    surface.height = Math.round(h * dpi);
    ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
    const left = 42,
      right = w - 12,
      top = 11,
      bottom = h - 23;
    const rates = series
      .flat()
      .map((row) => row.recall)
      .filter(Number.isFinite);
    if (!rates.length) return;
    const floor = Math.min(0.9, Math.floor(Math.min(...rates) * 20) / 20);
    const x = (i) => left + (i * (right - left)) / (months.length - 1);
    const y = (v) => bottom - ((v - floor) * (bottom - top)) / (1 - floor);
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillStyle = '#d9e8dd';
    ctx.textAlign = 'right';
    for (const rate of [floor, (floor + 1) / 2, 1]) {
      ctx.fillText(Math.round(rate * 100) + '%', left - 7, y(rate) + 4);
      ctx.strokeStyle = '#4a6b5f';
      ctx.beginPath();
      ctx.moveTo(left, y(rate));
      ctx.lineTo(right, y(rate));
      ctx.stroke();
    }
    ctx.textAlign = 'center';
    labels.forEach((label, i) => {
      if (i % (w < 420 ? 3 : 2) === 0 || i === labels.length - 1) ctx.fillText(label, x(i), h - 4);
    });
    series.forEach((rows, index) => {
      ctx.strokeStyle = ctx.fillStyle = index ? '#efc784' : '#a5e2ac';
      ctx.lineWidth = 2;
      ctx.setLineDash(index ? [5, 3] : []);
      ctx.beginPath();
      let segment = false;
      rows.forEach((row, i) => {
        if (row.recall == null) {
          segment = false;
          return;
        }
        if (segment) ctx.lineTo(x(i), y(row.recall));
        else ctx.moveTo(x(i), y(row.recall));
        segment = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
      rows.forEach((r, i) => {
        if (r.recall == null) return;
        ctx.beginPath();
        ctx.arc(x(i), y(r.recall), 2.5, 0, Math.PI * 2);
        ctx.fill();
      });
    });
  }
  draw();
  if ('ResizeObserver' in window) new ResizeObserver(draw).observe(chart);
  else window.addEventListener('resize', draw);
}

async function loadResults() {
  try {
    const response = await fetch('assets/data/gnn-study.json');
    if (!response.ok) throw new Error('Snapshot unavailable.');
    const snapshot = await response.json();
    if (snapshot.schema_version !== 1) throw new Error('Unsupported snapshot.');
    for (const study of snapshot.studies) studies.set(study.id, study);
    const initial =
      studies.get(new URLSearchParams(location.search).get('study')) || studies.get('tx_thermal');
    select.replaceChildren(...[...studies.values()].map((study) => new Option(study.title, study.id)));
    select.value = initial.id;
    select.disabled = false;
    select.addEventListener('change', () => {
      const url = new URL(location.href);
      url.searchParams.set('study', select.value);
      history.replaceState(null, '', url);
      showStudy(studies.get(select.value));
    });
    showStudy(initial);
    showMonthly(studies.get('annual_feeder'));
  } catch {
    panel.replaceChildren(
      element(
        'p',
        'The benchmark snapshot could not be displayed. Open the JSON below to inspect the counts or use the test guide.',
        'note',
      ),
    );
  }
}
loadResults();
