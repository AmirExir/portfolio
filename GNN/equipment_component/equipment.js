'use strict';
const sheet = document.getElementById('sheet');
const drawing = document.getElementById('drawing');
const scroll = document.getElementById('scroll');
const pages = document.getElementById('pages');
const pageSize = 75;
const origin = document.referrer ? new URL(document.referrer).origin : location.origin;
let lastFrame, ids, headers, decimals, data, order, selected, lastDefault;
let page = 0, sortColumn = -1, ascending = true, lastHeight = -1;
let singleTimer, plotLibrary, lastFigure, lastPick, currentHover;
let preferredLeaders = [];
let viewRange, viewRevision;
let renderQueue = Promise.resolve();

function send(type, fields) {
  window.parent.postMessage({isStreamlitMessage:true, type:'streamlit:' + type, ...fields}, origin);
}
function setHeight(n) {
  if (lastHeight !== n) { lastHeight = n; send('setFrameHeight', {height:n}); }
}
function choose(id, action) {
  if (typeof id !== 'string') return;
  send('setComponentValue', {dataType:'json', value:{action, equipment:id, event:crypto.randomUUID()}});
}
function selectRow(row) {
  if (selected !== row.dataset.id) {
    sheet.querySelector('tr[aria-selected="true"]')?.setAttribute('aria-selected', 'false');
    selected = row.dataset.id;
  }
  row.setAttribute('aria-selected', 'true');
}
function single(id) {
  clearTimeout(singleTimer);
  singleTimer = setTimeout(() => choose(id, 'select'), 420);
}
function properties(id) {
  clearTimeout(singleTimer);
  choose(id, 'properties');
}
function sortRows() {
  if (sortColumn < 0) return;
  order.sort((a,b) => {
    const x = data[a][sortColumn], y = data[b][sortColumn];
    if (x == null || y == null) return (x == null) - (y == null) || a-b;
    const diff = typeof x === 'number' && typeof y === 'number' ? x-y :
      String(x).localeCompare(String(y), undefined, {numeric:true});
    return (ascending ? diff : -diff) || a-b;
  });
}
function buildRows() {
  const head = document.createElement('tr');
  headers.forEach((label, i) => {
    const th = document.createElement('th');
    const button = document.createElement('button');
    button.textContent = label + (i === sortColumn ? (ascending ? ' ▴' : ' ▾') : '');
    button.title = 'Sort by ' + label;
    th.setAttribute('aria-sort', i !== sortColumn ? 'none' : ascending ? 'ascending' : 'descending');
    button.onclick = () => {
      ascending = i === sortColumn ? !ascending : true; sortColumn = i; page = 0;
      sortRows(); buildRows();
    };
    th.append(button); head.append(th);
  });
  sheet.querySelector('thead').replaceChildren(head);
  const rows = document.createDocumentFragment();
  const first = page*pageSize, last = Math.min(order.length, first+pageSize);
  for (const index of order.slice(first, last)) {
    const tr = document.createElement('tr');
    tr.dataset.id = ids[index]; tr.tabIndex = 0; tr.setAttribute('aria-selected', String(selected === ids[index]));
    data[index].forEach((v,col) => {
      const td = document.createElement('td');
      td.textContent = v == null ? '—' : (typeof v === 'number' && decimals[col] != null ? v.toFixed(decimals[col]) : String(v));
      if (typeof v === 'number') td.className = 'numeric';
      tr.append(td);
    });
    rows.append(tr);
  }
  sheet.querySelector('tbody').replaceChildren(rows);
  pages.hidden = order.length <= pageSize;
  document.getElementById('prev').disabled = !page;
  document.getElementById('next').disabled = last === order.length;
  document.getElementById('range').textContent = (first+1)+'–'+last+' / '+order.length;
}
scroll.addEventListener('click', ev => {
  const row = ev.target.closest('tr[data-id]');
  if (row) {selectRow(row);single(row.dataset.id);}
});
scroll.addEventListener('dblclick', ev => {
  const row = ev.target.closest('tr[data-id]');
  if (row) {ev.preventDefault();selectRow(row);properties(row.dataset.id);}
});
scroll.addEventListener('keydown', ev => {
  const row = ev.target.closest('tr[data-id]');
  if (!row) return;
  if (ev.key === 'Enter') {ev.preventDefault();selectRow(row);properties(row.dataset.id);}
  if (ev.key === 'ArrowDown') {ev.preventDefault();row.nextElementSibling?.focus();}
  if (ev.key === 'ArrowUp') {ev.preventDefault();row.previousElementSibling?.focus();}
  if (ev.key === ' ') {ev.preventDefault();selectRow(row);choose(row.dataset.id,'select');}
});
for (const [id, step] of [['prev',-1],['next',1]]) {
  document.getElementById(id).onclick = () => {page += step; scroll.scrollTop = 0; buildRows();};
}
function renderSheet(args) {
  if (lastFrame !== args.frame || lastDefault !== args.selected) {
    const frame = JSON.parse(args.frame);
    const reset = !headers || args.headers.join('\0') !== headers.join('\0');
    if (reset) {sortColumn = -1; ascending = true;}
    lastFrame = args.frame; ids = args.ids; headers = args.headers; decimals = args.decimals;
    if (!ids.includes(selected) || lastDefault !== args.selected) selected = args.selected;
    lastDefault = args.selected; data = frame.data; order = data.map((_,i) => i); sortRows();
    page = Math.max(0,Math.min(page,Math.ceil(order.length/pageSize)-1));
    buildRows();
  }
  scroll.style.height = Math.max(48,args.height-(pages.hidden ? 2 : 32))+'px'; setHeight(args.height);
}
function loadPlotly(library) {
  if (!plotLibrary) plotLibrary = new Promise((resolve,reject) => {
    const script = document.createElement('script');
    script.src = new URL('../'+encodeURIComponent(library)+'/plotly.min.js', location.href).href;
    script.onload = resolve;
    script.onerror = () => {
      plotLibrary = null;
      script.remove();
      reject(Error('Could not load the installed Plotly renderer.'));
    };
    document.head.append(script);
  });
  return plotLibrary;
}

// Keep bus text next to its bar. Meters can move farther because they have leaders.
function placeLabel(x, y, width, height, preferred, bounds, occupied) {
  const halfW = width / 2 + 4, halfH = height / 2 + 4;
  const bus = preferred == null;
  const dy = bus ? halfH + 10 : Math.sign(preferred) * Math.max(Math.abs(preferred), halfH + 12);
  let best;
  function consider(dx, dy, penalty) {
    const cx = Math.max(bounds.left + halfW, Math.min(bounds.right - halfW, x + dx));
    const box = {left:cx-halfW, right:cx+halfW, top:y+dy-halfH, bottom:y+dy+halfH};
    let cost = Math.abs(cx-x) + penalty;
    cost += 4 * width * (Math.max(0, bounds.top-box.top) + Math.max(0, box.bottom-bounds.bottom));
    for (const other of occupied) {
      const overlap = Math.min(box.right,other.right) - Math.max(box.left,other.left);
      if (overlap > 0) cost += overlap * Math.max(0, Math.min(box.bottom,other.bottom) - Math.max(box.top,other.top));
    }
    if (!best || cost < best.cost) best = {cost, box, ax:Math.round(cx-x), ay:Math.round(dy)};
  }
  consider(0, dy, 0);
  if (!best.cost) return best;
  if (bus) {
    consider(0, -dy, 12);
    for (const sign of [-1, 1]) {
      consider(sign * (halfW + 12), 0, 0);
      for (const dx of [halfW/2, halfW]) {
        consider(sign * dx, dy, 8);
        consider(sign * dx, -dy, 12);
      }
    }
  } else {
    for (const gap of [0, 25, 55, 90, 135, 185, 240, 310]) {
      for (const dx of [0, -halfW, halfW, -2*halfW, 2*halfW]) {
        const offset = dy + Math.sign(dy) * gap;
        consider(dx, offset, gap);
        consider(dx, -offset, gap + 40);
      }
    }
  }
  return best;
}
function fitLabels() {
  if (!viewRange) return;
  const bounds = drawing.querySelector('.nsewdrag')?.getBoundingClientRect();
  if (!bounds?.width) return;
  // Measure the existing SVG. Moving text alone leaves all Plotly picking coordinates intact.
  const buses = drawing.querySelectorAll('.scatterlayer .trace:has(.point) .textpoint');
  for (const bus of buses) bus.style.translate = 'none';
  const boxes = Array.from(buses, bus=>bus.getBoundingClientRect());
  const occupied = Array.from(drawing.querySelectorAll('.scatterlayer .js-line'),
    el=>el.getBoundingClientRect()).filter(box=>box.width < 48 && box.height < 48);
  boxes.forEach((rect,i) => {
    const x = rect.left + rect.width/2, y = rect.top - 2;
    if (!rect.width || x < bounds.left || x > bounds.right || y < bounds.top || y > bounds.bottom) return;
    const next = placeLabel(x, y, rect.width, rect.height, null, bounds, occupied);
    occupied.push(next.box);
    buses[i].style.translate = next.ax+'px '+(next.ay-rect.height/2-2)+'px';
  });
  const updates = {};
  for (const group of drawing.querySelectorAll('.annotation[data-index]')) {
    const i = Number(group.dataset.index), label = drawing.layout.annotations[i];
    const rect = group.querySelector('.bg')?.getBoundingClientRect();
    if (!rect?.width || !label || !preferredLeaders[i]) continue;
    // Plotly centers the annotation at the anchor plus its current pixel offset.
    const x = rect.left + rect.width/2 - label.ax, y = rect.top + rect.height/2 - label.ay;
    const next = placeLabel(x, y, rect.width, rect.height, preferredLeaders[i], bounds, occupied);
    occupied.push(next.box);
    for (const key of ['ax','ay']) {
      if (Math.abs(next[key]-label[key]) > 1) updates['annotations['+i+'].'+key] = next[key];
    }
  }
  if (Object.keys(updates).length) return Plotly.relayout(drawing,updates);
}
function wireDrawing() {
  drawing.on('plotly_relayout', changes => {
    const keys = Object.keys(changes);
    if (viewRange && !changes.autosize && keys.some(key=>/^[xy]axis\.range/.test(key))) {
      viewRange = axisRanges(drawing.layout);
    }
    if (keys.some(key=>!key.startsWith('annotations'))) fitLabels();
  });
  drawing.on('plotly_hover', ev => {currentHover = ev.points?.find(p=>typeof p.customdata === 'string')?.customdata;});
  drawing.on('plotly_unhover', () => {currentHover = null;});
  drawing.on('plotly_click', ev => {
    const id = ev.points?.find(p=>typeof p.customdata === 'string')?.customdata;
    if (!id) return;
    const now = performance.now();
    if (lastPick?.id === id && now-lastPick.time < 420) {
      lastPick = null; properties(id); return;
    }
    lastPick = {id,time:now,x:ev.event?.clientX,y:ev.event?.clientY};
    single(id);
  });
  // Some Plotly traces consume the second point click while processing a native double-click.
  drawing.addEventListener('dblclick', ev => {
    if (!lastPick || performance.now()-lastPick.time > 650) return;
    if (Math.hypot(ev.clientX-lastPick.x,ev.clientY-lastPick.y) > 8) return;
    if (currentHover && currentHover !== lastPick.id) return;
    const id = lastPick.id; lastPick = null; properties(id);
  }, true);
  new ResizeObserver(() => {
    if (!drawing.offsetWidth) return;
    // A fixed aspect ratio expands one axis to fit. Reusing that expanded range on the
    // next resize would shrink the network each time a narrow pane becomes wide again.
    if (viewRange) Plotly.relayout(drawing, {autosize:true, 'xaxis.range':[...viewRange.x], 'yaxis.range':[...viewRange.y]});
    else Plotly.Plots.resize(drawing);
  }).observe(document.body);
}
function axisRanges(layout) {
  return {x:[...layout.xaxis.range], y:[...layout.yaxis.range]};
}
async function renderDrawing(args) {
  await loadPlotly(args.library);
  if (lastFigure === args.figure) return;
  const first = !lastFigure, figure = JSON.parse(args.figure);
  const schematic = Boolean(figure.layout.meta?.schematic);
  const revision = schematic ? figure.layout.xaxis.uirevision : null;
  if (revision !== viewRevision) {
    viewRange = schematic ? axisRanges(figure.layout) : null;
    viewRevision = revision;
  }
  drawing.classList.toggle('schematic',schematic);
  const meters = schematic ? figure.layout.annotations || [] : [];
  preferredLeaders = meters.map(a=>a.ay);
  // Reserve more vertical space for a dense local view, especially with both terminals on.
  let height = args.height;
  if (meters.length) {
    const rows = meters.reduce((total, a)=>total + a.text.split('<br>').length, 0);
    height = Math.max(height, Math.min(850, 340 + meters.length * 10 + rows * 7));
    figure.layout.height = height;
  }
  drawing.style.height = height+'px'; setHeight(height);
  await Plotly.react(drawing,figure.data,figure.layout,{responsive:!schematic,scrollZoom:true,displaylogo:false,doubleClick:false});
  if (first) wireDrawing();
  await fitLabels();
  lastFigure = args.figure;
  document.getElementById('error').textContent = '';
}
window.addEventListener('message', event => {
  if (event.source !== parent || event.origin !== origin || event.data?.type !== 'streamlit:render') return;
  const {args,theme} = event.data;
  if (theme) {
    const root = document.documentElement.style;
    root.setProperty('--paper',theme.backgroundColor); root.setProperty('--ink',theme.textColor);
    root.setProperty('--soft',theme.secondaryBackgroundColor);
    const dark = theme.base === 'dark' || /^#(?:0|1|2)/i.test(theme.backgroundColor);
    root.setProperty('--active',dark ? '#214e4a' : '#e1f1ef');
    root.setProperty('--rule',dark ? '#425056' : '#d5dce0');
  }
  sheet.hidden = args.mode !== 'sheet'; drawing.hidden = args.mode !== 'drawing';
  if (!sheet.hidden) renderSheet(args);
  else renderQueue = renderQueue.then(() => renderDrawing(args)).catch(e=>{
    document.getElementById('error').textContent = 'Drawing unavailable. '+e.message;setHeight(56);
  });
});
send('componentReady', {apiVersion:1});
