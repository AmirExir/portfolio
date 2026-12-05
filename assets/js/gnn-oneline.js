// Portfolio view of one AC-verified synthetic operating point.
(() => {
  'use strict';
  const canvas = document.querySelector('#one-line');
  const selector = document.querySelector('#network-bus');
  const reading = document.querySelector('#bus-reading');
  const circuits = document.querySelector('#network-circuits');
  const workspaceLink = document.querySelector('#open-network-study');
  if (!canvas || !selector || !reading || !circuits) return;

  function show(caseData) {
    const { buses, branches } = caseData;
    const opened = branches.find((b) => b.row === caseData.opened_row && !b.in_service);
    if (!opened) throw new Error('Opening not present');
    const centers = [opened.from_bus, opened.to_bus];
    const neighbors = centers.map((id) =>
      [
        ...new Set(
          branches
            .filter((b) => b.from_bus === id || b.to_bus === id)
            .map((b) => (b.from_bus === id ? b.to_bus : b.from_bus))
            .filter((bus) => !centers.includes(bus)),
        ),
      ].sort((a, b) => a - b),
    );
    if (new Set([...centers, ...neighbors.flat()]).size !== buses.length)
      throw new Error('Unexpected neighborhood');
    const ids = buses.map((b) => b.id);
    selector.replaceChildren(...ids.map((id) => new Option(String(id), String(id))));
    selector.value = String(centers[0]);
    selector.disabled = false;

    const groups = new Map();
    for (const b of branches) {
      const key = [b.from_bus, b.to_bus].sort((a, c) => a - c).join('-');
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(b);
    }
    let positions = new Map();
    function draw() {
      const width = canvas.clientWidth,
        height = canvas.clientHeight;
      const dpi = Math.min(window.devicePixelRatio || 1, 3);
      canvas.width = Math.round(width * dpi);
      canvas.height = Math.round(height * dpi);
      const ctx = canvas.getContext('2d');
      if (!ctx || !width) return;
      const vertical = width < 520;
      ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
      ctx.textAlign = 'center';
      const layout = (x, y) =>
        vertical ? { x: y * width, y: x * height } : { x: x * width, y: y * height };
      positions = new Map([
        [centers[0], layout(0.34, 0.5)],
        [centers[1], layout(0.66, 0.5)],
      ]);
      neighbors.forEach((side, index) =>
        side.forEach((id, i) => {
          positions.set(
            id,
            layout(
              index === 0 ? 0.095 : 0.905,
              0.23 + 0.54 * (side.length === 1 ? 0.5 : i / (side.length - 1)),
            ),
          );
        }),
      );
      const selected = Number(selector.value);
      for (const parallel of groups.values()) {
        parallel.forEach((branch, i) => {
          const p1 = positions.get(branch.from_bus),
            p2 = positions.get(branch.to_bus);
          const dx = p2.x - p1.x,
            dy = p2.y - p1.y,
            length = Math.hypot(dx, dy);
          const offset = (i - (parallel.length - 1) / 2) * 14;
          const mx = (p1.x + p2.x) / 2 - (offset * dy) / length,
            my = (p1.y + p2.y) / 2 + (offset * dx) / length;
          ctx.lineWidth = branch.in_service ? 2 : 2.5;
          ctx.strokeStyle = branch.in_service ? '#58967e' : '#ebb36b';
          ctx.setLineDash(branch.in_service ? [] : [7, 6]);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          if (branch.in_service) ctx.quadraticCurveTo(mx, my, p2.x, p2.y);
          else {
            ctx.lineTo(mx - (9 * dx) / length, my - (9 * dy) / length);
            ctx.moveTo(mx + (9 * dx) / length, my + (9 * dy) / length);
            ctx.lineTo(p2.x, p2.y);
          }
          ctx.stroke();
          if (!branch.in_service) {
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(mx - (9 * dx) / length, my - (9 * dy) / length);
            ctx.lineTo(
              mx + (5 * dx) / length + (9 * dy) / length,
              my + (5 * dy) / length - (9 * dx) / length,
            );
            ctx.stroke();
          }
        });
      }
      ctx.setLineDash([]);
      for (const [id, p] of positions) {
        const active = id === selected;
        ctx.strokeStyle = active ? '#fff1ab' : '#deeadc';
        ctx.lineWidth = active ? 7 : 5;
        ctx.beginPath();
        if (vertical) {
          ctx.moveTo(p.x - 13, p.y);
          ctx.lineTo(p.x + 13, p.y);
        } else {
          ctx.moveTo(p.x, p.y - 13);
          ctx.lineTo(p.x, p.y + 13);
        }
        ctx.stroke();
        ctx.font = '600 13px system-ui, sans-serif';
        ctx.fillStyle = active ? '#fff1ab' : '#f0f6ec';
        const labelX = vertical && centers.includes(id) ? p.x + 35 : p.x;
        const labelY = vertical && centers.includes(id) ? p.y + 4 : Math.max(16, p.y - 20);
        ctx.fillText(String(id), labelX, labelY);
      }
      ctx.font = '12px system-ui, sans-serif';
      ctx.fillStyle = '#ffcf93';
      const p = positions.get(centers[0]),
        q = positions.get(centers[1]);
      const cx = (p.x + q.x) / 2,
        cy = (p.y + q.y) / 2;
      ctx.fillText('Open · #' + opened.row, vertical ? cx - 53 : cx, vertical ? cy + 3 : cy - 16);
    }
    function inspect() {
      const id = Number(selector.value),
        bus = buses.find((item) => item.id === id);
      const outcome = bus.verified_violation
        ? 'outside the study voltage band'
        : 'inside the study voltage band';
      if (workspaceLink) {
        const target = new URL(workspaceLink.href);
        target.searchParams.set('bus', String(id));
        workspaceLink.href = target.href;
      }
      reading.textContent =
        'Bus ' +
        id +
        ' · ' +
        bus.nominal_kv +
        ' kV · AC voltage ' +
        bus.verified_voltage_pu.toFixed(5) +
        ' pu, ' +
        outcome +
        '.';
      draw();
    }
    selector.addEventListener('change', inspect);
    canvas.addEventListener('click', (event) => {
      const bounds = canvas.getBoundingClientRect();
      const x = event.clientX - bounds.left,
        y = event.clientY - bounds.top;
      for (const [id, p] of positions) {
        if (Math.hypot(x - p.x, y - p.y) < 29) {
          selector.value = String(id);
          inspect();
          break;
        }
      }
    });
    const table = document.createElement('table');
    table.setAttribute('aria-label', 'MATPOWER source rows and normal MVA ratings');
    const header = table.createTHead().insertRow();
    for (const name of ['Source row', 'From bus', 'To bus', 'State', 'Continuous MVA']) {
      const cell = document.createElement('th');
      cell.scope = 'col';
      cell.textContent = name;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const b of branches) {
      const row = body.insertRow();
      for (const val of [b.row, b.from_bus, b.to_bus, b.in_service ? 'In service' : 'Open', b.rating_mva])
        row.insertCell().textContent = String(val);
    }
    circuits.replaceChildren(table);
    inspect();
    if ('ResizeObserver' in window) new ResizeObserver(draw).observe(canvas);
    else window.addEventListener('resize', draw);
  }
  fetch('assets/data/gnn-oneline.json')
    .then((r) => {
      if (!r.ok) throw new Error('Missing case excerpt');
      return r.json();
    })
    .then(show)
    .catch(() => {
      reading.textContent =
        'The verified case excerpt could not be displayed. Open the full model or download the source excerpt below.';
    });
})();
