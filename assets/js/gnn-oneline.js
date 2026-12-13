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
    const byId = new Map(buses.map((bus) => [bus.id, bus]));
    selector.replaceChildren(...buses.map(({ id }) => new Option(String(id), String(id))));
    selector.value = String(centers[0]);
    selector.disabled = false;

    const groups = new Map();
    for (const b of branches) {
      const key = [b.from_bus, b.to_bus].sort((a, c) => a - c).join('-');
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(b);
    }
    let positions = new Map(), spans = [], openLabel, preview = null;
    function drawDetail(ctx, width, height, vertical) {
      const isBus = preview.id != null;
      const lines = isBus
        ? ['Bus ' + preview.id, preview.nominal_kv + ' kV', 'AC ' + preview.verified_voltage_pu.toFixed(5) + ' pu']
        : ['Row ' + preview.row, preview.in_service ? 'In service' : 'Open', preview.rating_mva + ' MVA cont.'];
      // Use the empty side of the open span on phones, below it on wider screens.
      const w = vertical ? Math.min(140, width / 2 - 26) : 150;
      if (w < 80) return;
      const x = vertical ? width / 2 + 21 : (width - w) / 2;
      const y = vertical ? height / 2 - 30 : height - 66;
      ctx.fillStyle = '#092720';
      ctx.strokeStyle = '#77c9b7';
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x, y, w, 60, 9);
      else ctx.rect(x, y, w, 60);
      ctx.fill();
      ctx.stroke();
      lines.forEach((line, i) => {
        ctx.font = i === 0 ? '600 13px system-ui, sans-serif' : '12px system-ui, sans-serif';
        ctx.fillStyle = i === 0 ? '#ffda96' : '#d8f7ec';
        ctx.fillText(line, x + w / 2, y + 17 + 17 * i, w - 10);
      });
    }

    function draw() {
      const width = canvas.clientWidth,
        height = canvas.clientHeight;
      const dpi = Math.min(window.devicePixelRatio || 1, 3);
      if (canvas.width !== Math.round(width * dpi)) canvas.width = Math.round(width * dpi);
      if (canvas.height !== Math.round(height * dpi)) canvas.height = Math.round(height * dpi);
      const ctx = canvas.getContext('2d');
      if (!ctx || !width) return;
      const vertical = width < 520;
      ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
      ctx.clearRect(0, 0, width, height);
      spans = [];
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
          spans.push({ branch, p1, dx, dy, length, offset });
          ctx.lineWidth = branch.in_service ? 2 : 2.5;
          ctx.strokeStyle = branch.in_service ? '#58967e' : '#ebb36b';
          if (branch === preview) {
            ctx.lineWidth = 4;
            ctx.strokeStyle = branch.in_service ? '#89eed9' : '#ffda96';
          }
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
        const highlighted = preview?.id === id;
        if (highlighted) {
          ctx.beginPath();
          ctx.arc(p.x, p.y, 18, 0, 2 * Math.PI);
          ctx.strokeStyle = '#89eed9';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
        ctx.strokeStyle = active ? '#fff1ab' : '#deeadc';
        ctx.lineWidth = highlighted ? 9 : active ? 7 : 5;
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
        // Keep the ID clear of the focus ring, including the top row on phones.
        p.labelX = vertical ? p.x + (p.x > width / 2 ? -39 : 39) : p.x;
        p.labelY = vertical ? p.y + 4 : p.y - 22;
        ctx.fillText(String(id), p.labelX, p.labelY);
      }
      ctx.font = '12px system-ui, sans-serif';
      ctx.fillStyle = '#ffcf93';
      const p = positions.get(centers[0]),
        q = positions.get(centers[1]);
      const cx = (p.x + q.x) / 2,
        cy = (p.y + q.y) / 2;
      openLabel = { x: vertical ? cx - 53 : cx, y: vertical ? cy + 3 : cy - 16 };
      ctx.fillText('Open · #' + opened.row, openLabel.x, openLabel.y);
      if (preview) drawDetail(ctx, width, height, vertical);
    }
    function inspect() {
      const id = Number(selector.value),
        bus = byId.get(id);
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
    function hit(event) {
      const bounds = canvas.getBoundingClientRect();
      const x = (event.clientX - bounds.left) * canvas.clientWidth / bounds.width;
      const y = (event.clientY - bounds.top) * canvas.clientHeight / bounds.height;
      for (const [id, p] of positions) {
        if (Math.hypot(x - p.x, y - p.y) < 29 ||
            (Math.abs(x - p.labelX) < 20 && Math.abs(y - p.labelY + 4) < 11)) return byId.get(id);
      }
      if (openLabel && Math.abs(x - openLabel.x) < 43 && Math.abs(y - openLabel.y + 4) < 11) return opened;
      let nearest = null, distance = 10;
      for (const { branch, p1, dx, dy, length, offset } of spans) {
        // The quadratic control lies halfway along the span, so its normal
        // displacement is 2t(1-t) times the offset. Distinguish parallel rows.
        const t = ((x - p1.x) * dx + (y - p1.y) * dy) / (length * length);
        if (t < 0 || t > 1) continue;
        const normal = ((y - p1.y) * dx - (x - p1.x) * dy) / length;
        const gap = Math.abs(normal - 2 * t * (1 - t) * offset);
        if (gap < distance) {
          nearest = branch;
          distance = gap;
        }
      }
      return nearest;
    }
    function highlight(item) {
      if (preview === item) return;
      preview = item;
      canvas.style.cursor = item ? 'pointer' : '';
      draw();
    }
    selector.addEventListener('change', () => {
      preview = null;
      inspect();
    });
    canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'touch') highlight(hit(event));
    });
    canvas.addEventListener('pointerleave', (event) => {
      if (event.pointerType !== 'touch') highlight(null);
    });
    canvas.addEventListener('click', (event) => {
      const item = hit(event);
      highlight(item);
      if (item?.id != null) {
        selector.value = String(item.id);
        inspect();
      }
    });
    document.addEventListener('pointerdown', (event) => {
      if (event.target !== canvas) highlight(null);
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') highlight(null);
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
