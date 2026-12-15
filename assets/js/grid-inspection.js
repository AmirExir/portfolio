/* One inspection lens for the power grid and the portfolio's projected artwork. */
(() => {
  'use strict';

  const turn = Math.PI * 2;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const mix = (a, b, t) => a + (b - a) * t;
  const ease = t => t * t * (3 - 2 * t);
  const dimensions = new WeakMap();

  // Bound the actual model once, including the wind blades that are drawn dynamically.
  function bounds(part) {
    if (dimensions.has(part)) return dimensions.get(part);
    const points = part.items.flatMap(item => item.points);
    for (const { group, x, y, z, radius } of part.wind) {
      points.push(group.p(x - radius, y, z), group.p(x + radius, y, z),
        group.p(x, y - radius, z), group.p(x, y + radius, z));
    }
    const axes = [0, 1, 2].map(i => {
      const values = points.map(p => p[i]);
      return [Math.min(...values), Math.max(...values)];
    });
    const corners = axes[0].flatMap(x => axes[1].flatMap(y => axes[2].map(z => [x, y, z])));
    const center = axes.map(([a, b]) => (a + b) / 2);
    // Reuse a separate projection buffer so the overview paths stay pickable.
    const buffer = new Float32Array(Math.max(...part.items.map(item => item.screen.length)));
    const result = { points, corners, center, buffer };
    dimensions.set(part, result);
    return result;
  }

  // Use the original projected paths, never the enlarged copy under the pointer.
  function distanceToLines(part, x, y) {
    let best = Infinity;
    for (const { screen } of part.items) {
      for (let i = 2; i < screen.length; i += 2) {
        const dx = screen[i] - screen[i - 2], dy = screen[i + 1] - screen[i - 1];
        const px = x - screen[i - 2], py = y - screen[i - 1];
        const t = clamp((px * dx + py * dy) / (dx * dx + dy * dy || 1), 0, 1);
        best = Math.min(best, (px - t * dx) ** 2 + (py - t * dy) ** 2);
      }
    }
    return Math.sqrt(best);
  }

  function footprint(part, view, project) {
    const at = [0, 0];
    let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    for (const p of bounds(part).corners) {
      project(p, view, at);
      left = Math.min(left, at[0]); right = Math.max(right, at[0]);
      top = Math.min(top, at[1]); bottom = Math.max(bottom, at[1]);
    }
    return { left, right, top, bottom };
  }

  function pick(model, view, project, x, y, touch) {
    for (const { bounds: box, zone } of model.annotations) {
      if (box && Math.abs(x - box.x - box.width / 2) <= box.width / 2 && y >= box.y && y <= box.y + box.height) {
        return model.parts.find(part => part.zone === zone);
      }
    }
    let selected = null, best = Infinity;
    const margin = touch ? 10 : 4;
    for (const part of model.parts) {
      const { left, right, top, bottom } = footprint(part, view, project);
      if (x < left - margin || x > right + margin || y < top - margin || y > bottom + margin) continue;
      const distance = distanceToLines(part, x, y);
      if (part.wire && distance > margin) continue;
      const offset = Math.hypot((2 * x - left - right) / (right - left + margin),
        (2 * y - top - bottom) / (bottom - top + margin));
      // A direct hit can pick a conductor between closely spaced devices.
      // Its priority falls off more quickly than the surrounding equipment.
      const score = part.wire ? 1.75 + distance * 2.5 : Math.min(distance, 10) + offset * 4;
      if (score < best) { best = score; selected = part; }
    }
    return selected;
  }

  function drawLocator(ctx, box, x, y, radius, strength) {
    const side = x > (box.left + box.right) / 2 ? 1 : -1;
    const edge = side > 0 ? box.right + 5 : box.left - 5;
    if ((x - edge) * side < radius + 5) return;
    const mid = (box.top + box.bottom) / 2;
    ctx.strokeStyle = '#ffd89b';
    ctx.globalAlpha = strength * 0.88;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (const dx of [-1, 1]) {
      for (const dy of [-1, 1]) {
        const a = dx === 1 ? box.right + 5 : box.left - 5;
        const b = dy === 1 ? box.bottom + 5 : box.top - 5;
        ctx.moveTo(a - dx * 7, b); ctx.lineTo(a, b); ctx.lineTo(a, b - dy * 7);
      }
    }
    ctx.stroke();
    // A dashed leader keeps the selection distinct from the phase conductors.
    ctx.setLineDash([2, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(edge, mid); ctx.lineTo(x, y); ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawStage(ctx, x, y, r, strength) {
    ctx.save();
    try {
      ctx.beginPath(); ctx.arc(x, y, r - 4, 0, turn); ctx.clip();
      const horizon = y + r * 0.22;
      ctx.globalAlpha = 0.16 * strength;
      ctx.strokeStyle = '#72cbce';
      ctx.lineWidth = 0.65;
      ctx.beginPath();
      for (let i = -8; i <= 8; i += 1) {
        ctx.moveTo(x + r * i * 0.12, horizon);
        ctx.lineTo(x + r * i * 0.33, y + r);
      }
      for (const depth of [0, 0.065, 0.15, 0.27, 0.44, 0.68]) {
        ctx.moveTo(x - r, horizon + r * depth); ctx.lineTo(x + r, horizon + r * depth);
      }
      ctx.stroke();
    } finally { ctx.restore(); }
  }

  function drawOrbit(ctx, x, y, radius, phase, strength, label, status) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#86c8c7';
    ctx.globalAlpha = 0.32 * strength;
    ctx.beginPath(); ctx.arc(x, y, radius, 0, turn); ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < 72; i += 1) {
      const angle = turn * i / 72;
      const dx = Math.cos(angle), dy = Math.sin(angle);
      const inner = radius - (i % 6 === 0 ? 8 : 4);
      ctx.moveTo(x + dx * inner, y + dy * inner);
      ctx.lineTo(x + dx * (radius - 2), y + dy * (radius - 2));
    }
    ctx.stroke();
    for (const [angle, color] of [[phase, '#ffcf8c'], [phase + Math.PI, '#87e4e7']]) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.globalAlpha = 0.85 * strength;
      ctx.beginPath(); ctx.arc(x, y, radius, angle - 0.72, angle); ctx.stroke();
      ctx.shadowColor = color;
      ctx.shadowBlur = 9;
      ctx.beginPath(); ctx.arc(x + radius * Math.cos(angle), y + radius * Math.sin(angle), 2.4, 0, turn); ctx.fill();
      ctx.shadowBlur = 0;
    }
    ctx.textBaseline = 'alphabetic';
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    const titleWidth = ctx.measureText(label).width + 30;
    ctx.font = '500 10.5px system-ui, sans-serif';
    const w = Math.max(126, titleWidth, status ? ctx.measureText(status).width + 20 : 0);
    ctx.globalAlpha = strength;
    ctx.fillStyle = '#0b181df7';
    ctx.strokeStyle = '#526d70';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x - w / 2, y + radius - 19, w, 40, 12);
    else ctx.rect(x - w / 2, y + radius - 19, w, 40);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#f4dbb3';
    ctx.font = '600 12px system-ui, sans-serif';
    ctx.fillText(label, x, y + radius - 3);
    ctx.font = '500 10.5px system-ui, sans-serif';
    ctx.fillStyle = status ? '#8ee3de' : '#aec4c5';
    ctx.fillText(status || '↔  Drag to rotate', x, y + radius + 11);
    return w;
  }

  const autoAngle = (age, pulse) => -0.93 - 0.35 * Math.sin(age * 1.22) - 0.41 * pulse;

  function closeUp(ctx, part, view, project, paint, progress, age, pulse, angle = autoAngle(age, pulse)) {
    const strength = ease(progress);
    const { center, points, buffer } = bounds(part);
    const box = footprint(part, view, project);
    const source = [0, 0];
    project(center, view, source);
    // Reserve space above for the view selector and below for the caption.
    const radius = Math.min(view.height * 0.112, view.width * 0.28);
    // Choose the side before pointer parallax so a central tower cannot flip the view.
    const right = view.cx + (center[0] + center[2] * 0.43) * view.scale < view.width / 2;
    const offset = radius + 52;
    const targetX = clamp(right ? box.right + offset : box.left - offset, radius + 12, view.width - radius - 12);
    const targetY = view.height * (view.mobile ? 0.618 : 0.651);
    const x = mix(source[0], targetX, strength), y = mix(source[1], targetY, strength);
    // Orbit around the local vertical axis. The cutaway models have open backs,
    // so the camera sweeps across the detailed front and side, then returns.
    const c = Math.cos(angle), s = Math.sin(angle);
    const xx = c - 0.43 * s, xz = s + 0.43 * c;
    const yx = -0.38 * s, yz = 0.38 * c;
    let extent = 0;
    for (const p of points) {
      const dx = p[0] - center[0], dz = p[2] - center[2];
      extent = Math.max(extent, (xx * dx + xz * dz) ** 2 + (yx * dx + yz * dz - 0.95 * (p[1] - center[1])) ** 2);
    }
    const scale = radius * (0.86 + pulse * 0.04) / Math.sqrt(extent || 1);
    const focus = {
      mobile: false, scale: mix(view.scale, scale, strength), buffer,
      project(p, out, i) {
        const dx = p[0] - center[0], dz = p[2] - center[2];
        project(p, view, out, i);
        out[i] = mix(out[i], targetX + (xx * dx + xz * dz) * scale, strength);
        out[i + 1] = mix(out[i + 1], targetY - 6 + (yx * dx + yz * dz - 0.95 * (p[1] - center[1])) * scale, strength);
      },
    };
    return paintLens(ctx, box, { x, y, radius, strength, age, pulse, angle }, part.label,
      view.getStatus?.(part), () => paint(part, focus));
  }

  function paintLens(ctx, box, { x, y, radius, strength, age, pulse, angle }, label, status, paint) {
    ctx.save();
    try {
      const r = radius * (0.45 + strength * 0.55);
      drawLocator(ctx, box, x, y, r, strength);
      const halo = ctx.createRadialGradient(x, y, 0, x, y, r * 1.42);
      halo.addColorStop(0, '#1c343b');
      halo.addColorStop(0.69, '#061318');
      halo.addColorStop(0.71, '#0b191ce0');
      halo.addColorStop(1, '#07141a00');
      ctx.globalAlpha = strength;
      ctx.fillStyle = halo;
      ctx.fillRect(x - 1.5 * r, y - 1.5 * r, 3 * r, 3 * r);
      drawStage(ctx, x, y, r, strength);
      ctx.save();
      try { paint(r); } finally { ctx.restore(); }
      const phase = age * 0.75 + strength * 1.6 + pulse + angle;
      const labelWidth = drawOrbit(ctx, x, y, r, phase, strength, label, status);
      return { x, y, r, labelWidth };
    } finally { ctx.restore(); }
  }

  // Other renderers supply projected regions and a second camera for the
  // selected detail. Keep their copy, captions and controls outside the lens.
  function illustrateDetail(ctx, part, view, paint, progress, age, pulse, angle) {
    const { width, height, type, hero } = view;
    const chapter = !hero && (type === 'learning' || type === 'evidence');
    const inset = ['atlas', 'rag', 'workflow'].includes(type);
    const stacked = chapter && height > 500;
    const left = chapter && !stacked && type === 'evidence' ? width * 0.5 : 0;
    const right = chapter && !stacked && type === 'learning' ? width * 0.54 : width;
    const top = hero ? height * 0.515 : stacked ? height * 0.55 : inset ? 36 : 10;
    const bottom = hero ? height * 0.728 : height - (chapter ? 75 : inset ? 58 : 30);
    const radius = Math.max(12, Math.min(118, (right - left) * 0.3, (bottom - top) / 2));
    const pad = Math.min((right - left) / 2, Math.max(radius + 8, 87));
    const strength = ease(progress);
    const side = part.rightSide ? 1 : -1;
    const destX = clamp(part.x + side * (radius + part.rx + 24), left + pad, right - pad);
    const x = mix(part.x, destX, strength);
    const y = mix(part.y, (top + bottom) / 2, strength);
    const box = {
      left: Math.max(left + 7, part.x - part.rx), right: Math.min(right - 7, part.x + part.rx),
      top: Math.max(top, part.y - part.ry), bottom: Math.min(bottom, part.y + part.ry),
    };
    return paintLens(ctx, box, { x, y, radius, strength, age, pulse, angle }, part.label, null, r => {
      // Renderers set their own stroke opacity. Reveal their content through
      // an opening iris so fine lines do not pop in before the frame appears.
      ctx.beginPath(); ctx.arc(x, y, (r - 4) * Math.sqrt(strength), 0, turn); ctx.clip();
      paint(part, { x, y: y - 5, radius: r * (0.88 + pulse * 0.04), angle: angle + 0.93 });
    });
  }

  function pickRegion(parts, x, y, touch) {
    let best = 1, selected = null;
    const margin = touch ? 10 : 3;
    for (const part of parts) {
      const distance = ((x - part.x) / (part.rx + margin)) ** 2 + ((y - part.y) / (part.ry + margin)) ** 2;
      if (distance < best) { selected = part; best = distance; }
    }
    return selected;
  }

  const titles = {
    evidence: 'Knowledge systems', learning: 'Machine learning', fault: 'Fault classification',
    forecast: 'Load forecasting', atlas: 'Infrastructure atlas', rag: 'Document retrieval', workflow: 'Market workflow',
  };

  /** Bind one illustration to the site's existing frame clock and motion preference. */
  function create(host, running, redraw, onNote) {
    const regions = { parts: [] };
    let presented = false, failed = false;
    let model, view, project;
    let enabled = false, touch = false, suppressClick = false;
    let lens = null, anchor = null, press = null, manual = null;
    let angle = autoAngle(0, 0);
    let current = null, target = null, progress = 0, started = 0, clicked = -Infinity;
    const announcement = document.createElement('span');
    announcement.className = 'sr-only';
    announcement.setAttribute('role', 'status');
    host.appendChild(announcement);
    const setAvailable = available => {
      enabled = available && Boolean(model);
      if (enabled) {
        host.removeAttribute('aria-hidden');
        host.tabIndex = 0;
        host.setAttribute('role', 'group');
        const title = titles[view.type] || 'Power grid';
        host.setAttribute('aria-label', `${title}. Arrow keys select details. Shift and left or right rotate. Escape returns to the overview.`);
      } else {
        reset();
        host.removeAttribute('tabindex');
        host.removeAttribute('role');
        host.removeAttribute('aria-label');
        host.setAttribute('aria-hidden', 'true');
      }
    };
    const select = (part, activate = false) => {
      if (part === target && !activate) return;
      manual = null;
      clicked = activate ? view.time : -Infinity;
      if (target?.note !== part?.note) onNote?.(part?.note);
      target = part;
      const attribute = model === regions ? 'sceneFocus' : 'gridFocus';
      if (part) host.dataset[attribute] = part.label;
      else delete host.dataset[attribute];
      if (!running()) {
        current = part;
        progress = part ? 1 : 0;
        redraw();
      }
    };
    const release = () => {
      if (!press) return;
      const id = press.id;
      if (press.moving && manual) manual.time = view.time;
      press = null;
      delete host.dataset.gridDragging;
      if (host.hasPointerCapture(id)) host.releasePointerCapture(id);
    };
    const reset = () => {
      release();
      if (target?.note) onNote?.();
      target = current = null;
      lens = anchor = manual = null;
      progress = 0;
      clicked = -Infinity;
      announcement.textContent = '';
      delete host.dataset.gridFocus;
      delete host.dataset.sceneFocus;
    };

    const rotateTo = value => {
      manual = { angle: clamp(value, -1.66, -0.46), time: view.time };
      if (!running()) redraw();
    };

    const atPointer = event => {
      const rect = host.getBoundingClientRect();
      const x = (event.clientX - rect.left) * view.width / rect.width;
      const y = (event.clientY - rect.top) * view.height / rect.height;
      if (lens && target && current === target && progress > 0.5) {
        if (Math.hypot(x - lens.x, y - lens.y) <= lens.r) return target;
        if (Math.abs(x - lens.x) <= lens.labelWidth / 2 && Math.abs(y - lens.y - lens.r - 1) <= 20) return target;
        // Keep the selection on the short trip from the object to its lens.
        if (anchor && !touch) {
          const dx = lens.x - anchor.x, dy = lens.y - anchor.y;
          const t = clamp(((x - anchor.x) * dx + (y - anchor.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
          if (Math.hypot(x - anchor.x - t * dx, y - anchor.y - t * dy) < 5 + t * 32) return target;
        }
      }
      if (view.hero && (y < view.height * 0.51 || y > view.height * 0.76)) return null;
      const part = model === regions ? pickRegion(model.parts, x, y, touch) : pick(model, view, project, x, y, touch);
      anchor = part ? { x, y } : null;
      return part;
    };
    host.addEventListener('pointerdown', event => {
      if (!enabled || !event.isPrimary || event.button !== 0) return;
      touch = event.pointerType === 'touch';
      suppressClick = false;
      const part = atPointer(event);
      if (!part) return;
      press = { id: event.pointerId, part, x: event.clientX, y: event.clientY, moving: false };
      host.setPointerCapture(press.id);
    });
    host.addEventListener('pointermove', event => {
      if (press) {
        if (event.pointerId !== press.id) return;
        const dx = event.clientX - press.x;
        if (!press.moving) {
          if (Math.abs(dx) < 6 || (touch && Math.abs(event.clientY - press.y) > Math.abs(dx))) return;
          press.moving = true;
          suppressClick = true;
          press.startAngle = current === press.part ? angle : autoAngle(0, 0);
          host.dataset.gridDragging = '';
          select(press.part);
        }
        rotateTo(press.startAngle + dx / 120);
        return;
      }
      if (!enabled || !running() || event.pointerType === 'touch') return;
      touch = false;
      select(atPointer(event));
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
      host.addEventListener(type, event => {
        if (event.pointerId === press?.id) release();
      });
    }
    host.addEventListener('pointerleave', event => {
      if (!press && event.pointerType !== 'touch') select(null);
    });
    // Pointer capture also sends a click after a drag. Only taps toggle the lens.
    host.addEventListener('click', event => {
      if (!enabled || suppressClick) return;
      const part = atPointer(event);
      const dismiss = (touch || !running()) && part === target;
      select(dismiss ? null : part, Boolean(part && !dismiss));
    });
    document.addEventListener('pointerdown', event => {
      if (!host.contains(event.target)) select(null);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && (target || press)) {
        if (press) suppressClick = true;
        release();
        select(null);
        announcement.textContent = '';
      }
    });
    host.addEventListener('blur', () => { release(); select(null); });
    host.addEventListener('keydown', event => {
      if (!enabled || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Enter'].includes(event.key)) return;
      event.preventDefault();
      if (event.shiftKey && target && ['ArrowLeft', 'ArrowRight'].includes(event.key)) {
        rotateTo((manual?.angle ?? angle) + (event.key === 'ArrowLeft' ? -0.18 : 0.18));
        return;
      }
      const step = event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 1;
      const index = model.parts.indexOf(target);
      const count = model.parts.length;
      const next = index < 0 ? (step > 0 ? 0 : count - 1) : (index + step + count) % count;
      const part = event.key === 'Enter' && target ? target : model.parts[next];
      anchor = null;
      select(part, event.key === 'Enter');
      announcement.textContent = [part.label, view.getStatus?.(part), `${model.parts.indexOf(part) + 1} of ${count}`].filter(Boolean).join(', ');
    });

    function render(ctx, geometry, camera, projection, paint) {
      presented = true;
      const delta = view ? clamp(camera.time - view.time, 0, 0.08) : 0;
      model = geometry; view = camera; project = projection;
      if (!current && !target) return;
      if (running()) {
        if (current !== target) {
          progress = Math.max(0, progress - delta / (target ? 0.16 : 0.32));
          if (!progress) { current = target; started = view.time; }
        }
        if (current && current === target) progress = Math.min(1, progress + delta / 0.4);
      }
      if (!current || !progress) return;
      const age = running() ? view.time - started : 0;
      const pulse = running() ? Math.sin(Math.PI * clamp((view.time - clicked) / 1.1, 0, 1)) : 0;
      angle = autoAngle(age, pulse);
      if (manual && current === target) {
        const blend = running() && !press?.moving ? clamp((view.time - manual.time - 0.6) / 1.1, 0, 1) : 0;
        angle = mix(manual.angle, angle, ease(blend));
        if (blend === 1) manual = null;
      }
      try {
        lens = model === regions
          ? illustrateDetail(ctx, current, view, paint, progress, age, pulse, angle)
          : closeUp(ctx, current, view, project, paint, progress, age, pulse, angle);
      } catch (error) {
        failed = true;
        setAvailable(false);
        console.warn('Illustration close-up unavailable. Keeping the overview.', error);
      }
    }

    function illustrate(ctx, camera, parts, paint) {
      // Preserve identity across moving frames and side choice across parallax.
      if (regions.type !== camera.type || regions.parts.length !== parts.length) {
        reset();
        regions.type = camera.type;
        regions.parts = parts.map(() => ({}));
      }
      const middle = camera.hero || camera.height > 500 ? 0.5
        : camera.type === 'evidence' ? 0.75 : camera.type === 'learning' ? 0.27 : 0.5;
      parts.forEach((part, i) => {
        const region = regions.parts[i];
        if (region !== current) region.rightSide = part.x < camera.width * middle;
        Object.assign(region, part);
      });
      render(ctx, regions, camera, null, paint);
    }
    function finishFrame() {
      if (enabled !== (presented && !failed)) setAvailable(presented && !failed);
      presented = false;
    }
    return { render, illustrate, reset, setAvailable, finishFrame,
      get active() { return Boolean(current || target); },
    };
  }

  window.GridInspection = Object.freeze({ create });
})();
