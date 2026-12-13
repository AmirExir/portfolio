/* Interactive close-ups use the live grid primitives, independent of the operating state. */
(() => {
  'use strict';

  const turn = Math.PI * 2;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const mix = (a, b, t) => a + (b - a) * t;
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

  function pick(model, view, project, x, y, touch) {
    for (const { bounds: box, zone } of model.annotations) {
      if (box && Math.abs(x - box.x - box.width / 2) <= box.width / 2 && y >= box.y && y <= box.y + box.height) {
        return model.parts.find(part => part.zone === zone);
      }
    }
    let selected = null, best = Infinity;
    const at = [0, 0];
    const margin = touch ? 10 : 4;
    for (const part of model.parts) {
      let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
      for (const p of bounds(part).corners) {
        project(p, view, at);
        left = Math.min(left, at[0]); right = Math.max(right, at[0]);
        top = Math.min(top, at[1]); bottom = Math.max(bottom, at[1]);
      }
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

  function drawOrbit(ctx, x, y, radius, phase, strength, label) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#86c8c7';
    ctx.globalAlpha = 0.32 * strength;
    ctx.beginPath(); ctx.arc(x, y, radius, 0, turn); ctx.stroke();
    for (const [angle, color] of [[phase, '#ffcf8c'], [phase + Math.PI, '#87e4e7']]) {
      ctx.strokeStyle = ctx.fillStyle = color;
      ctx.globalAlpha = 0.85 * strength;
      ctx.beginPath(); ctx.arc(x, y, radius, angle - 0.72, angle); ctx.stroke();
      ctx.shadowColor = color;
      ctx.shadowBlur = 9;
      ctx.beginPath(); ctx.arc(x + radius * Math.cos(angle), y + radius * Math.sin(angle), 2.4, 0, turn); ctx.fill();
      ctx.shadowBlur = 0;
    }
    ctx.font = '500 12px system-ui, sans-serif';
    ctx.textAlign = 'center';
    const w = ctx.measureText(label).width + 28;
    ctx.globalAlpha = strength;
    ctx.fillStyle = '#0d1c22';
    ctx.strokeStyle = '#637977';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x - w / 2, y + radius - 9, w, 26, 13);
    else ctx.rect(x - w / 2, y + radius - 9, w, 26);
    ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#f4dbb3';
    ctx.fillText(label, x, y + radius + 8);
  }

  function closeUp(ctx, part, view, project, paint, progress, age, pulse) {
    const strength = progress * progress * (3 - 2 * progress);
    const { center, points, buffer } = bounds(part);
    const source = [0, 0];
    project(center, view, source);
    const radius = Math.min(view.height * 0.124, view.width * 0.30);
    const x = mix(source[0], clamp(source[0], radius + 12, view.width - radius - 12), strength);
    const y = mix(source[1], view.height * (view.mobile ? 0.615 : 0.63), strength);
    // Orbit around the local vertical axis. The cutaway models have open backs,
    // so the camera sweeps across the detailed front and side, then returns.
    const angle = -0.93 - 0.35 * Math.sin(age * 1.22) - 0.41 * pulse;
    const c = Math.cos(angle), s = Math.sin(angle);
    const xx = c - 0.43 * s, xz = s + 0.43 * c;
    const yx = -0.38 * s, yz = 0.38 * c;
    let extent = 0;
    for (const p of points) {
      const dx = p[0] - center[0], dz = p[2] - center[2];
      extent = Math.max(extent, (xx * dx + xz * dz) ** 2 + (yx * dx + yz * dz - 0.95 * (p[1] - center[1])) ** 2);
    }
    const scale = radius * (0.91 + pulse * 0.04) / Math.sqrt(extent || 1);
    const focus = {
      mobile: false, scale: mix(view.scale, scale, strength), buffer,
      project(p, out, i) {
        const dx = p[0] - center[0], dz = p[2] - center[2];
        project(p, view, out, i);
        out[i] = mix(out[i], x + (xx * dx + xz * dz) * scale, strength);
        out[i + 1] = mix(out[i + 1], y + (yx * dx + yz * dz - 0.95 * (p[1] - center[1])) * scale, strength);
      },
    };
    ctx.save();
    try {
      const r = radius * (0.45 + strength * 0.55);
      const halo = ctx.createRadialGradient(x, y, 0, x, y, r * 1.42);
      halo.addColorStop(0, '#1c343b');
      halo.addColorStop(0.69, '#061318');
      halo.addColorStop(0.71, '#0b191ce0');
      halo.addColorStop(1, '#07141a00');
      ctx.globalAlpha = strength;
      ctx.fillStyle = halo;
      ctx.fillRect(x - 1.5 * r, y - 1.5 * r, 3 * r, 3 * r);
      paint(part, focus);
      drawOrbit(ctx, x, y, r, age * 0.75 + strength * 1.6 + pulse, strength, part.label);
    } finally { ctx.restore(); }
  }

  /** Bind one hero to the site's existing frame clock and motion preference. */
  function create(host, running, redraw) {
    let model, view, project;
    let enabled = false, touch = false;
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
        host.setAttribute('aria-label', 'Power grid. Use the arrow keys to inspect equipment and Escape to return.');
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
      target = part;
      if (part) host.dataset.gridFocus = part.label;
      else delete host.dataset.gridFocus;
      if (activate) clicked = view.time;
      if (!running()) {
        current = part;
        progress = part ? 1 : 0;
        redraw();
      }
    };
    const reset = () => {
      target = current = null;
      progress = 0;
      clicked = -Infinity;
      announcement.textContent = '';
      delete host.dataset.gridFocus;
    };

    const atPointer = event => {
      const rect = host.getBoundingClientRect();
      return pick(model, view, project, (event.clientX - rect.left) * view.width / rect.width,
        (event.clientY - rect.top) * view.height / rect.height, touch);
    };
    host.addEventListener('pointermove', event => {
      if (!enabled || !running() || event.pointerType === 'touch') return;
      touch = false;
      select(atPointer(event));
    });
    host.addEventListener('pointerleave', event => {
      if (event.pointerType !== 'touch') select(null);
    });
    // Some browsers dispatch a MouseEvent for a tap, without a pointerType.
    // Act on click only, so dragging the page does not select equipment.
    host.addEventListener('pointerdown', event => { touch = event.pointerType === 'touch'; });
    host.addEventListener('click', event => {
      if (!enabled) return;
      const part = atPointer(event);
      const dismiss = (touch || !running()) && part === target;
      select(dismiss ? null : part, Boolean(part && !dismiss));
    });
    document.addEventListener('pointerdown', event => {
      if (!host.contains(event.target)) select(null);
    });
    document.addEventListener('keydown', event => {
      if (event.key === 'Escape' && target) {
        select(null);
        announcement.textContent = '';
      }
    });
    host.addEventListener('blur', () => select(null));
    host.addEventListener('keydown', event => {
      if (!enabled || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Enter'].includes(event.key)) return;
      event.preventDefault();
      const step = event.key === 'ArrowLeft' || event.key === 'ArrowUp' ? -1 : 1;
      const index = model.parts.indexOf(target);
      const count = model.parts.length;
      const next = index < 0 ? (step > 0 ? 0 : count - 1) : (index + step + count) % count;
      const part = event.key === 'Enter' && target ? target : model.parts[next];
      select(part, event.key === 'Enter');
      announcement.textContent = `${part.label}, ${model.parts.indexOf(part) + 1} of ${count}`;
    });

    function render(ctx, geometry, camera, projection, paint) {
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
      try {
        closeUp(ctx, current, view, project, paint, progress, age, pulse);
      } catch (error) {
        setAvailable(false);
        console.warn('Grid close-up unavailable. Keeping the overview.', error);
      }
    }
    return { render, reset, setAvailable };
  }

  window.GridInspection = Object.freeze({ create });
})();
