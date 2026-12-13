/* Inspect source pixels without replacing the image, opening a dialog or copying a slide. */
(() => {
  'use strict';

  const lens = document.createElement('canvas');
  const context = lens.getContext('2d');
  if (!context) return;
  const marker = document.createElement('span');
  lens.className = 'image-lens';
  marker.className = 'image-target';
  lens.setAttribute('aria-hidden', 'true');
  marker.setAttribute('aria-hidden', 'true');

  let active = null;
  function close() {
    if (!active) return;
    const { host, button } = active;
    active = null;
    lens.remove();
    marker.remove();
    button.setAttribute('aria-pressed', 'false');
    host.removeAttribute('data-inspecting-image');
    host.dispatchEvent(new Event('image-inspection'));
  }

  const clamp = (x, min, max) => Math.max(min, Math.min(max, x));

  // The galleries and matrix center their images with object-fit: contain.
  // Exclude the letterbox area when mapping the pointer to source pixels.
  function inspect(image, host, button, point, pinned) {
    const { naturalWidth, naturalHeight, clientWidth, clientHeight } = image;
    if (!naturalWidth || !clientWidth || !clientHeight) return;
    const gutter = host.hasAttribute('data-carousel') ? 46 : 8;
    const size = Math.floor(Math.min(224, clientHeight * 0.8, clientWidth / 2 - gutter));
    if (size < 1) return;
    const rect = image.getBoundingClientRect();
    const scale = Math.min(clientWidth / naturalWidth, clientHeight / naturalHeight);
    const width = naturalWidth * scale, height = naturalHeight * scale;
    const left = rect.left + image.clientLeft + (clientWidth - width) / 2;
    const top = rect.top + image.clientTop + (clientHeight - height) / 2;
    const u = point.u ?? (point.clientX - left) / width;
    const v = point.v ?? (point.clientY - top) / height;
    if (!pinned && (u < 0 || u > 1 || v < 0 || v > 1)) {
      if (!active?.pinned) close();
      return;
    }
    if (active?.image !== image) {
      close();
      host.append(marker, lens);
      host.setAttribute('data-inspecting-image', '');
      host.dispatchEvent(new Event('image-inspection'));
    }
    const base = host.getBoundingClientRect();
    const magnification = clamp(1 / scale, 2, 4);
    const sample = Math.min(naturalWidth, naturalHeight, size / scale / magnification);
    const x = clamp(u * naturalWidth, sample / 2, naturalWidth - sample / 2);
    const y = clamp(v * naturalHeight, sample / 2, naturalHeight - sample / 2);
    active = { image, host, button, pinned, u: x / naturalWidth, v: y / naturalHeight };
    button.setAttribute('aria-pressed', String(pinned));

    const pixels = Math.round(size * Math.min(window.devicePixelRatio || 1, 2));
    if (lens.width !== pixels) lens.width = lens.height = pixels;
    context.clearRect(0, 0, pixels, pixels);
    context.drawImage(image, x - sample / 2, y - sample / 2, sample, sample, 0, 0, pixels, pixels);

    const px = left + x * scale, py = top + y * scale;
    const originX = base.left + host.clientLeft, originY = base.top + host.clientTop;
    const offset = sample * scale / 2 + 10;
    const zoomX = px < rect.left + rect.width / 2 ? px + offset : px - size - offset;
    lens.style.width = lens.style.height = size + 'px';
    lens.style.left = clamp(zoomX, rect.left + gutter, rect.right - size - gutter) - originX + 'px';
    lens.style.top = clamp(py - size / 2, rect.top + 5, rect.bottom - size - 5) - originY + 'px';
    marker.style.width = marker.style.height = sample * scale + 'px';
    marker.style.left = px - originX + 'px';
    marker.style.top = py - originY + 'px';
  }

  function enable(host, imageFor, controls) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'image-zoom';
    button.setAttribute('aria-label', 'Magnify image');
    button.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-description', 'Drag or use arrow keys to pan. Press Escape to close.');
    button.title = 'Magnify image · Drag or use arrow keys to pan · Escape to close';
    host.classList.add('image-inspector');
    controls.appendChild(button);
    const refresh = () => { button.disabled = !imageFor()?.naturalWidth; };
    refresh();
    host.addEventListener('load', refresh, true);
    host.addEventListener('carouselchange', () => {
      if (active?.host === host) close();
      refresh();
    });
    button.addEventListener('click', () => {
      if (active?.host === host && active.pinned) close();
      else inspect(imageFor(), host, button, { u: 0.5, v: 0.5 }, true);
    });
    button.addEventListener('keydown', event => {
      if (active?.button !== button || !active.pinned || !event.key.startsWith('Arrow')) return;
      event.preventDefault();
      event.stopPropagation();
      const u = active.u + (event.key === 'ArrowLeft' ? -0.06 : event.key === 'ArrowRight' ? 0.06 : 0);
      const v = active.v + (event.key === 'ArrowUp' ? -0.06 : event.key === 'ArrowDown' ? 0.06 : 0);
      inspect(active.image, host, button, { u, v }, true);
    });

    let press = null;
    host.addEventListener('pointerdown', event => {
      press = null;
      if (event.target !== imageFor() || !event.isPrimary || event.button !== 0) return;
      // A linked screenshot remains an ordinary link until its zoom button is used.
      if (event.target.closest('a') && !active?.pinned) return;
      press = { x: event.clientX, y: event.clientY, moved: false };
    });
    host.addEventListener('dragstart', event => {
      if (press) event.preventDefault();
    });
    host.addEventListener('pointermove', event => {
      if (event.target !== imageFor() || !event.isPrimary) return;
      if (press && event.buttons) {
        if (Math.hypot(event.clientX - press.x, event.clientY - press.y) < 6) return;
        press.moved = true;
        inspect(event.target, host, button, event, true);
      } else if (event.pointerType === 'mouse') {
        inspect(event.target, host, button, event, Boolean(active?.pinned && active.host === host));
      }
    });
    host.addEventListener('pointerout', event => {
      if (active?.image === event.target && !active.pinned) close();
    });
    host.addEventListener('click', event => {
      if (event.target !== imageFor() || !press || !event.detail) return;
      event.preventDefault();
      if (press.moved) return;
      if (active?.pinned && active.host === host) close();
      else inspect(event.target, host, button, event, true);
    });
  }

  for (const gallery of document.querySelectorAll('[data-carousel]')) {
    const footer = gallery.querySelector('.carousel-footer');
    if (footer) enable(gallery, () => gallery.querySelector('.carousel-slide[aria-hidden="false"] img'), footer);
  }
  for (const image of document.querySelectorAll('.case-preview > a > img, .project-card > img')) {
    const host = image.closest('.case-preview, .project-card');
    enable(host, () => image, host);
  }
  for (const type of ['pointerdown', 'focusin']) {
    document.addEventListener(type, event => {
      if (active && event.target !== active.image && event.target !== active.button && event.target !== active.image.closest('a')) close();
    }, true);
  }
  document.addEventListener('keydown', event => { if (event.key === 'Escape') close(); });
  window.addEventListener('resize', close);
  window.addEventListener('scroll', close, { passive: true });
})();
