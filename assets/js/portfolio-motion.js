/* Shared, visibility-aware scheduler for decorative engineering scenes. */
(() => {
  'use strict';

  const renderers = [window.CinematicFields, window.EngineeringScenes]
    .filter((renderer) => renderer && typeof renderer.draw === 'function');
  // Reserve the project types: a missing module must not select an unrelated
  // legacy miniature that happens to advertise the same type (e.g. forecast).
  const projectRenderers = {
    fault: window.FaultScene,
    forecast: window.ForecastScene,
  };
  if (!renderers.length && !Object.values(projectRenderers).some(renderer => typeof renderer?.draw === 'function')) return;
  const media = window.matchMedia('(prefers-reduced-motion: reduce)');
  const finePointer = window.matchMedia('(hover: hover) and (pointer: fine)');
  const root = document.documentElement;
  const toggle = document.querySelector('[data-motion-toggle]');
  const powerReplay = document.querySelector('[data-power-replay]');
  const powerPhase = document.querySelector('[data-power-phase]');
  const powerReplayLabel = document.querySelector('[data-power-replay-label]');
  const powerAnnouncement = document.querySelector('[data-power-announcement]');
  const powerControls = document.querySelector('[data-power-controls]');
  const powerStateSelect = document.querySelector('[data-power-state-select]');
  const powerViews = document.querySelector('[data-power-views]');
  const viewButtons = Array.from(powerViews?.querySelectorAll('[data-power-view]') || []);
  const viewNotes = {
    substation: 'Receiving A · The example POI is at the A-frame. Select the CT, CCVT or PT to see what each measures.',
    corridor: 'The shaded right-of-way (ROW) carries both circuits. Select the shed to inspect a possible encroachment across the dashed easement boundary.',
  };
  const powerStates = ['auto', 'base', 'open', 'redistributed', 'substation'];
  const storageKey = 'portfolio-motion-paused';
  let paused = false;
  try { paused = window.localStorage.getItem(storageKey) === 'true'; } catch { /* Preferences are optional. */ }
  let frame = 0;
  let lastFrame = 0;
  let lastTick = 0;
  const scenes = [];
  const maximumBuffer = 2048;
  const modeDescriptions = {
    grid: 'Transmission planning and grid automation',
    knowledge: 'Trace an answer back to the ERCOT documents that support it.',
    learning: 'Compare predicted overloads with solved AC power flows.',
  };

  function updateHeroAnnotation(scene) {
    const mode = scene.host.dataset.fieldState || 'grid';
    const powerActive = mode === 'grid' && !scene.failed
      && scene.host.classList.contains('is-ready') && window.CinematicFields?.powerJourneyAvailable;
    const legend = document.querySelector('[data-power-legend]');
    const label = document.querySelector('[data-field-label]');
    const description = document.querySelector('[data-field-description]');
    const currentView = scene.host.dataset.gridView || 'overview';
    const note = powerActive && (scene.note || viewNotes[currentView]);
    if (powerViews) {
      const views = window.PowerJourney?.views || [];
      powerViews.hidden = !powerActive || views.length < 2;
      for (const button of viewButtons) {
        button.hidden = !views.includes(button.dataset.powerView);
        button.setAttribute('aria-pressed', String(button.dataset.powerView === currentView));
      }
    }
    if (legend) legend.hidden = !powerActive || Boolean(note);
    if (label) label.hidden = powerActive;
    if (description) {
      description.textContent = note || (powerActive
        ? 'Homes · Data centers · Crypto mining · Industrial · Commercial'
        : modeDescriptions[mode] || modeDescriptions.grid);
      description.classList.toggle('field-description--loads', Boolean(powerActive && !note));
      description.classList.toggle('power-view-note', Boolean(note));
    }
  }

  const motionAllowed = () => !paused && !media.matches && !document.hidden;

  function scenePowerEvent(scene, reducedMotion = false) {
    return window.PowerJourney?.getEventState?.({
      time: scene.eventTime,
      state: scene.host.dataset.sceneState || 'auto',
      reducedMotion,
    });
  }

  function powerEventAvailable(scene) {
    return scene.type === 'field' && scene.host.dataset.fieldState === 'grid'
      && !scene.failed && scene.host.classList.contains('is-ready')
      && window.CinematicFields?.powerJourneyAvailable
      && typeof window.PowerJourney?.getEventState === 'function'
      && Boolean(window.PowerJourney.eventCues);
  }

  function updatePowerEvent(scene) {
    if (scene.type !== 'field' || !powerReplay) return;
    const available = Boolean(powerEventAvailable(scene));
    if (scene.controlsAvailable !== available) {
      scene.controlsAvailable = available;
      powerReplay.hidden = !available;
      if (powerControls) powerControls.hidden = !available;
      powerReplay.closest('.hero-bottom')?.classList.toggle('has-power-event', available);
    }
    if (!available) {
      if (scene.host.dataset.powerEvent) delete scene.host.dataset.powerEvent;
      return;
    }
    const still = paused || media.matches;
    const event = scenePowerEvent(scene, still);
    const selectedState = scene.host.dataset.sceneState || 'auto';
    const disabled = !still && selectedState === 'auto' && !event.canReplay;
    // The replay lockout starts before the strike. It can change while the
    // label still reads "Both supply paths in service".
    if (powerReplay.disabled !== disabled) powerReplay.disabled = disabled;
    if (powerStateSelect && powerStateSelect.value !== selectedState) powerStateSelect.value = selectedState;
    if (scene.host.dataset.powerEvent === event.stage && scene.still === still) return;
    scene.still = still;
    const isolated = event.stage === 'isolated' || event.stage === 'substation';
    const action = still ? (isolated ? 'Reset circuit' : 'Open circuit') : 'Replay contingency';
    scene.host.dataset.powerEvent = event.stage;
    if (powerPhase && powerPhase.textContent !== event.label) powerPhase.textContent = event.label;
    if (powerReplayLabel && powerReplayLabel.textContent !== action) powerReplayLabel.textContent = action;
    powerReplay.setAttribute('aria-label', still ? `${action} in the illustration` : 'Replay contingency sequence');
    powerReplay.title = action;
  }

  function updateStory(scene, time) {
    if (!scene.story) return;
    const ready = !scene.failed && scene.host.classList.contains('is-ready');
    const controls = scene.story.querySelector('.scene-controls');
    if (controls && controls.hidden === ready) controls.hidden = !ready;
    const label = scene.story.querySelector('[data-scene-phase]');
    if (!label) return;
    if (!ready) { label.textContent = scene.fallbackLabel; return; }
    const stage = scene.renderer.getStage({ time, state: scene.host.dataset.sceneState || 'auto' });
    if (stage !== scene.stage) {
      scene.stage = stage;
      label.textContent = scene.renderer.labels[stage] || scene.fallbackLabel;
    }
  }

  function draw(scene) {
    if (!scene.width || !scene.height || scene.failed) return;
    try {
      if (scene.strikeSuppressed && scenePowerEvent(scene)?.stage !== 'strike') {
        scene.strikeSuppressed = false;
      }
      scene.renderer.draw(scene.context, {
        type: scene.type, width: scene.width, height: scene.height,
        time: scene.time, pointerX: scene.pointerX, pointerY: scene.pointerY,
        inspection: scene.inspection,
        mode: scene.host.dataset.fieldState || 'grid',
        powerView: scene.host.dataset.gridView || 'overview',
        state: scene.host.dataset.sceneState || 'auto',
        eventTime: scene.eventTime,
        reducedMotion: media.matches, paused,
        suppressFlash: paused || Boolean(scene.strikeSuppressed),
      });
      scene.inspection?.finishFrame();
      const firstPaint = !scene.host.classList.contains('is-ready');
      if (firstPaint) scene.host.classList.add('is-ready');
      updateStory(scene, scene.time);
      if (scene.type === 'field' && (firstPaint || scene.powerAvailable !== window.CinematicFields?.powerJourneyAvailable)) {
        scene.powerAvailable = window.CinematicFields?.powerJourneyAvailable;
        updateHeroAnnotation(scene);
      }
      updatePowerEvent(scene);
    } catch (error) {
      // Restore the original project image if decorative rendering is unavailable.
      scene.failed = true;
      scene.inspection?.setAvailable(false);
      scene.host.classList.remove('is-ready');
      updateStory(scene, scene.time);
      if (scene.type === 'field') {
        document.querySelector('.field-modes')?.setAttribute('hidden', '');
        updateHeroAnnotation(scene);
        updatePowerEvent(scene);
      }
      console.warn(`Engineering illustration unavailable: ${scene.type}`, error);
    }
  }

  function resize(scene) {
    if (!scene.host.getClientRects().length || !scene.host.clientWidth) return;
    // Canvas bitmap dimensions must never determine the element's layout height.
    // This also bounds the display if a stale or missing stylesheet is delivered.
    const hostHeight = scene.host.clientHeight;
    // The small-screen generation district uses a deeper, vertically folded
    // composition. Other cinematic and project scenes retain their own bounds.
    const maximumHeight = scene.type === 'field' ? 1000 : scene.cinematic ? 900 : 360;
    if (hostHeight < 80 || hostHeight > maximumHeight) scene.host.style.height = scene.cinematic ? '580px' : '210px';
    // Defer the first paint of below-the-fold projects until they are visible.
    // Already initialized canvases must still track their CSS size on resize.
    if (!scene.visible && !scene.width && scene.type !== 'field') return;
    const width = Math.min(2048, scene.host.clientWidth);
    const height = Math.min(maximumHeight, scene.host.clientHeight);
    if (!width || !height) return;
    const density = Math.min(window.devicePixelRatio || 1, scene.cinematic && width > 820 ? 1.5 : 2, maximumBuffer / width, maximumBuffer / height);
    const bufferWidth = Math.max(1, Math.round(width * density));
    const bufferHeight = Math.max(1, Math.round(height * density));
    if (scene.canvas.width === bufferWidth && scene.canvas.height === bufferHeight && scene.width === width && scene.height === height) return;
    scene.inspection?.reset();
    scene.width = width;
    scene.height = height;
    scene.canvas.width = bufferWidth;
    scene.canvas.height = bufferHeight;
    scene.context.setTransform(bufferWidth / width, 0, 0, bufferHeight / height, 0, 0);
    draw(scene);
  }

  function animate(now) {
    frame = 0;
    if (!motionAllowed()) return;
    // A 30 fps ceiling limits work when several project cards are visible together.
    if (now - lastFrame >= 1000 / 30) {
      const delta = lastTick ? Math.min((now - lastTick) / 1000, .08) : 0;
      lastTick = now;
      lastFrame = now - ((now - lastFrame) % (1000 / 30));
      scenes.forEach((scene) => {
        if (!scene.visible || scene.failed || !scene.host.getClientRects().length) return;
        scene.time += delta;
        // Hidden artwork, tabs, and AI modes must not accumulate an unseen event backlog.
        if (powerEventAvailable(scene) && (scene.host.dataset.sceneState || 'auto') === 'auto') scene.eventTime += delta;
        scene.pointerX += (scene.targetX - scene.pointerX) * .11;
        scene.pointerY += (scene.targetY - scene.pointerY) * .11;
        draw(scene);
      });
    }
    if (scenes.some((scene) => scene.visible && !scene.failed)) frame = requestAnimationFrame(animate);
  }

  function start() {
    if (!frame && motionAllowed() && scenes.some((scene) => scene.visible && !scene.failed)) {
      lastTick = 0;
      frame = requestAnimationFrame(animate);
    }
  }

  function stop() {
    cancelAnimationFrame(frame);
    frame = 0;
    lastTick = 0;
  }

  const intersection = 'IntersectionObserver' in window ? new IntersectionObserver((entries) => {
    entries.forEach((entry) => {
      const scene = scenes.find((item) => item.host === entry.target);
      if (scene) {
        scene.visible = entry.isIntersecting;
        if (scene.visible) resize(scene);
      }
    });
    if (scenes.some((scene) => scene.visible && !scene.failed)) start();
    else stop();
  }, { threshold: .02 }) : null;

  const resizeObserver = 'ResizeObserver' in window ? new ResizeObserver((entries) => {
    entries.forEach((entry) => {
      const scene = scenes.find((item) => item.host === entry.target);
      if (scene) resize(scene);
    });
  }) : null;

  document.querySelectorAll('.motion-scene[data-scene]').forEach((host, index) => {
    const canvas = host.querySelector('canvas');
    const renderer = Object.hasOwn(projectRenderers, host.dataset.scene)
      ? projectRenderers[host.dataset.scene]
      : renderers.find((candidate) => candidate.types.includes(host.dataset.scene));
    if (!canvas || !renderer) return;
    const context = canvas.getContext('2d');
    if (!context) return;
    // Defensive inline geometry breaks the old DPR/ResizeObserver feedback loop
    // even when the component stylesheet is unavailable or cached out of date.
    const cinematic = host.classList.contains('cinematic-scene');
    host.style.position = cinematic ? 'absolute' : 'relative';
    host.style.display = 'block';
    host.style.overflow = 'hidden';
    canvas.style.cssText = 'position:absolute;inset:0;display:block;width:100%;height:100%;pointer-events:none;';
    const scene = {
      host, canvas, context, renderer, cinematic, type: host.dataset.scene, visible: !intersection,
      width: 0, height: 0, time: 2.3 + index * .23, eventTime: 0,
      pointerX: 0, pointerY: 0, targetX: 0, targetY: 0, failed: false,
      story: host.closest('.project-story'),
    };
    scene.fallbackLabel = scene.story?.querySelector('[data-scene-phase]')?.textContent || '';
    scene.inspection = window.GridInspection?.create(host, motionAllowed, () => draw(scene), note => {
      scene.note = note;
      if (scene.type === 'field') updateHeroAnnotation(scene);
    });
    if (scene.story) scene.time = 0;
    scenes.push(scene);
    resize(scene);
    if (intersection) intersection.observe(host);
    if (resizeObserver) resizeObserver.observe(host);
    const pointerArea = cinematic ? host.parentElement : host;
    pointerArea.addEventListener('pointermove', (event) => {
      if (!motionAllowed() || !finePointer.matches || event.pointerType === 'touch') return;
      const bounds = host.getBoundingClientRect();
      scene.targetX = Math.max(-1, Math.min(1, (event.clientX - bounds.left) / bounds.width * 2 - 1));
      scene.targetY = Math.max(-1, Math.min(1, (event.clientY - bounds.top) / bounds.height * 2 - 1));
    }, { passive: true });
    pointerArea.addEventListener('pointerleave', () => { scene.targetX = 0; scene.targetY = 0; });
  });

  scenes.filter(scene => scene.story).forEach(scene => {
    const buttons = Array.from(scene.story.querySelectorAll('.scene-controls [data-scene-state]'));
    buttons.forEach(button => button.addEventListener('click', () => {
      if (scene.failed) return;
      const state = button.dataset.sceneState;
      if (state !== 'auto' && !Object.hasOwn(scene.renderer.labels, state)) return;
      scene.host.dataset.sceneState = state;
      if (state === 'auto') scene.time = 0;
      buttons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
      draw(scene);
      start();
    }));
  });

  // Mode controls alter decorative art only, not study data or project results.
  const heroScene = scenes.find((scene) => scene.type === 'field' && !scene.failed);
  const modes = document.querySelector('.field-modes');
  if (heroScene && modes) {
    const buttons = Array.from(modes.querySelectorAll('[data-field-mode]'));
    modes.hidden = false;
    buttons.forEach((button) => button.addEventListener('click', () => {
      const mode = button.dataset.fieldMode;
      if (!Object.hasOwn(modeDescriptions, mode)) return;
      heroScene.inspection?.setAvailable(false);
      heroScene.host.dataset.fieldState = mode;
      buttons.forEach((item) => item.setAttribute('aria-pressed', String(item === button)));
      // A deliberate user selection renders a still even if automatic motion is off.
      draw(heroScene);
      updateHeroAnnotation(heroScene);
      start();
    }));
  }

  viewButtons.forEach(button => button.addEventListener('click', () => {
    const view = button.dataset.powerView;
    if (!heroScene || !powerEventAvailable(heroScene) || !window.PowerJourney.views?.includes(view)) return;
    heroScene.inspection?.reset();
    heroScene.host.dataset.gridView = view;
    draw(heroScene);
    updateHeroAnnotation(heroScene);
  }));

  powerStateSelect?.addEventListener('change', () => {
    if (!heroScene || !powerEventAvailable(heroScene)) return;
    const state = powerStateSelect.value;
    if (!powerStates.includes(state)) return;
    heroScene.host.dataset.sceneState = state;
    if (state === 'auto') heroScene.eventTime = 0;
    draw(heroScene);
    if (powerAnnouncement) {
      const event = scenePowerEvent(heroScene, !motionAllowed());
      powerAnnouncement.textContent = `${event.label}. ${state === 'substation'
        ? 'Receiving substation A is isolated on both voltage sides. Receiving substation B supplies distribution and loads.'
        : 'Loads remain supplied through the available paths.'}${paused || media.matches ? ' Animation remains stopped.' : ''}`;
    }
    start();
  });

  powerReplay?.addEventListener('click', () => {
    if (!heroScene || !powerEventAvailable(heroScene) || powerReplay.disabled) return;
    const cues = window.PowerJourney.eventCues;
    if (paused || media.matches) {
      const current = scenePowerEvent(heroScene, true);
      const isolated = current.stage === 'isolated' || current.stage === 'substation';
      heroScene.eventTime = isolated ? cues.restored : cues.isolated;
      if (powerAnnouncement) powerAnnouncement.textContent = isolated
        ? 'Both transmission circuits closed. Loads remain supplied. Animation remains stopped.'
        : 'Circuit A isolated. The alternate circuit supplies distribution and loads. Animation remains stopped.';
    } else {
      heroScene.eventTime = cues.replay;
      if (powerAnnouncement) powerAnnouncement.textContent = 'Contingency sequence started. The alternate transmission circuit keeps loads supplied.';
    }
    heroScene.host.dataset.sceneState = 'auto';
    draw(heroScene);
    start();
  });

  function updatePreference() {
    stop();
    root.dataset.motion = media.matches ? 'reduced' : paused ? 'paused' : 'running';
    document.dispatchEvent(new Event('portfolio-motion-change'));
    if (toggle) {
      toggle.hidden = scenes.length === 0;
      toggle.disabled = media.matches;
      toggle.setAttribute('aria-pressed', String(paused || media.matches));
      toggle.querySelector('[data-motion-label]').textContent = media.matches ? 'Reduced motion' : paused ? 'Play animations' : 'Pause animations';
      toggle.querySelector('[aria-hidden]').textContent = paused || media.matches ? '▷' : 'Ⅱ';
    }
    // Clear an in-progress bolt immediately when motion is disabled, including
    // while a grid scene is offscreen. Stopping RAF alone would freeze the flash.
    scenes.forEach(scene => {
      // A pointer may have left the scene just before Pause was clicked,
      // while the lens is still shrinking back into the overview.
      if (scene.type !== 'field' && !scene.inspection?.active) return;
      scene.inspection?.reset();
      // Once interrupted, consume this bolt's remaining flash. Rapid toggling
      // of Pause/Play must not repeatedly reveal the same frozen bright frame.
      if ((paused || media.matches) && scenePowerEvent(scene)?.stage === 'strike') {
        scene.strikeSuppressed = true;
      }
      draw(scene);
    });
    start();
  }

  toggle?.addEventListener('click', () => {
    paused = !paused;
    try { window.localStorage.setItem(storageKey, String(paused)); } catch { /* Continue without persistence. */ }
    updatePreference();
  });
  if (typeof media.addEventListener === 'function') media.addEventListener('change', updatePreference);
  else if (typeof media.addListener === 'function') media.addListener(updatePreference);
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); else start(); });
  window.addEventListener('resize', () => scenes.forEach(resize), { passive: true });
  updatePreference();
})();
