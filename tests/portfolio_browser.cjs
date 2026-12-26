// Optional offline browser regression checks; setup is documented in docs/portfolio.md.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require(process.env.PORTFOLIO_PLAYWRIGHT_MODULE || 'playwright');

const root = path.resolve(__dirname, '..');
const realFeed = JSON.parse(fs.readFileSync(path.join(root, 'ERCOTAPI/latest_ercot_updates.json'), 'utf8'));
const sceneTypes = ['field', 'atlas', 'evidence', 'rag', 'learning', 'forecast', 'fault', 'workflow'];
const cinematicTypes = ['field', 'evidence', 'learning', 'forecast', 'fault'];
const maximumSceneHeight = type => type === 'field' ? 1000 : cinematicTypes.includes(type) ? 900 : 360;
const powerLoadLabels = ['Homes', 'Data centers', 'Crypto mining', 'Industrial', 'Commercial'];
const powerSourceLabels = ['Nuclear', 'Gas', 'Hydro', 'Wind', 'Solar', 'Battery storage'];
const powerStates = ['auto', 'base', 'open', 'redistributed', 'substation'];
const projectStories = [
  { type: 'fault', id: 'fault-story', module: 'fault-scene.js', renderer: 'FaultScene', states: ['signals', 'features', 'classified'] },
  { type: 'forecast', id: 'forecast-story', module: 'forecast-scene.js', renderer: 'ForecastScene', states: ['history', 'horizon', 'forecast'] },
];

async function waitForPaint(scene) {
  await scene.scrollIntoViewIfNeeded();
  await scene.evaluate(element => new Promise((resolve, reject) => {
    const deadline = performance.now() + 5000;
    const check = () => {
      const canvas = element.querySelector('canvas');
      if (element.classList.contains('is-ready') && canvas.width && canvas.height) {
        const pixels = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        for (let index = 3; index < pixels.length; index += 4) {
          if (pixels[index]) return resolve();
        }
      }
      if (performance.now() > deadline) return reject(new Error(`Scene ${element.dataset.scene} did not paint`));
      requestAnimationFrame(check);
    };
    check();
  }));
}

const frame = scene => scene.locator('canvas').evaluate(canvas => canvas.toDataURL());

async function checkStillDetail(scene, overview, label) {
  await scene.focus();
  await scene.press('ArrowRight');
  assert.equal(await scene.getAttribute('data-scene-focus'), label);
  const detail = await frame(scene);
  assert.ok(detail !== overview, `${label} must paint a close-up`);
  await scene.press('Shift+ArrowRight');
  const rotated = await frame(scene);
  assert.ok(rotated !== detail, `${label} must rotate on demand`);
  await scene.page().waitForTimeout(80);
  assert.ok(await frame(scene) === rotated, `${label} must respect pause`);
  await scene.press('Escape');
  assert.equal(await scene.getAttribute('data-scene-focus'), null);
  assert.ok(await frame(scene) === overview, `${label} must restore the overview`);
}

async function sceneBounds(page) {
  return page.locator('.motion-scene').evaluateAll(scenes => scenes.map(scene => {
    const box = scene.getBoundingClientRect();
    const canvas = scene.querySelector('canvas');
    const drawing = canvas.getBoundingClientRect();
    return {
      scene: scene.dataset.scene, width: box.width, height: box.height,
      canvasWidth: drawing.width, canvasHeight: drawing.height,
      backingWidth: canvas.width, backingHeight: canvas.height,
      ready: scene.classList.contains('is-ready'),
    };
  }));
}

async function assertBoundedScenes(page, label) {
  const before = await sceneBounds(page);
  await page.waitForTimeout(450);
  const after = await sceneBounds(page);
  assert.equal(before.length, after.length);
  for (let index = 0; index < after.length; index += 1) {
    const box = after[index];
    if (!box.width || !box.height) continue; // A category filter can hide a scene's card.
    const maximumHeight = maximumSceneHeight(box.scene);
    assert.ok(box.height <= maximumHeight, `${label}: ${box.scene} must remain within its ${maximumHeight}px layout limit`);
    assert.ok(Math.abs(box.height - before[index].height) <= 1, `${label}: canvas painting must not change ${box.scene} layout height`);
    assert.ok(box.canvasWidth <= box.width + 2 && box.canvasHeight <= box.height + 2, `${label}: ${box.scene} canvas must fit its scene`);
    if (!box.ready) continue; // Offscreen scenes may defer their initial allocation.
    assert.ok(box.backingWidth <= box.canvasWidth * 2 + 2, `${label}: ${box.scene} pixel width must be capped at 2x`);
    assert.ok(box.backingHeight <= box.canvasHeight * 2 + 2, `${label}: ${box.scene} pixel height must be capped at 2x`);
    assert.ok(box.backingWidth >= box.canvasWidth - 2 && box.backingHeight >= box.canvasHeight - 2, `${label}: ${box.scene} must paint at least at CSS resolution`);
  }
}

async function assertHeroLabelsClearActions(page, label, expected = 8) {
  const result = await page.locator('#heroField canvas').evaluate(canvas => {
    const drawing = canvas.getBoundingClientRect();
    const controls = ['.hero-actions', '[data-power-views]', '.field-modes'].map(selector =>
      document.querySelector(selector).getBoundingClientRect());
    const labels = (canvas.portfolioTestLabels || []).map(annotation => ({
      text: annotation.text,
      left: drawing.left + annotation.left * drawing.width / canvas.width,
      right: drawing.left + annotation.right * drawing.width / canvas.width,
      top: drawing.top + annotation.top * drawing.height / canvas.height,
      bottom: drawing.top + annotation.bottom * drawing.height / canvas.height,
    }));
    return {
      count: labels.length,
      overlapping: labels.filter((box, index) => box.left < drawing.left || box.right > drawing.right ||
        [...controls, ...labels.slice(0, index)].some(other => box.left < other.right && box.right > other.left
          && box.top < other.bottom && box.bottom > other.top)).map(box => box.text),
    };
  });
  assert.equal(result.count, expected, `${label}: inspect the actual painted grid annotations`);
  assert.deepEqual(result.overlapping, [], `${label}: keep labels clear of controls, edges and each other`);
}

async function serveLocalFiles(context, { omitMotionStyles = false, omitPowerJourney = false, omitModules = [] } = {}) {
  await context.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.hostname !== 'portfolio.test') return route.abort();
    if (omitMotionStyles && ['/portfolio-motion.css', '/portfolio-cinematic.css', '/project-stories.css'].some(file => url.pathname.endsWith(file))) return route.abort();
    if (omitPowerJourney && url.pathname.endsWith('/power-journey.js')) return route.abort();
    if (omitModules.some(file => url.pathname.endsWith(`/${file}`))) return route.abort();
    const file = path.join(root, decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname));
    return fs.existsSync(file) ? route.fulfill({ path: file }) : route.fulfill({ status: 404, body: '' });
  });
}

async function assertProjectFallback(page, label, projects = projectStories) {
  for (const project of projects) {
    const story = page.locator(`#${project.id}`);
    assert.equal(await story.locator('.scene-controls').isVisible(), false, `${label}: unavailable ${project.type} controls should remain hidden`);
    assert.equal(await story.locator('.motion-scene').evaluate(scene => scene.classList.contains('is-ready')), false, `${label}: ${project.type} must not advertise a successfully rendered scene`);
    assert.ok(await story.locator('h2, h3').first().isVisible(), `${label}: ${project.type} story heading must remain readable`);
    assert.equal(await story.locator('img.scene-fallback').isVisible(), true, `${label}: ${project.type} must preserve its actual screenshot fallback`);
    assert.ok(await story.locator('img.scene-fallback').evaluate(image => Number(getComputedStyle(image).opacity) > 0), `${label}: ${project.type} fallback must not be transparent`);
    assert.ok(await story.evaluate(element => {
      const section = element.parentElement.closest('section');
      return Array.from(section.querySelectorAll('.card-actions a[href]')).some(link => link.getClientRects().length && getComputedStyle(link).visibility !== 'hidden');
    }), `${label}: the ${project.type} project section must retain working destinations`);
  }
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.PORTFOLIO_BROWSER_EXECUTABLE || undefined,
    headless: true,
    args: ['--disable-gpu', '--no-first-run'],
  });
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  // Observe real text drawing in bitmap coordinates, including canvas density,
  // so the layout regression compares annotations with the actual DOM actions.
  await context.addInitScript(() => {
    const clearRect = CanvasRenderingContext2D.prototype.clearRect;
    const fillText = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.clearRect = function (...args) {
      if (this.canvas.closest('#heroField')) this.canvas.portfolioTestLabels = [];
      return clearRect.apply(this, args);
    };
    CanvasRenderingContext2D.prototype.fillText = function (text, x, y, ...args) {
      if (this.canvas.closest('#heroField')) {
        const metrics = this.measureText(text);
        const transform = this.getTransform();
        // Include a small margin around the ink for its dark label backing.
        const a = transform.transformPoint(new DOMPoint(x - metrics.actualBoundingBoxLeft - 7, y - metrics.actualBoundingBoxAscent - 5));
        const b = transform.transformPoint(new DOMPoint(x + metrics.actualBoundingBoxRight + 7, y + metrics.actualBoundingBoxDescent + 5));
        (this.canvas.portfolioTestLabels ||= []).push({ text, left: a.x, top: a.y, right: b.x, bottom: b.y });
      }
      return fillText.call(this, text, x, y, ...args);
    };
  });
  let feed = realFeed;
  let feedStatus = 200;
  await context.route('**/*', (route) => {
    const url = new URL(route.request().url());
    if (url.hostname !== 'portfolio.test') return route.abort();
    if (url.pathname.endsWith('latest_ercot_updates.json')) {
      return route.fulfill({ status: feedStatus, contentType: 'application/json', body: JSON.stringify(feed) });
    }
    const relative = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
    const file = path.join(root, relative);
    if (!fs.existsSync(file)) return route.fulfill({ status: 404, body: '' });
    return route.fulfill({ path: file });
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('http://portfolio.test/');
  await page.waitForFunction(() => document.querySelector('#ercotUpdatesList').getAttribute('aria-busy') === 'false');
  assert.equal(await page.locator('.hero-photo').getAttribute('src'), 'AmirinSubstation.jpeg');
  const heroScene = page.locator('.hero .motion-scene[data-scene="field"]');
  const motionToggle = page.locator('[data-motion-toggle]').first();
  const fieldModes = page.locator('[data-field-mode]');
  const powerLegend = page.locator('[data-power-legend]');
  const gridViews = page.locator('[data-power-views]');
  const gridView = view => gridViews.locator(`[data-power-view="${view}"]`);
  const powerSources = page.locator('[data-power-sources]');
  const powerReplay = page.locator('[data-power-replay]');
  const powerPhase = page.locator('[data-power-phase]');
  const powerStateSelect = page.locator('[data-power-state-select]');
  const fieldDescription = page.locator('[data-field-description]');
  assert.equal(await heroScene.count(), 1, 'The full power journey and contingencies must share one animation');
  assert.equal(await page.locator('#aelab-story, #contingencyScene, .motion-scene[data-scene="contingency"]').count(), 0, 'The removed duplicate power-grid story must not remain in the page');
  assert.equal(await page.locator('script[src*="contingency-scene.js"]').count(), 0, 'The page should not load its retired duplicate renderer');
  assert.equal(await fieldModes.count(), 3, 'The hero should expose its grid, knowledge, and learning modes');
  assert.equal(await page.locator('[data-project-card] .work-image img:visible').count(), 6, 'Selected work should show actual project screenshots');
  assert.ok(await page.locator('[data-project-card] .work-image img').evaluateAll(images => images.every(image => Number(getComputedStyle(image).opacity) > 0)), 'Project screenshots must remain visibly painted when scripts run');
  const sceneFrames = [];
  for (const type of sceneTypes) {
    const scene = page.locator(`.motion-scene[data-scene="${type}"]`).first();
    await waitForPaint(scene);
    sceneFrames.push(await frame(scene));
  }
  assert.equal(new Set(sceneFrames).size, sceneTypes.length, 'Project areas should use distinct rendered scenes');
  // The hidden fallback screenshot must not intercept drags on the canvas.
  const retrieval = page.locator('[data-scene="rag"]');
  await waitForPaint(retrieval);
  const ragBox = await retrieval.boundingBox();
  const cubeX = ragBox.x + ragBox.width * .5, cubeY = ragBox.y + ragBox.height * .6;
  await page.mouse.move(cubeX, cubeY);
  assert.equal(await retrieval.getAttribute('data-scene-focus'), 'Embeddings');
  await page.mouse.down();
  await page.mouse.move(cubeX + 40, cubeY, { steps: 4 });
  assert.equal(await retrieval.getAttribute('data-grid-dragging'), '');
  await page.mouse.up();
  await page.mouse.move(1, 1);
  assert.equal(await retrieval.getAttribute('data-scene-focus'), null);
  await waitForPaint(heroScene);
  assert.equal(await powerLegend.isVisible(), true, 'The power journey should identify its conceptual stages');
  const journeyStages = powerLegend.locator('ol > li');
  const stageLabels = (await journeyStages.allTextContents()).map(text => text.replace(/\s+/g, ' ').trim());
  assert.deepEqual(stageLabels, ['Generation + storage', 'Step-up', 'Transmission', 'Step-down substation', 'Distribution', 'Loads'], 'The power journey must distinguish storage, step-down and distribution before the load stage');
  assert.deepEqual((await powerSources.locator('span').allTextContents()).map(text => text.trim()), powerSourceLabels, 'Power mode should name all six illustrated generation and storage technologies');
  assert.equal(await powerSources.isVisible(), true);
  assert.equal(await powerReplay.isVisible(), true);
  assert.equal(await powerReplay.getAttribute('aria-controls'), 'heroField');
  assert.equal(await powerReplay.getAttribute('aria-describedby'), await powerPhase.getAttribute('id'));
  assert.ok((await powerPhase.boundingBox()).height >= 14, 'The current phase must be readable beside the controls');
  assert.equal(await powerPhase.getAttribute('aria-live'), 'off', 'Automatic event phases must not repeatedly announce themselves');
  assert.equal(await powerStateSelect.isVisible(), true, 'The grid state selector must remain available inside the hero');
  assert.equal(await powerStateSelect.getAttribute('aria-controls'), 'heroField');
  assert.equal(await powerStateSelect.getAttribute('aria-label'), 'Choose a grid operating state');
  assert.deepEqual(await powerStateSelect.locator('option').evaluateAll(options => options.map(option => option.value)), powerStates);
  assert.equal(await page.locator('.hero-grid-tools, .power-contact-panels, [data-power-contact], [data-power-state]').count(), 0, 'The extra control band and separate breaker diagrams must be removed');
  const powerDescription = await fieldDescription.textContent();
  for (const label of powerLoadLabels) {
    assert.ok(powerDescription.includes(label), `Power mode should identify the ${label.toLowerCase()} load type`);
  }
  assert.doesNotMatch(await page.locator('.hero').textContent(), /\b(?:simulation|electrons?|trajector(?:y|ies))\b/i, 'Engineering caveats belong in the documentation, not the hero caption');
  const movingFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.notEqual(
    await frame(heroScene), movingFrame,
    'The hero scene should animate when motion is allowed',
  );
  assert.equal(await page.locator('html').getAttribute('data-motion'), 'running');
  // CSS pixels relative to the 1280px scene, independent of its scroll offset.
  const plant = { x: 128, y: 560 };
  await heroScene.hover({ position: plant });
  await page.locator('#heroField[data-grid-focus*="Nuclear" i]').waitFor({ timeout: 3000 });
  // Follow the leader into the enlarged copy, passing over other equipment.
  await page.waitForFunction(() => document.querySelector('#heroField canvas').portfolioTestLabels
    .some(label => label.text === 'Nuclear plant' && label.left > 265));
  const gridBox = await heroScene.boundingBox();
  await page.mouse.move(gridBox.x + 340, gridBox.y + 567, { steps: 12 });
  assert.equal(await heroScene.getAttribute('data-grid-focus'), 'Nuclear plant');
  await page.mouse.down();
  await page.mouse.move(gridBox.x + 430, gridBox.y + 567, { steps: 5 });
  assert.equal(await heroScene.getAttribute('data-grid-dragging'), '');
  await page.mouse.up();
  assert.equal(await heroScene.getAttribute('data-grid-dragging'), null);
  assert.equal(await heroScene.getAttribute('data-grid-focus'), 'Nuclear plant');
  await heroScene.hover({ position: { x: 578, y: 580 } });
  await page.locator('#heroField[data-grid-focus*="tower" i]').waitFor({ timeout: 3000 });
  await heroScene.hover({ position: { x: 20, y: 460 } });
  await page.locator('#heroField[data-grid-focus]').waitFor({ state: 'hidden', timeout: 3000 });
  assert.equal(await powerStateSelect.inputValue(), 'auto', 'Inspecting equipment must leave the sequence selected');
  await page.evaluate(() => {
    const actual = window.PowerJourney;
    window.portfolioTestEventTimes = [];
    window.PowerJourney = Object.freeze({ ...actual, draw(ctx, options) {
      actual.draw(ctx, options);
      window.portfolioTestEventTime = options.eventTime;
      window.portfolioTestEventTimes.push(options.eventTime);
    } });
  });
  await powerReplay.click();
  assert.equal(await powerStateSelect.inputValue(), 'auto', 'Replay must return the compact selector to Sequence');
  await page.waitForFunction(() => document.querySelector('[data-power-replay]').disabled);
  assert.ok(await page.evaluate(() => window.portfolioTestEventTimes.includes(window.PowerJourney.eventCues.replay)), 'Replay must restart the dedicated event clock at its cue');
  assert.match(await powerReplay.locator('[data-power-replay-label]').textContent(), /Replay contingency/i);
  const replayAnnouncement = await page.locator('[data-power-announcement]').textContent();
  assert.ok(replayAnnouncement.trim(), 'A deliberate replay should receive an accessible confirmation');
  await page.waitForTimeout(100);
  assert.equal(await page.locator('[data-power-announcement]').textContent(), replayAnnouncement, 'Automatic event phases must not rewrite the manual-action announcement');
  await motionToggle.click();
  assert.equal(await motionToggle.getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('.carousel-playback:visible').count(), 0, 'Global pause disables gallery playback');
  assert.match(await motionToggle.textContent(), /Play animations/i);
  assert.equal(await page.locator('html').getAttribute('data-motion'), 'paused');
  await waitForPaint(heroScene);
  await page.waitForTimeout(150);
  const manuallyPausedFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.equal(await frame(heroScene), manuallyPausedFrame, 'The global pause button should stop animation');
  assert.equal(await powerReplay.isDisabled(), false, 'Paused users should be able to inspect static circuit-isolation states');
  // The pause may land partway through tripping. Normalize to a closed circuit before
  // checking the two deliberate static states, independently of wall-clock load.
  if (/Reset circuit/i.test(await powerReplay.locator('[data-power-replay-label]').textContent())) await powerReplay.click();
  assert.match(await powerReplay.locator('[data-power-replay-label]').textContent(), /Open circuit/i);
  const pausedPoweredFrame = await frame(heroScene);
  await powerReplay.click();
  const isolatedLabel = await page.evaluate(() => window.PowerJourney.getEventState({ time: window.PowerJourney.eventCues.isolated }).label);
  assert.equal(await page.evaluate(() => window.portfolioTestEventTime), 10);
  assert.equal((await powerPhase.textContent()).trim(), isolatedLabel);
  assert.match(await powerReplay.locator('[data-power-replay-label]').textContent(), /Reset circuit/i);
  const pausedIsolatedFrame = await frame(heroScene);
  assert.notEqual(pausedIsolatedFrame, pausedPoweredFrame, 'Open circuit should visibly change the static power illustration');
  await page.waitForTimeout(150);
  assert.equal(await frame(heroScene), pausedIsolatedFrame, 'A circuit-isolation inspection must not restart paused motion');
  assert.equal(await page.locator('html').getAttribute('data-motion'), 'paused');
  await powerReplay.click();
  const restoredLabel = await page.evaluate(() => window.PowerJourney.getEventState({ time: window.PowerJourney.eventCues.restored }).label);
  assert.equal(await page.evaluate(() => window.portfolioTestEventTime), 19);
  assert.equal((await powerPhase.textContent()).trim(), restoredLabel);
  assert.match(await powerReplay.locator('[data-power-replay-label]').textContent(), /Open circuit/i);
  const pausedRestoredFrame = await frame(heroScene);
  assert.notEqual(pausedRestoredFrame, pausedIsolatedFrame, 'Reset circuit should visibly close the isolated circuit');
  await page.waitForTimeout(150);
  assert.equal(await frame(heroScene), pausedRestoredFrame);
  const inspectionFrames = [];
  for (const state of powerStates.slice(1)) {
    await powerStateSelect.selectOption(state);
    assert.equal(await powerStateSelect.inputValue(), state);
    assert.equal(await heroScene.getAttribute('data-scene-state'), state);
    const selectedFrame = await frame(heroScene);
    inspectionFrames.push(selectedFrame);
    await page.waitForTimeout(150);
    assert.equal(await frame(heroScene), selectedFrame, `Inspecting ${state} must preserve global pause`);
    assert.equal(await page.locator('html').getAttribute('data-motion'), 'paused');
  }
  assert.equal(new Set(inspectionFrames).size, inspectionFrames.length, 'Base, line opening, redistribution and substation isolation must change the grid artwork itself');
  const heldTime = await page.evaluate(() => window.portfolioTestEventTime);
  for (const [view, firstPart, note] of [['substation', 'A-frame', /braced steel/i], ['corridor', 'Right-of-way (ROW)', /teal arrow/i]]) {
    await gridView(view).press('Enter');
    assert.equal(await gridView(view).getAttribute('aria-pressed'), 'true');
    assert.equal(await gridViews.locator('[aria-pressed="true"]').count(), 1);
    assert.equal(await powerLegend.isVisible(), false);
    assert.equal(await powerStateSelect.inputValue(), 'substation');
    const before = await frame(heroScene);
    assert.ok(before !== inspectionFrames.at(-1), 'A change of view must redraw the equipment');
    await heroScene.press('ArrowRight');
    assert.equal(await heroScene.getAttribute('data-grid-focus'), firstPart);
    assert.match(await fieldDescription.textContent(), note);
    assert.ok(before !== await frame(heroScene));
    await heroScene.press('Escape');
    assert.ok(before === await frame(heroScene), 'Dismissal must restore the paused detail view');
    assert.equal(await page.evaluate(() => window.portfolioTestEventTime), heldTime);
  }
  await gridView('overview').click();
  assert.equal(await fieldDescription.textContent(), powerDescription);
  assert.ok(await frame(heroScene) === inspectionFrames.at(-1), 'Returning to the overview must preserve the outage and camera');
  await powerStateSelect.focus();
  assert.equal(await powerStateSelect.evaluate(element => element === document.activeElement && element.tagName === 'SELECT'), true);
  // Native type-ahead avoids platform-specific popup navigation in headless Chrome.
  await page.keyboard.press('s');
  await page.keyboard.press('Tab');
  assert.equal(await powerStateSelect.inputValue(), 'auto', 'The native state selector must support keyboard selection');
  assert.equal(await heroScene.getAttribute('data-scene-state'), 'auto');
  const modeFrames = [manuallyPausedFrame];
  for (const [mode, key] of [['knowledge', 'Enter'], ['learning', 'Space']]) {
    const button = page.locator(`[data-field-mode="${mode}"]`);
    assert.equal(await button.getAttribute('aria-controls'), 'heroField');
    await button.focus();
    await page.keyboard.press(key);
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.locator('[data-field-mode][aria-pressed="true"]').count(), 1, 'Exactly one hero mode should be selected');
    assert.equal(await heroScene.getAttribute('data-field-state'), mode);
    assert.equal(await powerLegend.isVisible(), false, 'Power-stage labels must be hidden in AI modes');
    assert.equal(await gridViews.isVisible(), false);
    assert.equal(await powerSources.isVisible(), false, 'Generation/storage labels must be hidden in AI modes');
    assert.equal(await powerReplay.isVisible(), false, 'Power-event controls must be hidden in AI modes');
    assert.equal(await powerStateSelect.isVisible(), false, 'The compact grid state selector must hide in AI modes');
    assert.equal(await page.locator('[data-field-label]').isVisible(), true, 'AI modes should retain their general illustration label');
    const modeLink = page.locator('[data-field-label] a:visible');
    assert.equal(await modeLink.count(), 1);
    assert.equal(await modeLink.getAttribute('href'), mode === 'knowledge' ? '#ai-rag' : 'gnn-study.html');
    assert.notEqual(await fieldDescription.textContent(), powerDescription, 'AI modes must replace the power-load caption with their own description');
    await page.waitForTimeout(150);
    const selectedFrame = await frame(heroScene);
    assert.notEqual(selectedFrame, modeFrames.at(-1), 'Selecting a mode should redraw even while automatic motion is paused');
    await heroScene.click({ position: { x: 12, y: 465 } });
    assert.equal(await heroScene.getAttribute('data-grid-focus'), null, 'AI illustrations must not expose grid equipment');
    await page.waitForTimeout(150);
    assert.equal(await frame(heroScene), selectedFrame, 'Mode selection must not resume paused animation');
    await checkStillDetail(heroScene, selectedFrame, mode === 'knowledge' ? 'Source passages' : 'Input features');
    modeFrames.push(selectedFrame);
  }
  assert.equal(new Set(modeFrames).size, 3, 'Grid, knowledge, and learning must produce distinct hero views');
  await page.locator('[data-field-mode="grid"]').click();
  assert.equal(await heroScene.getAttribute('data-field-state'), 'grid');
  assert.equal(await powerLegend.isVisible(), true);
  assert.equal(await powerSources.isVisible(), true);
  assert.equal(await powerReplay.isVisible(), true);
  assert.equal(await powerStateSelect.isVisible(), true);
  assert.equal(await fieldDescription.textContent(), powerDescription, 'Returning to power mode should restore all load labels');
  const firstDetails = {
    atlas: 'Atlas site 1', evidence: 'Source passages', rag: 'Source documents', learning: 'Input features',
    forecast: 'Historical patterns', fault: 'Signal window', workflow: 'Market data',
  };
  for (const type of sceneTypes) {
    const scene = page.locator(`.motion-scene[data-scene="${type}"]`).first();
    await waitForPaint(scene);
    const pausedFrame = await frame(scene);
    await page.waitForTimeout(150);
    assert.equal(await frame(scene), pausedFrame, `Global pause must apply to the ${type} renderer`);
    if (type !== 'field') await checkStillDetail(scene, pausedFrame, firstDetails[type]);
  }
  for (const project of projectStories) {
    const story = page.locator(`#${project.id}`);
    const scene = story.locator(`.motion-scene[data-scene="${project.type}"]`);
    await waitForPaint(scene);
    const controls = story.locator('.scene-controls');
    const phase = story.locator('[data-scene-phase]');
    assert.equal(await controls.isVisible(), true, `${project.type}: painted stories should enable their controls`);
    assert.equal(await controls.locator('button[data-scene-state]').count(), 4, `${project.type}: each story needs Auto and three manual stages`);
    assert.equal(await phase.getAttribute('aria-live'), 'off', 'Automatic visual phases must not repeatedly interrupt assistive technology');
    const selectedFrames = [];
    for (const [index, state] of project.states.entries()) {
      const button = controls.locator(`button[data-scene-state="${state}"]`);
      assert.equal(await button.getAttribute('aria-controls'), await scene.getAttribute('id'));
      await button.focus();
      await page.keyboard.press(index % 2 ? 'Space' : 'Enter');
      assert.equal(await button.getAttribute('aria-pressed'), 'true', `${project.type}: keyboard selection should set ${state}`);
      assert.equal(await controls.locator('[aria-pressed="true"]').count(), 1, `${project.type}: exactly one state should be selected`);
      assert.equal(await scene.getAttribute('data-scene-state'), state);
      const expectedLabel = await page.evaluate(({ renderer, state }) => window[renderer].labels[state], { renderer: project.renderer, state });
      assert.equal((await phase.textContent()).trim(), expectedLabel, `${project.type}: the phase label must describe the selected stage`);
      await page.waitForTimeout(100);
      const selectedFrame = await frame(scene);
      await page.waitForTimeout(150);
      assert.equal(await frame(scene), selectedFrame, `${project.type}: choosing ${state} must not resume paused animation`);
      assert.equal(await page.locator('html').getAttribute('data-motion'), 'paused');
      selectedFrames.push(selectedFrame);
    }
    assert.equal(new Set(selectedFrames).size, project.states.length, `${project.type}: manual stages need visibly distinct artwork`);
    const autoButton = controls.locator('button[data-scene-state="auto"]');
    await autoButton.focus();
    await page.keyboard.press('Enter');
    assert.equal(await scene.getAttribute('data-scene-state'), 'auto');
    assert.equal(await autoButton.getAttribute('aria-pressed'), 'true');
    const autoPausedFrame = await frame(scene);
    await page.waitForTimeout(150);
    assert.equal(await frame(scene), autoPausedFrame, `${project.type}: selecting Auto must preserve the global pause`);
  }
  await motionToggle.click();
  assert.equal(await motionToggle.getAttribute('aria-pressed'), 'false');
  assert.match(await motionToggle.textContent(), /Pause animations/i);
  await waitForPaint(heroScene);
  const resumedFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.notEqual(await frame(heroScene), resumedFrame, 'Play should resume animation');
  for (const project of projectStories) {
    const scene = page.locator(`#${project.id} .motion-scene`);
    await waitForPaint(scene);
    const playingFrame = await frame(scene);
    await page.waitForTimeout(250);
    assert.notEqual(await frame(scene), playingFrame, `${project.type}: Auto should animate after the global control resumes motion`);
    await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
    await page.waitForTimeout(150);
    const outsideFrame = await frame(scene);
    await page.waitForTimeout(150);
    assert.equal(await frame(scene), outsideFrame, `${project.type}: project artwork should stop advancing offscreen`);
  }
  await waitForPaint(heroScene);
  // Exercise the visibility-change handler without relying on the window
  // manager to background a headless browser tab.
  await page.evaluate(() => {
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await page.waitForTimeout(150);
  const hiddenFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.equal(await frame(heroScene), hiddenFrame, 'The visibility handler should suspend rendering in a hidden tab');
  await page.evaluate(() => {
    delete document.hidden;
    delete document.visibilityState;
    document.dispatchEvent(new Event('visibilitychange'));
  });
  const visibleAgainFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.notEqual(await frame(heroScene), visibleAgainFrame, 'The visibility handler should restart rendering for a visible tab');
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(300);
  const offscreenFrame = await frame(heroScene);
  await page.waitForTimeout(250);
  assert.equal(
    await frame(heroScene), offscreenFrame,
    'A scene should stop rendering when it is off screen',
  );
  await assertBoundedScenes(page, 'Desktop 1x');
  await page.evaluate(() => window.scrollTo(0, 0));

  const education = page.locator('#education');
  const educationCards = education.locator('article.experience-card');
  assert.equal(await education.getAttribute('aria-labelledby'), 'educationTitle');
  assert.equal(await educationCards.count(), 3, 'The restored education timeline should include all three institutions');
  const expectedEducation = [
    [/M\.S\. in Artificial Intelligence/, /University of Texas at Austin.*Aug 2024.*Dec 2026/],
    [/M\.Eng\. in Electrical.*Computer Engineering/, /Lamar University.*Jan 2019.*May 2020/],
    [/B\.S\. in Electrical.*Computer Engineering/, /Shahid Beheshti University.*Oct 2012.*Jul 2017/],
  ];
  for (const [index, [degree, institutionAndDates]] of expectedEducation.entries()) {
    assert.match(await educationCards.nth(index).locator('h3').textContent(), degree);
    assert.match(await educationCards.nth(index).locator('.meta').textContent(), institutionAndDates);
  }
  assert.equal(await page.locator('#credentials .study-status').textContent(), 'Completed December 2026');
  for (const section of ['.hero-downloads', '#credentials', '#contact']) {
    for (const [label, file] of [['Electrical engineering', 'Amir_EE_CV.pdf'], ['AI engineering', 'Amir_EE_AI.pdf']]) {
      const link = page.locator(section).locator('a[download]').filter({ hasText: new RegExp(label, 'i') });
      assert.equal(await link.getAttribute('download'), file);
      assert.equal(new URL(await link.getAttribute('href'), page.url()).pathname, '/' + file);
    }
  }
  const educationLink = page.locator('a[href="#education"]').first();
  await educationLink.focus();
  await page.keyboard.press('Enter');
  await page.waitForFunction(() => location.hash === '#education' && document.getElementById('educationTitle').getBoundingClientRect().top < innerHeight);
  assert.equal(await education.locator('h2').isVisible(), true, 'The education section must be reachable through its native anchor');

  const visibleCards = () => page.locator('[data-project-card]:not([hidden])').count();
  assert.equal(await visibleCards(), 6);
  const originalCardMediaHeights = await page.locator('[data-project-card] .work-image').evaluateAll(images => images.map(image => image.clientHeight));
  assert.equal(await page.locator('[data-project-tools][hidden]').count(), 0);
  await page.locator('[data-project-filter="engineering"]').click();
  assert.equal(await visibleCards(), 3);
  await page.locator('#searchInput').fill('GNN');
  assert.equal(await visibleCards(), 1);
  assert.equal(await page.locator('[data-project-card]:not([hidden]) .work-link').getAttribute('href'), 'gnn-study.html');
  await page.locator('#searchInput').fill('document retrieval');
  assert.equal(await visibleCards(), 0);
  assert.equal(await page.locator('#projectEmpty').isVisible(), true);
  await page.locator('#clearSearch').click();
  assert.equal(await visibleCards(), 6);
  assert.equal(await page.locator('#searchInput').inputValue(), '');
  assert.equal(await page.locator('[data-project-filter="all"]').getAttribute('aria-pressed'), 'true');
  assert.equal(await page.locator('#projectEmpty').isVisible(), false);
  await page.locator('#searchInput').fill('  GNN voltage  ');
  assert.equal(await visibleCards(), 1);
  assert.match(await page.locator('[data-project-card]:not([hidden])').textContent(), /Power Grid GNN/);
  await page.locator('#searchInput').fill('');
  await page.waitForTimeout(150);
  assert.deepEqual(
    await page.locator('[data-project-card] .work-image').evaluateAll(images => images.map(image => image.clientHeight)),
    originalCardMediaHeights,
    'Filtering and restoring hidden cards must preserve their project-image layout',
  );
  const scrollPositions = await page.evaluate(() => {
    window.scrollTo(0, 1000);
    const before = window.scrollY;
    const input = document.getElementById('searchInput');
    input.value = 'ERCOT';
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return [before, window.scrollY];
  });
  assert.equal(scrollPositions[0], scrollPositions[1], 'Searching should not force page scrolling');

  const carousel = page.locator('[data-carousel]').first();
  const playback = carousel.locator('.carousel-playback');
  assert.equal(await page.getByRole('button', { name: 'Pause slideshow' }).count(), 6);
  const playbackBox = await playback.boundingBox();
  assert.ok(playbackBox.width >= 44 && playbackBox.height >= 44);
  const slides = carousel.locator('.carousel-slide');
  const slideCount = await slides.count();
  assert.equal(await slides.evaluateAll((elements) => elements.filter((element) => !element.inert).length), 1);
  assert.equal(await page.locator('[data-carousel] .image-zoom').count(), 6);
  const zoom = carousel.locator('.image-zoom');
  await zoom.scrollIntoViewIfNeeded();
  await zoom.click();
  assert.equal(await zoom.getAttribute('aria-pressed'), 'true');
  const target = carousel.locator('.image-target');
  const beforePan = await target.boundingBox();
  await zoom.press('ArrowRight');
  assert.ok((await target.boundingBox()).x > beforePan.x, 'Arrow keys pan the magnified view');
  assert.equal(await slides.first().getAttribute('aria-hidden'), 'false', 'Panning should leave the slide unchanged');
  await zoom.press('Escape');
  assert.equal(await carousel.locator('.image-lens').count(), 0);
  await zoom.click();
  await carousel.locator('[data-next]').click();
  assert.equal(await zoom.getAttribute('aria-pressed'), 'false');
  assert.equal(await carousel.locator('.image-lens').count(), 0);
  assert.equal(await carousel.locator('.carousel-status').textContent(), `Slide 2 of ${slideCount}`);
  assert.equal(await slides.nth(0).getAttribute('aria-hidden'), 'true');
  assert.equal(await slides.nth(1).getAttribute('aria-hidden'), 'false');
  await carousel.focus();
  await page.keyboard.press('ArrowLeft');
  assert.equal(await carousel.locator('.carousel-status').textContent(), `Slide 1 of ${slideCount}`);
  await carousel.locator('[data-prev]').click();
  assert.equal(await carousel.locator('.carousel-status').textContent(), `Slide ${slideCount} of ${slideCount}`);
  await playback.click();
  assert.equal(await playback.getAttribute('aria-label'), 'Play slideshow');
  await carousel.locator('.carousel-dot').nth(0).click();
  await page.mouse.move(0, 0);
  await page.waitForTimeout(5500);
  assert.equal(await carousel.locator('.carousel-status').textContent(), `Slide 1 of ${slideCount}`, 'Manual navigation must preserve an explicit pause');
  await playback.click();
  await carousel.locator('.carousel-dot:nth-child(2)[aria-current="true"]').waitFor({ timeout: 8000 });
  assert.equal(await carousel.locator('.carousel-status').getAttribute('aria-live'), 'off', 'Automatic changes should be silent');
  assert.equal(await slides.nth(1).evaluate(slide => slide.inert), false);

  const galleries = page.locator('[data-screenshot-gallery]');
  assert.equal(await galleries.count(), 4);
  for (const gallery of await galleries.all()) {
    const picker = gallery.locator('.screenshot-picker select');
    const images = gallery.locator('.carousel-slide img');
    const lastIndex = await images.count() - 1;
    assert.equal(await picker.locator('option').count(), lastIndex + 1);
    await picker.selectOption({ index: lastIndex });
    assert.equal(await gallery.locator('.carousel-track').evaluate(track => getComputedStyle(track).transitionDuration), '0s');
    assert.equal(await gallery.locator('.carousel-slide').nth(lastIndex).getAttribute('aria-hidden'), 'false');
    const original = gallery.locator('.screenshot-picker a');
    assert.equal(await original.evaluate(link => link.href), await images.last().evaluate(image => image.src));
    await gallery.locator('[data-next]').click();
    assert.equal(await picker.evaluate(select => select.selectedIndex), 0);
    assert.equal(await original.evaluate(link => link.href), await images.first().evaluate(image => image.src));
  }
  const lastGallery = galleries.last();
  const lastPicker = lastGallery.locator('select');
  const lastImages = lastGallery.locator('.carousel-slide img');
  await lastPicker.selectOption({ index: await lastImages.count() - 1 });
  assert.equal(await lastGallery.locator('.carousel-status').getAttribute('aria-live'), 'polite');
  await lastGallery.locator('.carousel-slide:first-child[aria-hidden="false"]').waitFor({ timeout: 8000 });
  assert.equal(await lastPicker.evaluate(select => select.selectedIndex), 0, 'Autoplay should wrap from the chosen screenshot');
  assert.equal(await lastGallery.locator('.screenshot-picker a').evaluate(link => link.href), await lastImages.first().evaluate(image => image.src));
  assert.equal(await carousel.locator('.carousel-status').textContent(), `Slide 2 of ${slideCount}`, 'Offscreen galleries must stay on their current slide');

  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#menuToggle').click();
  assert.equal(await page.locator('#menuToggle').getAttribute('aria-expanded'), 'true');
  assert.equal(await page.locator('#navLinks').isVisible(), true);
  assert.equal(await page.locator('#menuToggle').getAttribute('aria-label'), 'Close navigation');
  await page.keyboard.press('Escape');
  assert.equal(await page.locator('#menuToggle').getAttribute('aria-expanded'), 'false');
  await page.locator('#menuToggle').click();
  const menuBounds = await page.locator('#navLinks').boundingBox();
  await page.mouse.click(380, menuBounds.y + menuBounds.height + 30);
  assert.equal(await page.locator('#menuToggle').getAttribute('aria-expanded'), 'false');

  await page.locator('[data-copy-email]').click();
  await page.waitForFunction(() => document.getElementById('copyEmailStatus').textContent.includes('Copy is unavailable'));
  assert.match(await page.locator('#copyEmailStatus').textContent(), /Select and copy: contact@amirexirpe.com/);
  const expectedDocuments = Math.min(12, realFeed.items.length);
  assert.equal(await page.locator('#ercotUpdatesList > li').count(), expectedDocuments);
  const generationDate = new Date(realFeed.generated_at);
  const expectedSnapshot = Number.isNaN(generationDate.getTime())
    ? 'Snapshot generation date unavailable.'
    : `Snapshot generated ${generationDate.toLocaleDateString('en-US', {
      year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC',
    })} (UTC).`;
  assert.ok((await page.locator('#ercotUpdatesStatus').textContent()).startsWith(expectedSnapshot));
  assert.equal(await page.locator('#ercotUpdatesList .update-effectiveness').count(), expectedDocuments);

  feed = { generated_at: 'bad-date', items: [{ title: '<img src=x onerror=alert(1)>', url: 'javascript:alert(1)', status: 'Pending', effectiveness_note: 'Pending proposal.' }] };
  await page.reload();
  await page.waitForFunction(() => document.querySelector('#ercotUpdatesList').getAttribute('aria-busy') === 'false');
  assert.equal(await page.locator('#ercotUpdatesList a').count(), 0);
  assert.equal(await page.locator('#ercotUpdatesList img').count(), 0);
  assert.match(await page.locator('#ercotUpdatesStatus').textContent(), /generation date unavailable/);
  assert.match(await page.locator('#ercotUpdatesList strong').textContent(), /<img src=x/);
  assert.match(await page.locator('#ercotUpdatesList .update-meta').textContent(), /Status: Pending/);
  assert.equal(await page.locator('#ercotUpdatesList .update-effectiveness').textContent(), 'Pending proposal.');

  feed = { generated_at: '2026-01-01', items: [null] };
  await page.reload();
  await page.waitForFunction(() => document.querySelector('#ercotUpdatesList').getAttribute('aria-busy') === 'false');
  assert.match(await page.locator('#ercotUpdatesStatus').textContent(), /could not be loaded/);
  assert.equal(await page.locator('#ercotUpdatesList > li').count(), 0);

  feed = realFeed;
  feedStatus = 503;
  await page.reload();
  await page.waitForFunction(() => document.querySelector('#ercotUpdatesList').getAttribute('aria-busy') === 'false');
  assert.match(await page.locator('#ercotUpdatesStatus').textContent(), /could not be loaded/);
  assert.equal(errors.length, 0, errors.join('\n'));
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true, 'Mobile page must not overflow horizontally');
  // Layout regressions: presentation changes must preserve filtering,
  // readable mobile inputs, usable targets, and the no-JavaScript fallback.
  await page.emulateMedia({ reducedMotion: 'reduce' });
  let reducedPowerJourneyFrame;
  const layoutViewports = [
    { width: 1920, height: 1080 }, { width: 1624, height: 900 },
    { width: 1440, height: 900 }, { width: 1440, height: 800 },
    ...[1101, 1024, 821, 820, 768, 700, 641, 640, 481, 480, 390, 381, 360, 320].map(width => ({ width, height: 900 })),
  ];
  for (const { width, height } of layoutViewports) {
    const viewportLabel = `${width}×${height}px`;
    await page.setViewportSize({ width, height });
    await page.reload();
    await page.waitForFunction(() => document.documentElement.classList.contains('js'));
    assert.equal(await visibleCards(), 6);
    const assistant = page.getByRole('link', { name: 'Ask Amir AI (opens in a new tab)' });
    assert.equal(await assistant.count(), 1);
    const contactAssistant = page.getByRole('link', { name: "Ask Amir's AI Assistant" });
    assert.equal(await assistant.getAttribute('href'), await contactAssistant.getAttribute('href'));
    assert.equal(await assistant.getAttribute('target'), '_blank');
    assert.ok(await assistant.evaluate(link => {
      const rect = link.getBoundingClientRect();
      return getComputedStyle(link).position === 'fixed' && rect.width >= 44 && rect.height >= 44
        && innerWidth - rect.right >= 0 && innerWidth - rect.right <= 32
        && innerHeight - rect.bottom >= 0 && innerHeight - rect.bottom <= 32
        && link.contains(document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2));
    }), `${viewportLabel}: Ask Amir AI must be clickable in the bottom-right corner`);
    const emailAddress = 'contact@amirexirpe.com';
    const contactEmail = page.locator('#contact a').first();
    assert.equal(await contactEmail.innerText(), emailAddress);
    assert.equal(await contactEmail.getAttribute('href'), 'mailto:' + emailAddress);
    const emailBox = await contactEmail.boundingBox();
    assert.ok(emailBox && emailBox.width > 0 && emailBox.x >= 0 && emailBox.x + emailBox.width <= width,
      `Primary email should be visible within the contact section at ${viewportLabel}`);
    if (width === 1440 && height === 900) {
      await waitForPaint(heroScene);
      assert.equal(await page.locator('html').getAttribute('data-motion'), 'reduced');
      assert.equal(await page.locator('.carousel-playback:visible').count(), 0, 'Reduced motion keeps galleries manual');
      assert.equal(await motionToggle.isDisabled(), true, 'The system reduced-motion preference must take priority');
      const staticFrame = await frame(heroScene);
      reducedPowerJourneyFrame = staticFrame;
      await page.waitForTimeout(250);
      assert.equal(
        await frame(heroScene), staticFrame,
        'Reduced motion should retain a static painted scene',
      );
      await heroScene.click({ position: { x: 143, y: 549 } });
      assert.match(await heroScene.getAttribute('data-grid-focus'), /nuclear/i);
      const stillPlant = await frame(heroScene);
      assert.ok(stillPlant !== staticFrame, 'A deliberate click should paint a close-up even with reduced motion');
      await page.keyboard.press('Shift+ArrowRight');
      assert.equal(await heroScene.getAttribute('data-grid-focus'), 'Nuclear plant');
      const rotatedPlant = await frame(heroScene);
      assert.ok(rotatedPlant !== stillPlant, 'Keyboard rotation should change the view of the same equipment');
      await page.waitForTimeout(150);
      assert.ok(await frame(heroScene) === rotatedPlant, 'Manual rotation must respect reduced motion');
      await page.keyboard.press('Escape');
      assert.equal(await heroScene.getAttribute('data-grid-focus'), null);
      assert.ok(await frame(heroScene) === staticFrame, 'Escape must restore the exact still grid');
      await heroScene.focus();
      await page.keyboard.press('ArrowRight');
      assert.match(await heroScene.getAttribute('data-grid-focus'), /nuclear/i);
      await page.keyboard.press('ArrowRight');
      assert.match(await heroScene.getAttribute('data-grid-focus'), /gas/i);
      await page.keyboard.press('Escape');
      assert.equal(await page.locator('html').getAttribute('data-motion'), 'reduced');
      assert.equal(await powerReplay.isDisabled(), false, 'Reduced motion should still allow static circuit-isolation inspection');
      await powerReplay.click();
      assert.equal((await powerPhase.textContent()).trim(), isolatedLabel);
      const reducedIsolatedFrame = await frame(heroScene);
      assert.notEqual(reducedIsolatedFrame, staticFrame);
      await page.waitForTimeout(150);
      assert.equal(await frame(heroScene), reducedIsolatedFrame, 'Reduced-motion circuit-isolation selection must remain still');
      assert.equal(await page.locator('html').getAttribute('data-motion'), 'reduced');
      await powerReplay.click();
      assert.equal((await powerPhase.textContent()).trim(), restoredLabel);
      assert.notEqual(await frame(heroScene), reducedIsolatedFrame);
      for (const state of ['base', 'substation', 'open']) {
        await powerStateSelect.selectOption(state);
        assert.equal(await heroScene.getAttribute('data-scene-state'), state, 'Reduced motion must permit deliberate grid contingency selection');
        const selectedFrame = await frame(heroScene);
        await page.waitForTimeout(150);
        assert.equal(await frame(heroScene), selectedFrame, `${state}: reduced-motion grid inspection must remain still`);
        assert.equal(await page.locator('html').getAttribute('data-motion'), 'reduced');
      }
      await powerStateSelect.selectOption('auto');
      for (const type of sceneTypes) {
        const scene = page.locator(`.motion-scene[data-scene="${type}"]`).first();
        await waitForPaint(scene);
        const reducedFrame = await frame(scene);
        await page.waitForTimeout(150);
        assert.equal(await frame(scene), reducedFrame, `Reduced motion must apply to the ${type} renderer`);
      }
      for (const project of projectStories) {
        const story = page.locator(`#${project.id}`);
        const scene = story.locator('.motion-scene');
        await waitForPaint(scene);
        const initialFrame = await frame(scene);
        const lastState = project.states.at(-1);
        await story.locator(`.scene-controls button[data-scene-state="${lastState}"]`).click();
        assert.equal(await scene.getAttribute('data-scene-state'), lastState, 'Reduced motion must still permit deliberate state changes');
        const selectedFrame = await frame(scene);
        assert.notEqual(selectedFrame, initialFrame, `${project.type}: reduced-motion state selection should redraw`);
        await page.waitForTimeout(150);
        assert.equal(await frame(scene), selectedFrame, `${project.type}: state selection must retain reduced-motion stillness`);
        await story.locator('.scene-controls button[data-scene-state="auto"]').click();
      }
    }
    await assertBoundedScenes(page, `${viewportLabel} 1x`);
    await waitForPaint(heroScene);
    for (const state of powerStates.slice(1)) {
      await powerStateSelect.selectOption(state);
      await assertHeroLabelsClearActions(page, `${viewportLabel}/${state}`);
    }
    for (const [view, count] of [['substation', 8], ['corridor', 5], ['overview', 8]]) {
      const box = await gridView(view).boundingBox();
      assert.ok(box && box.height >= 44 && box.x >= 0 && box.x + box.width <= width + 1);
      await gridView(view).click();
      await assertHeroLabelsClearActions(page, `${viewportLabel}/${view}`, count);
    }
    await powerStateSelect.selectOption('auto');
    const educationBounds = await educationCards.evaluateAll(cards => cards.map(card => {
      const { left, right, height } = card.getBoundingClientRect();
      return { left, right, height };
    }));
    assert.equal(educationBounds.length, 3);
    assert.ok(educationBounds.every(box => box.left >= 0 && box.right <= width + 1 && box.height > 0), `${viewportLabel}: all education entries must remain readable within the viewport`);
    const legendBounds = await powerLegend.boundingBox();
    assert.ok(legendBounds && legendBounds.x >= 0 && legendBounds.x + legendBounds.width <= width + 1, `${viewportLabel}: power journey labels must remain inside the viewport`);
    const sourceBounds = await powerSources.locator('span').evaluateAll(labels => labels.map(element => {
      const { left, right, height } = element.getBoundingClientRect();
      return { left, right, height, clipped: element.scrollWidth > element.clientWidth + 1 || element.scrollHeight > element.clientHeight + 1 };
    }));
    assert.equal(sourceBounds.length, powerSourceLabels.length);
    assert.ok(sourceBounds.every(box => box.left >= 0 && box.right <= width + 1 && box.height > 0 && !box.clipped), `${viewportLabel}: all six generation/storage labels must fit without clipping`);
    const replayBounds = await powerReplay.boundingBox();
    assert.ok(replayBounds && replayBounds.height >= 44 && replayBounds.width >= 44, `${viewportLabel}: the event control needs a 44px hit area`);
    assert.ok(replayBounds.x >= 0 && replayBounds.x + replayBounds.width <= width + 1, `${viewportLabel}: the event control must fit the viewport`);
    const stateBounds = await powerStateSelect.boundingBox();
    assert.ok(stateBounds && stateBounds.height >= 44 && stateBounds.width >= 44, `${viewportLabel}: the compact grid state selector needs a 44px hit area`);
    assert.ok(stateBounds.x >= 0 && stateBounds.x + stateBounds.width <= width + 1, `${viewportLabel}: the grid state selector must fit the viewport`);
    const heroLayout = await page.locator('.hero').evaluate(element => {
      const hero = element.getBoundingClientRect();
      const stage = element.querySelector('.hero-stage').getBoundingClientRect();
      const proof = element.nextElementSibling.getBoundingClientRect();
      const controls = element.querySelector('[data-power-controls]').getBoundingClientRect();
      const consoleBounds = element.querySelector('.field-console').getBoundingClientRect();
      return {
        consoleBottom: consoleBounds.bottom,
        height: hero.height, stageHeight: stage.height, bottom: hero.bottom,
        proofTop: proof.top, nextIsExpertise: element.nextElementSibling.classList.contains('proof-strip'),
        controlsTop: controls.top, controlsBottom: controls.bottom, heroTop: hero.top,
      };
    });
    assert.equal(heroLayout.height, width <= 640 ? 980 : 900, `${viewportLabel}: the hero must retain its original stage height`);
    assert.equal(heroLayout.height, heroLayout.stageHeight, `${viewportLabel}: no extra control panel may extend the hero`);
    assert.ok(heroLayout.consoleBottom <= heroLayout.bottom + 1, `${viewportLabel}: hero labels must fit below the controls`);
    assert.equal(heroLayout.nextIsExpertise, true, `${viewportLabel}: expertise must immediately follow the hero`);
    assert.ok(Math.abs(heroLayout.proofTop - heroLayout.bottom) <= 1, `${viewportLabel}: expertise must not be pushed down by a separate control band`);
    assert.ok(heroLayout.controlsTop >= heroLayout.heroTop && heroLayout.controlsBottom <= heroLayout.bottom + 1, `${viewportLabel}: compact state controls must fit inside the existing hero`);
    const descriptionBounds = await fieldDescription.evaluate(description => {
      const { left, right } = description.getBoundingClientRect();
      return { left, right, clipped: description.scrollWidth > description.clientWidth + 1 || description.scrollHeight > description.clientHeight + 1 };
    });
    assert.ok(descriptionBounds.left >= 0 && descriptionBounds.right <= width + 1 && !descriptionBounds.clipped, `${viewportLabel}: all load labels must fit without clipping`);
    const clearOfPortrait = await page.locator('.field-story').evaluate(story => {
      const portrait = story.querySelector('.field-portrait').getBoundingClientRect();
      return [...story.querySelectorAll('.field-story-copy > *')].every(element => {
        const rect = element.getBoundingClientRect();
        return rect.bottom <= portrait.top || rect.right <= portrait.left;
      });
    });
    assert.ok(clearOfPortrait, `${viewportLabel}: the About copy and link must clear the portrait`);
    const clippedTitles = await page.locator('[data-project-card] .window-bar').evaluateAll(bars =>
      bars.filter(bar => bar.scrollWidth > bar.clientWidth + 1 || bar.scrollHeight > bar.clientHeight + 1
        || bar.children[1].scrollWidth > bar.children[1].clientWidth + 1).map(bar => bar.textContent));
    assert.deepEqual(clippedTitles, [], `${viewportLabel}: Work preview titles must fit their bars`);
    const bounds = await page.locator('[data-project-card]').evaluateAll(cards => cards.map(card => {
      const { width, top } = card.getBoundingClientRect();
      return { width, top };
    }));
    if (width > 1100) {
      assert.ok(bounds[0].width > bounds[2].width * 1.5, 'Lead projects should be visibly featured');
      assert.equal(bounds[0].top, bounds[1].top, 'Both featured projects share one row');
      assert.ok(bounds[2].top > bounds[0].top, 'Supporting work follows the featured row');
    }
    for (const category of ['engineering', 'ai', 'data', 'all']) {
      await page.locator(`[data-project-filter="${category}"]`).click();
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${viewportLabel} overflow for ${category}`);
      const visibleBounds = await page.locator('[data-project-card]:not([hidden])').evaluateAll(cards => cards.map(card => {
        const { left, right } = card.getBoundingClientRect();
        return { left, right };
      }));
      assert.ok(visibleBounds.every(box => box.left >= 0 && box.right <= width + 1), 'Visible cards stay within the viewport');
      if (category !== 'all' && width > 1100) {
        assert.equal(await page.locator('[data-project-card]:not([hidden])').first().evaluate(card => getComputedStyle(card).gridColumnEnd), 'auto', 'Filtering restores regular card spans');
      }
    }
    assert.equal(await page.locator('#menuToggle').isVisible(), width <= 820);
    for (const mode of ['grid', 'knowledge', 'learning']) {
      const target = await page.locator(`[data-field-mode="${mode}"]`).boundingBox();
      assert.ok(target.height >= 44 && target.width >= 44, `${viewportLabel}: the ${mode} mode needs a 44px hit area`);
      assert.ok(target.x >= 0 && target.x + target.width <= width + 1, `${viewportLabel}: hero mode controls must remain inside the viewport`);
    }
    for (const project of projectStories) {
      const story = page.locator(`#${project.id}`);
      await waitForPaint(story.locator('.motion-scene'));
      for (const state of ['auto', ...project.states]) {
        const target = await story.locator(`.scene-controls button[data-scene-state="${state}"]`).boundingBox();
        assert.ok(target && target.height >= 44 && target.width >= 44, `${viewportLabel}: ${project.type}/${state} needs a 44px hit area`);
        assert.ok(target.x >= 0 && target.x + target.width <= width + 1, `${viewportLabel}: ${project.type} controls must fit the viewport`);
      }
      const phase = await story.locator('[data-scene-phase]').evaluate(element => {
        const { left, right } = element.getBoundingClientRect();
        return { left, right, clipped: element.scrollWidth > element.clientWidth + 1 || element.scrollHeight > element.clientHeight + 1 };
      });
      assert.ok(phase.left >= 0 && phase.right <= width + 1 && !phase.clipped, `${viewportLabel}: the ${project.type} phase should remain legible`);
    }
    if (width <= 820) {
      await page.locator('#menuToggle').click();
      assert.equal(await page.locator('#navLinks').isVisible(), true);
      await page.keyboard.press('Escape');
      assert.equal(await page.locator('#navLinks').isVisible(), false);
      assert.equal(await page.locator('#menuToggle').evaluate(toggle => toggle === document.activeElement), true);
    }
    const firstGallery = page.locator('[data-carousel]').first();
    for (const selector of ['[data-next]', '.carousel-dot']) {
      const target = await firstGallery.locator(selector).first().boundingBox();
      assert.ok(target.width >= 44 && target.height >= 44, `${selector} must have a 44px hit area`);
    }
    const galleryBounds = await page.locator('[data-carousel]').evaluateAll(galleries => galleries.map(gallery => {
      const track = gallery.querySelector('.carousel-track').getBoundingClientRect();
      const dots = gallery.querySelector('[data-dots]').getBoundingClientRect();
      const controls = Array.from(gallery.querySelectorAll('.carousel-control:not([hidden])')).map(control => {
        const { top, bottom } = control.getBoundingClientRect();
        return { top, bottom };
      });
      return { id: gallery.id, trackTop: track.top, trackBottom: track.bottom, dotsTop: dots.top, controls };
    }));
    for (const gallery of galleryBounds) {
      for (const control of gallery.controls) {
        assert.ok(control.top >= gallery.trackTop - 1 && control.bottom <= gallery.trackBottom + 1, `${gallery.id} arrows must stay inside the image at ${viewportLabel}`);
        assert.ok(control.bottom <= gallery.dotsTop + 1, `${gallery.id} arrows must not overlap pagination at ${viewportLabel}`);
      }
    }
    if (width <= 820) {
      assert.ok(await page.locator('#searchInput').evaluate(input => parseFloat(getComputedStyle(input).fontSize) >= 16), `${viewportLabel}: mobile search should not trigger iOS text zoom`);
    }
  }
  const keyboardLink = page.locator('.work-card h3 a').first();
  await keyboardLink.focus();
  assert.equal(await keyboardLink.evaluate(link => link.closest('.work-card').matches(':focus-within')), true);
  assert.notEqual(await keyboardLink.evaluate(link => getComputedStyle(link).outlineStyle), 'none');
  assert.equal(await page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior), 'auto', 'Reduced motion disables smooth scrolling');

  // Canvas pixel dimensions must never feed back into CSS layout, including
  // Retina screens where the backing bitmap is twice the displayed size.
  const retinaContext = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2, reducedMotion: 'no-preference' });
  await serveLocalFiles(retinaContext);
  const retinaPage = await retinaContext.newPage();
  retinaPage.on('pageerror', error => errors.push(error.message));
  await retinaPage.goto('http://portfolio.test/');
  for (const width of [1280, 640, 390, 320]) {
    await retinaPage.setViewportSize({ width, height: 900 });
    for (const type of sceneTypes) await waitForPaint(retinaPage.locator(`.motion-scene[data-scene="${type}"]`).first());
    await assertBoundedScenes(retinaPage, `${width}px 2x`);
    assert.equal(await retinaPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, `${width}px Retina layout must not overflow`);
  }
  await retinaContext.close();

  const touchContext = await browser.newContext({ viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true, deviceScaleFactor: 2 });
  await serveLocalFiles(touchContext);
  const touchPage = await touchContext.newPage();
  touchPage.on('pageerror', error => errors.push(error.message));
  await touchPage.goto('http://portfolio.test/');
  const touchField = touchPage.locator('#heroField');
  await waitForPaint(touchField);
  const dam = { x: 285, y: 530 };
  await touchField.tap({ position: dam });
  await touchPage.locator('#heroField[data-grid-focus*="Hydro" i]').waitFor({ timeout: 3000 });
  const touchBox = await touchField.boundingBox();
  const touchSession = await touchContext.newCDPSession(touchPage);
  const swipe = (type, dx) => touchSession.send('Input.dispatchTouchEvent', {
    type, touchPoints: type === 'touchEnd' ? [] : [{ x: touchBox.x + dam.x + dx, y: touchBox.y + dam.y }],
  });
  await swipe('touchStart', 0);
  await swipe('touchMove', -45);
  await touchPage.locator('#heroField[data-grid-dragging]').waitFor({ timeout: 3000 });
  await swipe('touchEnd');
  await touchSession.detach();
  assert.equal(await touchField.getAttribute('data-grid-dragging'), null);
  assert.equal(await touchField.getAttribute('data-grid-focus'), 'Hydroelectric dam', 'Releasing a drag must not dismiss the inspected object');
  assert.match(await touchField.evaluate(el => getComputedStyle(el).touchAction), /pan-y/);
  await touchField.tap({ position: dam });
  await touchPage.locator('#heroField[data-grid-focus]').waitFor({ state: 'hidden', timeout: 3000 });
  await touchPage.emulateMedia({ reducedMotion: 'reduce' });
  await touchPage.locator('[data-power-view="substation"]').tap();
  await touchField.tap({ position: { x: 129, y: 500 } });
  assert.equal(await touchField.getAttribute('data-grid-focus'), 'Current transformer');
  assert.match(await touchPage.locator('[data-field-description]').textContent(), /each phase/i);
  await touchPage.locator('[data-power-view="corridor"]').tap();
  assert.equal(await touchField.getAttribute('data-grid-focus'), null);
  await touchField.tap({ position: { x: 267, y: 725 } });
  assert.equal(await touchField.getAttribute('data-grid-focus'), 'Possible encroachment');
  assert.match(await touchPage.locator('[data-field-description]').textContent(), /shed/i);
  await touchPage.locator('[data-field-mode="knowledge"]').tap();
  const contextPoint = { position: { x: 204, y: 609 } };
  await touchField.tap(contextPoint);
  assert.equal(await touchField.getAttribute('data-scene-focus'), 'Context traces');
  await touchField.tap(contextPoint);
  assert.equal(await touchField.getAttribute('data-scene-focus'), null);
  const touchGallery = touchPage.locator('[data-carousel]').first();
  const touchImage = touchGallery.locator('.carousel-slide[aria-hidden="false"] img');
  await touchImage.scrollIntoViewIfNeeded();
  await touchImage.evaluate(image => image.decode());
  await touchImage.tap();
  assert.equal(await touchGallery.locator('.image-lens').count(), 1);
  await touchImage.tap();
  assert.equal(await touchGallery.locator('.image-lens').count(), 0);
  await touchContext.close();

  // Each project illustration is optional. In particular, a missing new
  // ForecastScene must not silently resolve to the older compact forecast art.
  for (const { omitModules, fallbackProjects } of [
    { omitModules: projectStories.map(project => project.module), fallbackProjects: projectStories },
    { omitModules: ['project-scene-kit.js'], fallbackProjects: projectStories },
  ]) {
    const missingStoriesContext = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' });
    await serveLocalFiles(missingStoriesContext, { omitModules });
    const missingStoriesPage = await missingStoriesContext.newPage();
    missingStoriesPage.on('pageerror', error => errors.push(error.message));
    await missingStoriesPage.goto('http://portfolio.test/');
    await waitForPaint(missingStoriesPage.locator('#heroField'));
    // Scrolling is necessary if missing dependencies are discovered at first draw.
    for (const project of projectStories) {
      await missingStoriesPage.locator(`#${project.id}`).scrollIntoViewIfNeeded();
      await missingStoriesPage.waitForTimeout(100);
    }
    await assertProjectFallback(missingStoriesPage, `Missing ${omitModules.join(', ')}`, fallbackProjects);
    for (const project of projectStories.filter(project => !fallbackProjects.includes(project))) {
      await waitForPaint(missingStoriesPage.locator(`#${project.id} .motion-scene`));
      assert.equal(await missingStoriesPage.locator(`#${project.id} .scene-controls`).isVisible(), true, `${project.type}: unrelated missing dependencies must preserve working controls`);
    }
    assert.equal(await missingStoriesPage.locator('[data-project-card] .work-image img:visible').count(), 6, 'Missing project artwork must retain actual screenshots');
    assert.equal(await missingStoriesPage.locator('.hero-photo').isVisible(), true);
    assert.equal(await missingStoriesPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await missingStoriesContext.close();
  }

  // Project renderers must also work independently of the original families.
  const standaloneStoriesContext = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'reduce' });
  await serveLocalFiles(standaloneStoriesContext, { omitModules: ['cinematic-fields.js', 'engineering-scenes.js'] });
  const standaloneStoriesPage = await standaloneStoriesContext.newPage();
  standaloneStoriesPage.on('pageerror', error => errors.push(error.message));
  await standaloneStoriesPage.goto('http://portfolio.test/');
  for (const project of projectStories) {
    const story = standaloneStoriesPage.locator(`#${project.id}`);
    const scene = story.locator('.motion-scene');
    await waitForPaint(scene);
    const initial = await frame(scene);
    const lastState = project.states.at(-1);
    const button = story.locator(`.scene-controls button[data-scene-state="${lastState}"]`);
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.equal(await scene.getAttribute('data-scene-state'), lastState);
    assert.notEqual(await frame(scene), initial, `${project.type}: controls must work without the older rendering families`);
  }
  assert.equal(await standaloneStoriesPage.locator('.motion-scene.is-ready').count(), projectStories.length);
  assert.equal(await standaloneStoriesPage.locator('#heroField .field-static').isVisible(), true, 'The hero should retain its static fallback when its renderer is unavailable');
  assert.equal(await standaloneStoriesPage.locator('.hero h1').isVisible(), true);
  assert.equal(await standaloneStoriesPage.locator('.field-modes').isVisible(), false);
  assert.equal(await standaloneStoriesPage.locator('[data-power-legend]').isVisible(), false);
  assert.equal(await standaloneStoriesPage.locator('.hero-photo').isVisible(), true);
  await standaloneStoriesContext.close();

  const failedStoryContext = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
  await serveLocalFiles(failedStoryContext);
  await failedStoryContext.addInitScript(() => {
    let renderer;
    Object.defineProperty(window, 'FaultScene', {
      configurable: true,
      get: () => renderer,
      set: value => {
        renderer = { ...value, draw(...args) {
          if (window.portfolioTestFaultFailure) throw new Error('PORTFOLIO_TEST_FAULT_FAILURE');
          return value.draw(...args);
        } };
      },
    });
  });
  const failedStoryPage = await failedStoryContext.newPage();
  const storyWarnings = [];
  failedStoryPage.on('pageerror', error => errors.push(error.message));
  failedStoryPage.on('console', message => {
    if (message.type() === 'warning' && message.text().includes('PORTFOLIO_TEST_FAULT_FAILURE')) storyWarnings.push(message.text());
  });
  await failedStoryPage.goto('http://portfolio.test/');
  await waitForPaint(failedStoryPage.locator('#fault-story .motion-scene'));
  assert.equal(await failedStoryPage.locator('#fault-story .scene-controls').isVisible(), true);
  await failedStoryPage.evaluate(() => { window.portfolioTestFaultFailure = true; });
  await failedStoryPage.waitForFunction(() => !document.querySelector('#fault-story .motion-scene').classList.contains('is-ready'));
  // The restored screenshot fades in over 350ms; removing is-ready can be
  // observed before its first nontransparent frame.
  await failedStoryPage.waitForFunction(
    () => Number(getComputedStyle(document.querySelector('#fault-story img.scene-fallback')).opacity) > 0,
    null, { timeout: 1000 },
  );
  await assertProjectFallback(failedStoryPage, 'Late project renderer failure', projectStories.filter(project => project.type === 'fault'));
  await failedStoryPage.waitForTimeout(200);
  assert.equal(storyWarnings.length, 1, 'A project draw failure should be reported once and disable its controls');
  for (const project of projectStories.filter(project => project.type !== 'fault')) {
    await waitForPaint(failedStoryPage.locator(`#${project.id} .motion-scene`));
    assert.equal(await failedStoryPage.locator(`#${project.id} .scene-controls`).isVisible(), true, 'A failed project renderer must not disable its healthy neighbors');
  }
  await waitForPaint(failedStoryPage.locator('#heroField'));
  await failedStoryContext.close();

  // Loading the optional power artwork must change the grid-mode illustration;
  // losing that asset should restore the original field without breaking AI modes.
  const noJourneyContext = await browser.newContext({ viewport: { width: 1440, height: 900 }, reducedMotion: 'reduce' });
  await serveLocalFiles(noJourneyContext, { omitPowerJourney: true });
  const noJourneyPage = await noJourneyContext.newPage();
  noJourneyPage.on('pageerror', error => errors.push(error.message));
  await noJourneyPage.goto('http://portfolio.test/');
  const fallbackField = noJourneyPage.locator('#heroField');
  await waitForPaint(fallbackField);
  assert.equal(await noJourneyPage.evaluate(() => typeof window.PowerJourney), 'undefined');
  const fallbackFieldFrame = await frame(fallbackField);
  await fallbackField.click({ position: { x: 143, y: 549 } });
  assert.equal(await fallbackField.getAttribute('data-grid-focus'), null, 'Missing artwork must disable equipment inspection');
  assert.ok(reducedPowerJourneyFrame, 'The normal power journey must be captured before testing its fallback');
  assert.notEqual(fallbackFieldFrame, reducedPowerJourneyFrame, 'The loaded power renderer should replace the original abstract grid field');
  assert.equal(await noJourneyPage.locator('[data-power-legend]').isVisible(), false, 'A fallback field must not advertise absent power-stage objects');
  assert.equal(await noJourneyPage.locator('[data-power-views]').isVisible(), false);
  assert.equal(await noJourneyPage.locator('[data-power-sources]').isVisible(), false, 'A fallback field must not advertise missing generation or storage artwork');
  assert.equal(await noJourneyPage.locator('[data-power-replay]').isVisible(), false, 'A fallback field must not offer an unavailable event');
  assert.equal(await noJourneyPage.locator('[data-power-state-select]').isVisible(), false, 'Missing grid artwork must hide its compact state selector');
  assert.equal(await noJourneyPage.locator('[data-field-label]').isVisible(), true);
  assert.notEqual(await noJourneyPage.locator('[data-field-description]').textContent(), powerDescription, 'The fallback should not advertise absent load artwork');
  await noJourneyPage.waitForTimeout(150);
  assert.equal(await frame(fallbackField), fallbackFieldFrame, 'Fallback artwork must still respect reduced motion');
  for (const mode of ['knowledge', 'learning']) {
    await noJourneyPage.locator(`[data-field-mode="${mode}"]`).click();
    assert.equal(await fallbackField.getAttribute('data-field-state'), mode);
    assert.notEqual(await frame(fallbackField), fallbackFieldFrame, 'Missing power artwork must not disable AI illustrations');
    assert.equal(await noJourneyPage.locator('[data-power-legend]').isVisible(), false);
  }
  await noJourneyContext.close();

  // A renderer can also fail after it has already painted successfully. This
  // optional artwork must not take the healthy AI illustrations down with it.
  const failedJourneyContext = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
  await serveLocalFiles(failedJourneyContext);
  const failedJourneyPage = await failedJourneyContext.newPage();
  const journeyWarnings = [];
  failedJourneyPage.on('pageerror', error => errors.push(error.message));
  failedJourneyPage.on('console', message => {
    if (message.type() === 'warning' && message.text().includes('PORTFOLIO_TEST_POWER_FAILURE')) journeyWarnings.push(message.text());
  });
  await failedJourneyPage.goto('http://portfolio.test/');
  const recoveringField = failedJourneyPage.locator('#heroField');
  await waitForPaint(recoveringField);
  assert.equal(await failedJourneyPage.locator('[data-power-legend]').isVisible(), true, 'The real journey must paint before the injected late failure');
  await failedJourneyPage.evaluate(() => {
    window.PowerJourney = Object.freeze({ draw() { throw new Error('PORTFOLIO_TEST_POWER_FAILURE'); } });
  });
  await failedJourneyPage.waitForFunction(() => document.querySelector('#heroField').classList.contains('is-ready') && document.querySelector('[data-power-legend]').hidden);
  assert.equal(await failedJourneyPage.locator('[data-field-label]').isVisible(), true);
  assert.equal(await failedJourneyPage.locator('[data-power-sources]').isVisible(), false, 'A failed journey must hide its generation/storage annotations');
  assert.equal(await failedJourneyPage.locator('[data-power-replay]').isVisible(), false, 'A failed journey must hide its event control');
  assert.equal(await failedJourneyPage.locator('[data-power-state-select]').isVisible(), false, 'Failed grid artwork must hide its compact state selector');
  assert.notEqual(await failedJourneyPage.locator('[data-field-description]').textContent(), powerDescription, 'A failed power renderer must also replace its load caption');
  assert.equal(await failedJourneyPage.locator('.field-modes').isVisible(), true, 'An optional renderer failure must preserve working hero controls');
  const recoveredFrame = await frame(recoveringField);
  await failedJourneyPage.waitForTimeout(200);
  assert.notEqual(await frame(recoveringField), recoveredFrame, 'The original field should continue animating after journey failure');
  await failedJourneyPage.emulateMedia({ reducedMotion: 'reduce' });
  const recoveredAiFrames = [];
  for (const mode of ['knowledge', 'learning']) {
    await failedJourneyPage.locator(`[data-field-mode="${mode}"]`).click();
    assert.equal(await recoveringField.getAttribute('data-field-state'), mode);
    assert.equal(await failedJourneyPage.locator(`[data-field-mode="${mode}"]`).getAttribute('aria-pressed'), 'true');
    assert.equal(await recoveringField.evaluate(scene => scene.classList.contains('is-ready')), true);
    assert.equal(await failedJourneyPage.locator('[data-power-legend]').isVisible(), false);
    recoveredAiFrames.push(await frame(recoveringField));
  }
  assert.equal(new Set(recoveredAiFrames).size, 2, 'Both AI illustrations should still render their distinct content after journey failure');
  assert.equal(journeyWarnings.length, 1, 'An optional renderer failure should be reported once, not silently swallowed or logged every frame');
  await failedJourneyContext.close();

  // A preference change must clear an already painted flash, even when the
  // visibility scheduler has stopped because the hero is offscreen.
  const flashPreferenceContext = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: 'no-preference' });
  await serveLocalFiles(flashPreferenceContext);
  const flashPreferencePage = await flashPreferenceContext.newPage();
  flashPreferencePage.on('pageerror', error => errors.push(error.message));
  await flashPreferencePage.goto('http://portfolio.test/');
  const flashField = flashPreferencePage.locator('#heroField');
  await waitForPaint(flashField);
  await flashPreferencePage.evaluate(() => {
    const actual = window.PowerJourney;
    window.portfolioTestForcedEventTime = 8.15;
    window.PowerJourney = Object.freeze({ ...actual,
    getEventState(options = {}) { return actual.getEventState({ ...options, time: window.portfolioTestForcedEventTime }); },
    draw(ctx, options) {
      const parameters = { ...options, eventTime: window.portfolioTestForcedEventTime };
      actual.draw(ctx, parameters);
      const event = actual.getEventState({ time: parameters.eventTime, reducedMotion: parameters.reducedMotion || parameters.suppressFlash });
      window.portfolioTestStrike = {
        reduced: parameters.reducedMotion,
        suppressed: parameters.suppressFlash,
        stage: event.stage,
        opacity: event.strikeOpacity,
      };
    } });
  });
  await flashPreferencePage.waitForFunction(() => window.portfolioTestStrike?.opacity > 0);
  for (let toggle = 0; toggle < 2; toggle += 1) {
    await flashPreferencePage.locator('[data-motion-toggle]').click();
    assert.equal(await flashPreferencePage.locator('html').getAttribute('data-motion'), 'paused');
    assert.equal(await flashPreferencePage.evaluate(() => window.portfolioTestStrike.opacity), 0, 'Pause should clear the current lightning effect');
    await flashPreferencePage.locator('[data-motion-toggle]').click();
    assert.equal(await flashPreferencePage.locator('html').getAttribute('data-motion'), 'running');
    assert.equal(await flashPreferencePage.evaluate(() => window.portfolioTestStrike.suppressed), true, 'Resuming within the same strike must retain the flash-suppression latch');
    assert.equal(await flashPreferencePage.evaluate(() => window.portfolioTestStrike.opacity), 0, 'Rapid Pause/Play must not replay the same bright frame');
  }
  await flashPreferencePage.evaluate(() => { window.portfolioTestForcedEventTime = 9.1; });
  await flashPreferencePage.waitForFunction(() => window.portfolioTestStrike?.stage === 'isolated' && window.portfolioTestStrike.suppressed === false);
  await flashPreferencePage.evaluate(() => { window.portfolioTestForcedEventTime = 8.15; });
  await flashPreferencePage.waitForFunction(() => window.portfolioTestStrike?.opacity > 0);
  await flashPreferencePage.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await flashPreferencePage.waitForTimeout(150);
  const visibleStrikeFrame = await frame(flashField);
  await flashPreferencePage.emulateMedia({ reducedMotion: 'reduce' });
  await flashPreferencePage.waitForFunction(() => window.portfolioTestStrike?.reduced === true && window.portfolioTestStrike.opacity === 0);
  const clearedStrikeFrame = await frame(flashField);
  assert.notEqual(clearedStrikeFrame, visibleStrikeFrame, 'Enabling reduced motion must repaint and remove an existing lightning effect');
  await flashPreferencePage.waitForTimeout(200);
  assert.equal(await frame(flashField), clearedStrikeFrame, 'The cleared reduced-motion frame must remain still');
  await flashPreferenceContext.close();

  // Regression for the previous orb: missing/stale component CSS allowed
  // a Retina canvas's bitmap dimensions to grow its parent on every resize.
  const missingCssContext = await browser.newContext({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2, reducedMotion: 'no-preference' });
  await serveLocalFiles(missingCssContext, { omitMotionStyles: true });
  const missingCssPage = await missingCssContext.newPage();
  missingCssPage.on('pageerror', error => errors.push(error.message));
  await missingCssPage.goto('http://portfolio.test/');
  for (const width of [1280, 390, 1024]) {
    await missingCssPage.setViewportSize({ width, height: 900 });
    await missingCssPage.waitForTimeout(350);
    const dimensions = await missingCssPage.locator('.motion-scene').evaluateAll(scenes => ({
      documentHeight: document.documentElement.scrollHeight,
      scenes: scenes.map(scene => {
        const canvas = scene.querySelector('canvas');
        return { type: scene.dataset.scene, height: scene.getBoundingClientRect().height, width: canvas.width, bitmapHeight: canvas.height };
      }),
    }));
    assert.ok(dimensions.documentHeight < 50000, `${width}px: missing motion CSS must not inflate the document`);
    for (const scene of dimensions.scenes) {
      const maximumHeight = maximumSceneHeight(scene.type);
      assert.ok(scene.height <= maximumHeight, `${width}px: missing motion CSS must leave each scene bounded`);
      assert.ok(scene.width <= 2048 && scene.bitmapHeight <= 2048, `${width}px: canvas allocations must remain bounded without component CSS`);
    }
  }
  await missingCssContext.close();

  // Decorative rendering can be unavailable (for example, resource pressure
  // prevents a 2D context). The portfolio must still be readable and navigable.
  const noCanvasContext = await browser.newContext({ viewport: { width: 390, height: 844 } });
  await serveLocalFiles(noCanvasContext);
  await noCanvasContext.addInitScript(() => {
    const getContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...args) {
      if (type === '2d' && this.closest('.motion-scene')) return null;
      return getContext.call(this, type, ...args);
    };
  });
  const fallbackPage = await noCanvasContext.newPage();
  fallbackPage.on('pageerror', error => errors.push(error.message));
  await fallbackPage.goto('http://portfolio.test/');
  await fallbackPage.waitForFunction(() => document.querySelector('#ercotUpdatesList').getAttribute('aria-busy') === 'false');
  assert.equal(await fallbackPage.locator('.motion-scene.is-ready').count(), 0);
  assert.equal(await fallbackPage.locator('.field-modes').isVisible(), false, 'Unavailable canvas controls should not be offered when rendering cannot initialize');
  assert.equal(await fallbackPage.locator('[data-power-legend]').isVisible(), false);
  assert.equal(await fallbackPage.locator('[data-power-sources]').isVisible(), false);
  assert.equal(await fallbackPage.locator('[data-power-replay]').isVisible(), false);
  assert.equal(await fallbackPage.locator('[data-power-state-select]').isVisible(), false);
  await assertProjectFallback(fallbackPage, 'Canvas context failure');
  assert.equal(await fallbackPage.locator('.hero-photo').isVisible(), true, 'Canvas failure must preserve the original portrait');
  assert.equal(await fallbackPage.locator('[data-project-card] .work-image img:visible').count(), 6, 'Canvas failure must preserve project screenshots');
  assert.ok(await fallbackPage.locator('[data-project-card] .work-image img').evaluateAll(images => images.every(image => Number(getComputedStyle(image).opacity) > 0)), 'Project screenshots must remain visibly painted without canvas contexts');
  await fallbackPage.locator('#menuToggle').click();
  assert.equal(await fallbackPage.locator('#navLinks').isVisible(), true, 'Navigation must work if rendering cannot initialize');
  await fallbackPage.keyboard.press('Escape');
  await fallbackPage.locator('[data-project-filter="engineering"]').click();
  assert.equal(await fallbackPage.locator('[data-project-card]:not([hidden])').count(), 3, 'Project filtering must work independently of decorative rendering');
  assert.equal(await fallbackPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await noCanvasContext.close();

  // Use a separate context because JavaScript is a context-level setting.
  const noJsContext = await browser.newContext({ javaScriptEnabled: false, viewport: { width: 390, height: 844 } });
  await serveLocalFiles(noJsContext);
  const staticPage = await noJsContext.newPage();
  await staticPage.goto('http://portfolio.test/');
  assert.equal(await staticPage.locator('#navLinks').isVisible(), true);
  assert.equal(await staticPage.locator('.field-modes').isVisible(), false, 'Mode controls should be hidden without their interaction script');
  assert.equal(await staticPage.locator('[data-power-legend]').isVisible(), false);
  assert.equal(await staticPage.locator('[data-power-sources]').isVisible(), false);
  assert.equal(await staticPage.locator('[data-power-replay]').isVisible(), false);
  assert.equal(await staticPage.locator('[data-power-state-select]').isVisible(), false);
  await assertProjectFallback(staticPage, 'JavaScript disabled');
  assert.equal(await staticPage.locator('#education article.experience-card:visible').count(), 3, 'Education must remain available without JavaScript');
  await staticPage.locator('a[href="#education"]').first().click();
  assert.equal(new URL(staticPage.url()).hash, '#education', 'Education navigation must use a native fragment link');
  assert.equal(await staticPage.locator('[data-project-card]:visible').count(), 6);
  assert.equal(await staticPage.locator('.hero-photo').isVisible(), true, 'The original portrait must remain visible without scripts');
  assert.equal(await staticPage.locator('[data-project-card] .work-image img:visible').count(), 6, 'Project screenshots must remain available when animation cannot initialize');
  assert.equal(await staticPage.locator('.motion-scene.is-ready').count(), 0);
  assert.equal(await staticPage.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  await noJsContext.close();
  assert.equal(errors.length, 0, errors.join('\n'));
  console.log('PASS: project search/category/reset/no-scroll; gallery autoplay, pause, picker sync, keyboard and inert slides; navigation; clipboard fallback; feed date/status/shape/error/URL safety.');
  console.log('PASS: responsive layouts 320–1920px; grid annotations clear hero actions in all manual states; featured/filtered grids; 44px gallery targets; mobile navigation/search; keyboard focus; reduced motion; no-JavaScript fallback.');
  console.log('PASS: eight distinct scene types; exactly one power-grid animation; keyboard hero and project-stage controls; global pause/resume and reduced motion across all renderers; offscreen/visibility pause; bounded 1x/2x canvas layout, including missing component CSS; context failure and screenshot fallbacks.');
  console.log('PASS: combined power-grid, fault and forecast manual states redraw while paused; Auto and phase labels; 44px responsive project controls; missing renderers/shared dependencies preserve content without legacy forecast substitution.');
  console.log('PASS: restored education content, degree status, native anchors and responsive/no-JavaScript access; power-stage legend, six source types and five load labels; missing/late-failing optional renderer fallback with AI modes preserved and one failure warning.');
  console.log('PASS: contingency replay, static circuit isolation/reset while paused or reduced, hidden unavailable event controls, same-strike Pause/Play flash suppression, and immediate reduced-motion flash removal while offscreen.');
  console.log('PASS: one combined grid; base, line outage, redistribution and substation outage controls; distinct canvas outage views; native selector keyboard type-ahead; original hero height, immediate expertise section and unavailable-renderer fallback.');
  console.log('PASS: grid equipment hover, lens selection, mouse and touch drag, keyboard rotation, still close-ups with reduced motion, Escape and inactive modes.');
  console.log('PASS: overview, substation and corridor view changes preserve the paused outage, keep callouts clear and explain equipment and encroachment on touch and keyboard selection.');
  console.log('PASS: AI and project scene close-ups, keyboard rotation and restoration, phone taps, and gallery magnification without changing slides.');
  await browser.close();
})().catch((error) => { console.error(error); process.exit(1); });
