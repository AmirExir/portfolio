/* Verify the public GNN study with the same Playwright installation as the portfolio suite. */
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PORTFOLIO_PLAYWRIGHT_MODULE || 'playwright');

function recordClippedBusLabels() {
  const drawText = CanvasRenderingContext2D.prototype.fillText;
  const clear = CanvasRenderingContext2D.prototype.clearRect;
  CanvasRenderingContext2D.prototype.clearRect = function (...args) {
    if (this.canvas.id === 'one-line') window.diagramText = [];
    return clear.apply(this, args);
  };
  const clipped = new Set();
  window.clippedBusLabels = clipped;
  CanvasRenderingContext2D.prototype.fillText = function (label, x, y, ...options) {
    if (this.canvas.id === 'one-line') window.diagramText.push(label);
    if (this.canvas.id === 'one-line' && /^\d+$/.test(label)) {
      const box = this.measureText(label);
      if (x - box.actualBoundingBoxLeft < 0 || x + box.actualBoundingBoxRight > this.canvas.clientWidth ||
          y - box.actualBoundingBoxAscent < 0 || y + box.actualBoundingBoxDescent > this.canvas.clientHeight) {
        clipped.add(label);
      }
    }
    return drawText.call(this, label, x, y, ...options);
  };
}

async function verifyMonthlyChart(page, touch) {
  const chart = page.getByRole('slider', { name: /Monthly voltage and thermal recall/ });
  const plot = chart.locator('canvas');
  const rows = page.locator('#monthly-table tbody tr');
  assert.equal(await rows.count(), 12);
  assert.equal(await plot.count(), 1);
  await plot.scrollIntoViewIfNeeded();
  const initial = await chart.boundingBox();
  const verifyMonth = async (index) => {
    const [month, hours, voltage, thermal] = await rows.nth(index).locator('td').allTextContents();
    const period = month + ' UTC · ' + hours + ' accepted hours';
    assert.equal(await chart.getAttribute('aria-valuenow'), String(index + 1));
    assert.equal(await chart.getAttribute('aria-valuetext'),
      period + ', voltage recall ' + voltage + ', thermal recall ' + thermal);
    assert.deepEqual(await chart.locator('.monthly-reading strong').allTextContents(),
      ['Voltage ' + voltage, 'Thermal ' + thermal]);
    assert.ok((await chart.innerText()).includes(period));
    assert.equal((await chart.boundingBox()).height, initial.height);
    assert.ok(await chart.evaluate((node) => node.scrollWidth <= node.clientWidth));
  };
  const end = { position: { x: initial.width - 12, y: 60 } };
  if (touch) await plot.tap(end);
  else await plot.hover(end);
  await verifyMonth(11);
  if (!touch) {
    await page.mouse.move(0, 0);
    assert.equal(await chart.locator('strong').count(), 0);
  }
  await chart.focus();
  await page.keyboard.press('Home');
  await verifyMonth(0);
  for (let index = 1; index < 11; index++) {
    await page.keyboard.press('ArrowRight');
    await verifyMonth(index);
  }
  await page.keyboard.press('End');
  await verifyMonth(11);
  await page.keyboard.press('Escape');
  assert.equal(await chart.locator('strong').count(), 0);
}

async function verifyImageZoom(page) {
  const preview = page.locator('.case-preview').first();
  const link = preview.locator('a').first();
  const destination = await link.getAttribute('href');
  assert.equal(new URL(destination).pathname, '/AEGLab');
  const zoom = preview.locator('.image-zoom');
  await zoom.click();
  assert.equal(await zoom.getAttribute('aria-pressed'), 'true');
  assert.ok(await preview.locator('.image-lens').isVisible());
  await page.keyboard.press('Escape');
  assert.equal(await zoom.getAttribute('aria-pressed'), 'false');
  assert.equal(await preview.locator('.image-lens').count(), 0);
  // Check the image click reaches the original link without opening the external app.
  await page.evaluate(() => {
    document.addEventListener('click', (event) => {
      if (!event.defaultPrevented) window.previewLink = event.target.closest('a')?.href;
      event.preventDefault();
    }, { once: true });
  });
  await link.locator('img').click();
  assert.equal(await page.evaluate(() => window.previewLink), destination);
}

async function verifyOneLine(page, width) {
  const network = page.locator('#network');
  const bus = network.getByLabel('Inspect bus');
  const reading = network.locator('#bus-reading');
  await page.waitForFunction(() => document.querySelector('#network-bus')?.value === '5375');
  assert.deepEqual(await bus.locator('option').allTextContents(), ['5026', '5199', '5346', '5375', '5441', '5443']);
  assert.match(await reading.innerText(), /^Bus 5375 · 161 kV · AC voltage [\d.]+ pu,/);
  await bus.selectOption('5441');
  assert.equal(new URL(await network.locator('#open-network-study').getAttribute('href')).searchParams.get('bus'), '5441');
  assert.match(await reading.innerText(), /^Bus 5441 · 161 kV · AC voltage [\d.]+ pu,/);

  // Select the second terminal of the open circuit on each layout.
  const diagram = network.locator('canvas');
  await diagram.scrollIntoViewIfNeeded();
  const bounds = await diagram.boundingBox();
  const portrait = bounds.width < 520;
  const point = (u, v) => ({ x: bounds.width * (portrait ? v : u), y: bounds.height * (portrait ? u : v) });
  const bus5346 = point(0.66, 0.5);
  const detail = () => page.evaluate(() => window.diagramText.slice(-3));
  await diagram.hover({ position: bus5346 });
  assert.deepEqual(await detail(), ['Bus 5346', '161 kV', 'AC 1.01707 pu']);
  assert.equal(await bus.inputValue(), '5441', 'Hover is only a preview');
  await diagram.click({ position: bus5346 });
  assert.equal(await bus.inputValue(), '5346');
  assert.match(await reading.innerText(), /^Bus 5346 · 161 kV · AC voltage [\d.]+ pu,/);
  assert.equal(new URL(await network.locator('#open-network-study').getAttribute('href')).searchParams.get('bus'), '5346');
  await diagram.click({ position: point(0.5, 0.5) });
  assert.deepEqual(await detail(), ['Row 1493', 'Open', '251 MVA cont.']);
  const bus5441 = point(0.905, 0.23);
  const dx = bus5441.x - bus5346.x, dy = bus5441.y - bus5346.y;
  const length = Math.hypot(dx, dy);
  for (const [row, offset] of [[1494, -3.5], [1495, 3.5]]) {
    await diagram.hover({ position: {
      x: bus5346.x + dx / 2 - offset * dy / length,
      y: bus5346.y + dy / 2 + offset * dx / length,
    } });
    assert.deepEqual(await detail(), ['Row ' + row, 'In service', '310 MVA cont.']);
  }
  await page.keyboard.press('Escape');
  assert.equal((await detail()).at(-1), 'Open · #1493');
  assert.equal(await bus.inputValue(), '5346', 'Circuit previews must preserve the selected bus');
  if (process.env.GNN_PREVIEW_IMAGE_DIR) {
    await network.screenshot({ path: process.env.GNN_PREVIEW_IMAGE_DIR + '/gnn-one-line-' + width + '.png' });
  }
  assert.deepEqual(await page.evaluate(() => Array.from(window.clippedBusLabels)), [], 'All bus IDs fit the canvas');

  await network.locator('summary').click();
  const table = network.getByRole('table');
  assert.deepEqual(await table.locator('th').allTextContents(), [
    'Source row', 'From bus', 'To bus', 'State', 'Continuous MVA',
  ]);
  const rows = await table.locator('tbody tr').evaluateAll((records) =>
    records.map((row) => Array.from(row.cells, (cell) => cell.textContent)),
  );
  // Original MATPOWER branch rows distinguish the parallel circuits in this excerpt.
  assert.deepEqual(rows, [
    ['891', '5026', '5375', 'In service', '251'],
    ['1285', '5199', '5375', 'In service', '187'],
    ['1493', '5375', '5346', 'Open', '251'],
    ['1494', '5346', '5441', 'In service', '310'],
    ['1495', '5346', '5441', 'In service', '310'],
    ['1496', '5443', '5346', 'In service', '310'],
    ['1497', '5443', '5346', 'In service', '310'],
  ]);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  await network.locator('summary').click();
}

(async () => {
  const url = process.env.GNN_STUDY_PREVIEW || 'http://127.0.0.1:8642/gnn-study.html';
  const browser = await chromium.launch({
    executablePath: process.env.PORTFOLIO_BROWSER_EXECUTABLE || undefined,
  });
  try {
    for (const width of [320, 390, 1280]) {
      const touch = width < 500;
      const page = await browser.newPage({ viewport: { width, height: 900 }, hasTouch: touch, isMobile: touch });
      await page.addInitScript(recordClippedBusLabels);
      const errors = [];
      page.on('pageerror', (err) => errors.push(err.message));
      await page.goto(url);
      const picker = page.locator('#study');
      await page.waitForFunction(() => !document.querySelector('#study').disabled);
      assert.equal(await picker.locator('option').count(), 7);
      assert.match(await page.locator('#study-panel tr').nth(1).innerText(), /10 \/ 12\s+288\s+2/);
      await picker.selectOption('tx_residual');
      const residual = page.locator('#study-panel');
      await residual.getByRole('columnheader', { name: 'Loading MAE (pp)' }).waitFor();
      assert.match(await residual.innerText(), /Per-branch ridge · 100% rating/);
      assert.match(await residual.getByRole('row', {name: /Residual GraphSAGE · 100% rating/}).innerText(), /\d\.\d{3}$/);
      assert.match(await residual.getByRole('row', {name: /Earlier classifier/}).innerText(), /—$/);
      await picker.selectOption('tx_voltage');
      assert.match(await page.locator('#study-panel table').innerText(), /464 \/ 481\s+928\s+17/);
      await page.reload();
      await page.waitForFunction(() => document.querySelector('#study').value === 'tx_voltage');
      await picker.selectOption('stability');
      assert.match(await page.locator('#study-panel').innerText(), /3.43% at 0.647 Hz/);
      await verifyMonthlyChart(page, touch);
      await page.locator('.chart-data summary').click();
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
      assert.equal(overflow, false, 'Page must fit the viewport');
      await page.locator('.chart-data summary').click();
      await verifyImageZoom(page);
      await picker.selectOption('tx_thermal');
      await verifyOneLine(page, width);
      await page.evaluate(() => window.scrollTo(0, 0));
      if (process.env.GNN_PREVIEW_IMAGE_DIR)
        await page.screenshot({ path: process.env.GNN_PREVIEW_IMAGE_DIR + '/gnn-study-' + width + '.png' });
      assert.deepEqual(errors, []);
      await page.close();
    }
    const page = await browser.newPage();
    await page.route('**/assets/data/gnn-study.json', (route) => route.abort());
    await page.goto(url);
    await page.getByText(/snapshot could not be displayed/).waitFor();
    assert.equal(await page.locator('#testing li').count(), 3);
    await page.getByText(/^Bus 5375 ·/).waitFor();
    await page.close();

    const missingNetwork = await browser.newPage();
    await missingNetwork.route('**/assets/data/gnn-oneline.json', (route) => route.abort());
    await missingNetwork.goto(url);
    await missingNetwork.getByText(/verified case excerpt could not be displayed/).waitFor();
    assert.equal(await missingNetwork.getByLabel('Inspect bus').isDisabled(), true);
    const fallback = new URL(await missingNetwork.getByRole('link', { name: /Open AEGLab · explore any bus/ }).getAttribute('href'));
    assert.equal(fallback.pathname, '/AEGLab');
    assert.equal(fallback.searchParams.get('case'), 'activsg2000');
    assert.equal(fallback.searchParams.get('bus'), '5375');
    await missingNetwork.waitForFunction(() => !document.querySelector('#study').disabled);
    assert.equal(await missingNetwork.locator('#study option').count(), 7);
    await missingNetwork.close();
    console.log(
      'Study results, monthly recall, image zoom, one-line bus and circuit inspections, fallbacks, desktop and mobile passed.',
    );
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
