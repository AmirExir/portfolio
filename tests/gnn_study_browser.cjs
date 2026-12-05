/* Verify the public GNN study with the same Playwright installation as the portfolio suite. */
const assert = require('node:assert/strict');
const { chromium } = require(process.env.PORTFOLIO_PLAYWRIGHT_MODULE || 'playwright');

(async () => {
  const url = process.env.GNN_STUDY_PREVIEW || 'http://127.0.0.1:8642/gnn-study.html';
  const browser = await chromium.launch({
    executablePath: process.env.PORTFOLIO_BROWSER_EXECUTABLE || undefined,
  });
  try {
    for (const width of [390, 1280]) {
      const page = await browser.newPage({ viewport: { width, height: 900 } });
      const errors = [];
      page.on('pageerror', (err) => errors.push(err.message));
      await page.goto(url);
      const picker = page.locator('#study');
      await page.waitForFunction(() => !document.querySelector('#study').disabled);
      assert.equal(await picker.locator('option').count(), 6);
      assert.match(await page.locator('#study-panel tr').nth(1).innerText(), /10 \/ 12\s+288\s+2/);
      await picker.selectOption('tx_voltage');
      assert.match(await page.locator('#study-panel table').innerText(), /464 \/ 481\s+928\s+17/);
      await page.reload();
      await page.waitForFunction(() => document.querySelector('#study').value === 'tx_voltage');
      await picker.selectOption('stability');
      assert.match(await page.locator('#study-panel').innerText(), /3.43% at 0.647 Hz/);
      await page.locator('.chart-data summary').click();
      assert.equal(await page.locator('#monthly-table tbody tr').count(), 12);
      assert.equal(await page.locator('#monthly-chart canvas').count(), 1);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
      assert.equal(overflow, false, 'Page must fit the viewport');
      await page.locator('.chart-data summary').click();
      await picker.selectOption('tx_thermal');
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
    console.log(
      'GNN study selection, numeric counts, monthly chart/table, fallback, desktop and mobile passed.',
    );
  } finally {
    await browser.close();
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
