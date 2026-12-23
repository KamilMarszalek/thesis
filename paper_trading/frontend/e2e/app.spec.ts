import { expect, test, type Page } from '@playwright/test'

import type { components } from '../src/api/schema'

// The e2e backend replays 60 hours of a synthetic market from 2026-03-01 00:00 UTC
// (26 assets S00USDT..S25USDT) and serves it read-only at a frozen clock (+5 min), marked as demo data.

async function noConsoleErrors(page: Page) {
  const errors: string[] = []
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(e.message))
  return errors
}

test('overview shows the session status, capital and the latest decision', async ({ page }) => {
  const errors = await noConsoleErrors(page)
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1, name: 'Overview' })).toBeVisible()
  await expect(page.getByTestId('demo')).toHaveText('Demo data')
  await expect(page.getByText('Recorded to')).toContainText('03 Mar 2026 12:00 UTC') // end of the last closed candle
  await expect(page.getByText('started with 10,000', { exact: true })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Latest decision' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Cumulative return' })).toBeVisible()
  expect(errors).toEqual([])
})

test('ranking: 26 scored assets, filter and per-asset history', async ({ page }) => {
  await page.goto('/ranking')
  const table = page.getByRole('table', { name: 'Asset ranking' })
  await expect(table.getByRole('row')).toHaveCount(27)
  await page.getByLabel('Filter assets…').fill('S1')
  await expect(table.getByRole('row')).toHaveCount(11) // S10..S19 + header
  await table.getByRole('row').nth(1).click()
  await expect(page.getByRole('img', { name: /Rank history of S1\dUSDT/ })).toBeVisible()
})

test('portfolio: sleeves, positions and the next-hour target', async ({ page }) => {
  await page.goto('/portfolio')
  await expect(page.getByText('TCN sleeve capital')).toBeVisible()
  const positions = page.getByRole('table', { name: 'TCN sleeve positions' })
  await expect(positions.getByRole('row').nth(1)).toBeVisible()
  await expect(page.getByRole('table', { name: 'Target portfolio' })).toBeVisible()
  await page.getByRole('tab', { name: /Trend sleeve/ }).click()
  await expect(page.getByRole('table', { name: 'Trend sleeve positions' })).toBeVisible()
})

test('trades: orders with a status filter, fills with prices; blocked orders exist', async ({ page }) => {
  await page.goto('/trades')
  await expect(page.getByRole('heading', { level: 1, name: 'Trades' })).toBeVisible()
  await page.getByLabel('Status filter').selectOption('BLOCKED')
  const orders = page.getByRole('table', { name: 'Orders' })
  await expect(orders.getByRole('row').nth(1)).toContainText('blocked')
  await page.getByRole('tab', { name: 'Fills' }).click()
  const fills = page.getByRole('table', { name: 'Fills' })
  await expect(fills.getByRole('row').nth(1)).toContainText('USDT')
})

test('performance: ratios stay empty before 30 days, never zero', async ({ page }) => {
  await page.goto('/performance')
  const table = page.getByRole('table', { name: 'Performance summary' })
  const sharpe = table.getByRole('row').filter({ has: page.getByRole('cell', { name: 'Sharpe', exact: true }) })
  await expect(sharpe.getByRole('cell')).toHaveText(['Sharpe', '—', '—', '—'])
  const days = table.getByRole('row').filter({ has: page.getByRole('cell', { name: 'Days', exact: true }) })
  await expect(days.getByRole('cell')).toHaveText(['Days', '2', '2', '2'])
})

test('model and system: package identity, input shape, recent cycles, event log', async ({ page, request }) => {
  const response = await request.get('/api/v1/model')
  await expect(response).toBeOK()
  const { data: model }: components['schemas']['Envelope_ModelInfo_'] = await response.json()

  await page.goto('/system')
  await expect(page.getByTestId('model-id')).toHaveText(`${model.model_id} v${model.model_version}`)
  await expect(page.getByText(`${model.sequence_length} hours × ${model.num_features} features`)).toBeVisible()
  await expect(page.getByText('untrained, for tests only')).toHaveCount(0) // the real package is not a test model
  await expect(page.getByRole('list', { name: 'Last 48 hourly cycles' }).getByRole('listitem')).toHaveCount(48)
  await expect(page.getByRole('table', { name: 'Event log' }).getByRole('row').nth(1)).toBeVisible()
  await page.goto('/model') // old address still works
  await expect(page).toHaveURL(/\/system$/)
})

test('mobile layout keeps navigation reachable and nothing overflows', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  const nav = page.getByRole('navigation', { name: 'Views (mobile)' })
  await expect(nav).toBeVisible()
  await nav.getByRole('link', { name: 'Ranking' }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Ranking' })).toBeVisible()
  for (const [path, heading] of [
    ['/', 'Overview'],
    ['/ranking', 'Ranking'],
    ['/portfolio', 'Portfolio'],
    ['/trades', 'Trades'],
    ['/performance', 'Performance'],
    ['/system', 'Model & system'],
    ['/configuration', 'Configuration'],
  ] as const) {
    await page.goto(path)
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
    await page.waitForLoadState('networkidle')
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow, `horizontal overflow on ${path}`).toBeLessThanOrEqual(1)
  }
})

test('configuration shows the capital split; a read-only session cannot change it', async ({ page, request }) => {
  const errors = await noConsoleErrors(page)
  await page.goto('/configuration')
  await expect(page.getByRole('heading', { level: 1, name: 'Configuration' })).toBeVisible()
  await expect(page.getByTestId('current-tcn')).toHaveText('66.96%')
  await expect(page.getByTestId('current-trend')).toHaveText('33.04%')
  await expect(page.getByText('default split', { exact: true })).toBeVisible()
  await expect(page.getByText("This database is read-only, so the split can't be changed here.")).toBeVisible()
  await expect(page.getByRole('button', { name: 'Save' })).toHaveCount(0)
  await expect(page.getByRole('table', { name: 'Allocation changes' }).getByRole('row')).toHaveCount(2) // header + default
  const put = await request.put('/api/v1/config/allocation', { data: { tcn_share: 0.5 } })
  expect(put.status()).toBe(409) // forwarded by the proxy, refused by the read-only backend
  expect(errors).toEqual([])
})

test('the API is read-only', async ({ request }) => {
  const r = await request.post('/api/v1/orders', { data: {} })
  expect(r.status()).toBe(405)
  const ready = await request.get('/ready')
  expect(ready.status()).toBe(200)
})
