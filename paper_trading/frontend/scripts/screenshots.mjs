// Real screenshots of the running dashboard (for the documentation and the thesis).
//   node scripts/screenshots.mjs <base-url> <out-dir> [prefix]
// Uses the locally installed Chrome. Nothing is mocked: the pages show what the backend serves.
import { chromium } from '@playwright/test'
import { mkdirSync } from 'node:fs'
import path from 'node:path'

const [base = 'http://127.0.0.1:5180', out = '../docs/screenshots', prefix = ''] = process.argv.slice(2)
mkdirSync(out, { recursive: true })
const browser = await chromium.launch({ channel: 'chrome' })
const page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, colorScheme: 'dark' })
const shots = [
  ['/', 'overview'],
  ['/ranking', 'ranking'],
  ['/portfolio', 'portfolio'],
  ['/trades', 'trades'],
  ['/performance', 'performance'],
  ['/system', 'model-system'],
  ['/configuration', 'configuration'],
]
for (const [route, name] of shots) {
  await page.goto(base + route)
  await page.waitForLoadState('networkidle')
  if (route === '/ranking') {
    await page.getByRole('table', { name: 'Asset ranking' }).getByRole('row').nth(1).click()
    await page.waitForLoadState('networkidle')
  }
  await page.waitForTimeout(400)
  const file = path.join(out, `${prefix}${name}.png`)
  await page.screenshot({ path: file, fullPage: true })
  console.log(file)
}
await page.setViewportSize({ width: 390, height: 844 })
await page.goto(base + '/')
await page.waitForLoadState('networkidle')
await page.screenshot({ path: path.join(out, `${prefix}overview-mobile.png`), fullPage: false })
console.log(path.join(out, `${prefix}overview-mobile.png`))
await browser.close()
