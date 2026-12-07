import { describe, expect, it } from 'vitest'
import { axisPct, DASH, day, duration, int, num, pct, price, signClass, usdt, utc } from './format'

describe('formatting', () => {
  it('shows undefined values as a dash, never as zero', () => {
    for (const f of [pct, usdt, num, price, int, duration]) {
      expect(f(null)).toBe(DASH)
      expect(f(undefined)).toBe(DASH)
      expect(f(Number.NaN)).toBe(DASH)
      expect(f(Number.POSITIVE_INFINITY)).toBe(DASH)
    }
    expect(utc(null)).toBe(DASH)
    expect(utc('not a date')).toBe(DASH)
    expect(day('not a date')).toBe(DASH)
  })

  it('keeps a real zero as zero', () => {
    expect(pct(0)).toBe('0.00%')
    expect(usdt(0)).toBe('0.00 USDT')
  })

  it('formats signed percentages', () => {
    expect(pct(0.0123)).toBe('+1.23%')
    expect(pct(-0.0046)).toBe('-0.46%')
    expect(pct(0.627, 1, false)).toBe('62.7%')
  })

  it('formats money and prices', () => {
    expect(usdt(9954.4)).toBe('9,954.40 USDT')
    expect(usdt(12345.678)).toBe('12,345.68 USDT')
    expect(price(0.0123456)).toBe('0.012346')
    expect(price(77522.6)).toBe('77,522.6')
  })

  it('renders timestamps in UTC whatever the browser time zone', () => {
    expect(utc('2026-10-31T23:00:00Z')).toBe('31 Oct 2026 23:00 UTC')
    expect(utc('2026-11-01T00:00:00+01:00')).toBe('31 Oct 2026 23:00 UTC')
    expect(utc('2026-10-31T23:00:00Z', false)).toBe('23:00 UTC')
    expect(day('2026-12-06T17:00:00Z')).toBe('06 Dec 2026')
  })

  it('formats durations', () => {
    expect(duration(42)).toBe('42 s')
    expect(duration(125)).toBe('2 min 5 s')
    expect(duration(3 * 3600 + 120)).toBe('3 h 2 min')
    expect(duration(35 * 86400 + 13 * 3600)).toBe('35 d 13 h')
    expect(duration(-30)).toBe('−30 s')
  })

  it('colours by sign', () => {
    expect(signClass(0.1)).toBe('text-long')
    expect(signClass(-0.1)).toBe('text-short')
    expect(signClass(0)).toBe('text-foreground')
    expect(signClass(null)).toBe('text-foreground')
  })

  it('keeps values that round to zero neutral', () => {
    expect(signClass(-2.7e-6, 2)).toBe('text-foreground') // shown as 0.00%
    expect(signClass(-6e-5, 2)).toBe('text-short') // shown as -0.01%
    expect(signClass(4e-6, 3)).toBe('text-foreground')
  })

  it('labels percentage axes without "-0.0%"', () => {
    expect(axisPct(0)).toBe('0%')
    expect(axisPct(-0.0000274)).toBe('-0.0027%')
    expect(axisPct(0.217)).toBe('22%')
    expect(axisPct(-0.05)).toBe('-5%')
  })
})
