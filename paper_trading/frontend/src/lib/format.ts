// Number and date formatting (en-US numbers, UTC times). Undefined values render as an em dash, never as 0.
const LOCALE = 'en-US'
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
export const DASH = '—'

export function isNum(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v)
}

export function pct(v: number | null | undefined, digits = 2, signed = true): string {
  if (!isNum(v)) return DASH
  return new Intl.NumberFormat(LOCALE, {
    style: 'percent',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
    signDisplay: signed ? 'exceptZero' : 'auto',
  }).format(v)
}

export function usdt(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH
  return `${new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v)} USDT`
}

export function num(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH
  return new Intl.NumberFormat(LOCALE, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(v)
}

export function price(v: number | null | undefined): string {
  if (!isNum(v)) return DASH
  const digits = v >= 1000 ? 2 : v >= 1 ? 4 : 6
  return new Intl.NumberFormat(LOCALE, { maximumFractionDigits: digits }).format(v)
}

export function int(v: number | null | undefined): string {
  if (!isNum(v)) return DASH
  return new Intl.NumberFormat(LOCALE, { maximumFractionDigits: 0 }).format(v)
}

const pad = (n: number) => String(n).padStart(2, '0')

function parse(iso: string | null | undefined): Date | null {
  if (!iso) return null
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? null : d
}

/** UTC timestamp shown as "06 Dec 2026 14:00 UTC" (or "14:00 UTC" without the date). */
export function utc(iso: string | null | undefined, withDate = true): string {
  const d = parse(iso)
  if (!d) return DASH
  const time = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`
  return withDate ? `${day(iso)} ${time} UTC` : `${time} UTC`
}

/** UTC date shown as "06 Dec 2026". */
export function day(iso: string | null | undefined): string {
  const d = parse(iso)
  if (!d) return DASH
  return `${pad(d.getUTCDate())} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`
}

export function duration(seconds: number | null | undefined): string {
  if (!isNum(seconds)) return DASH
  const s = Math.abs(Math.round(seconds))
  const sign = seconds < 0 ? '−' : ''
  if (s < 60) return `${sign}${s} s`
  if (s < 3600) return `${sign}${Math.floor(s / 60)} min ${s % 60} s`
  if (s < 86400) return `${sign}${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`
  return `${sign}${Math.floor(s / 86400)} d ${Math.floor((s % 86400) / 3600)} h`
}

/** Colour by sign. `pctDigits` = decimals shown for a percentage: values that round to zero stay neutral. */
export function signClass(v: number | null | undefined, pctDigits?: number): string {
  if (!isNum(v)) return 'text-foreground'
  const eps = pctDigits === undefined ? 0 : 0.5 * 10 ** -(pctDigits + 2)
  if (Math.abs(v) <= eps) return 'text-foreground'
  return v > 0 ? 'text-long' : 'text-short'
}

/** Axis label for a fraction shown as a percentage: two significant digits, no "-0.0%". */
export function axisPct(v: number): string {
  if (!isNum(v) || v === 0) return '0%'
  return `${Number((v * 100).toPrecision(2))}%`
}
