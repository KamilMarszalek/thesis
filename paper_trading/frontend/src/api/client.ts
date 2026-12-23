// Typed read-only client. Types come from the backend's OpenAPI schema (npm run gen:api).
import { useQuery } from '@tanstack/react-query'
import type { components, paths } from './schema'

export type Schemas = components['schemas']
type GetPath = { [P in keyof paths]: paths[P] extends { get: unknown } ? P : never }[keyof paths]
type GetOk<P extends GetPath> = paths[P] extends {
  get: { responses: { 200: { content: { 'application/json': infer R } } } }
}
  ? R
  : never
/** The endpoint's own query parameters; `undefined` for an endpoint that takes none. */
type GetQuery<P extends GetPath> = paths[P] extends { get: { parameters: { query?: infer Q } } } ? Q : never

export const POLL_MS = 15_000

export class ApiError extends Error {
  readonly status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

export async function apiGet<P extends GetPath>(path: P, query?: GetQuery<P>, signal?: AbortSignal): Promise<GetOk<P>> {
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(query ?? {}))
    if (v !== undefined && v !== null && v !== '') params.set(k, String(v))
  const url = params.size ? `${path}?${params}` : path
  let response: Response
  try {
    response = await fetch(url, { signal, headers: { Accept: 'application/json' } })
  } catch (e) {
    if ((e as Error).name === 'AbortError') throw e
    throw new ApiError(0, 'The backend is not reachable.')
  }
  if (!response.ok) {
    throw new ApiError(response.status, `The backend answered ${response.status} for ${path}.`)
  }
  return (await response.json()) as GetOk<P>
}

type PutPath = { [P in keyof paths]: paths[P] extends { put: unknown } ? P : never }[keyof paths]
type PutIo<P extends PutPath> = paths[P] extends {
  put: {
    requestBody: { content: { 'application/json': infer B } }
    responses: { 200: { content: { 'application/json': infer R } } }
  }
}
  ? { body: B; result: R }
  : never

/** The API's only write: settings (PUT). Errors carry the backend's explanation. */
export async function apiPut<P extends PutPath>(path: P, body: PutIo<P>['body']): Promise<PutIo<P>['result']> {
  let response: Response
  try {
    response = await fetch(path, {
      method: 'PUT',
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
  } catch {
    throw new ApiError(0, 'The backend is not reachable.')
  }
  if (!response.ok) {
    const detail = await response.json().then(
      (j: { detail?: unknown }) => j.detail,
      () => undefined,
    )
    throw new ApiError(
      response.status,
      typeof detail === 'string' ? detail : `The backend answered ${response.status}.`,
    )
  }
  return (await response.json()) as PutIo<P>['result']
}

export function useApi<P extends GetPath>(
  path: P,
  query?: GetQuery<P>,
  options?: { poll?: number | false; enabled?: boolean },
) {
  return useQuery({
    queryKey: [path, query ?? {}],
    queryFn: ({ signal }) => apiGet(path, query, signal),
    refetchInterval: options?.poll === false ? false : (options?.poll ?? POLL_MS),
    enabled: options?.enabled ?? true,
    placeholderData: (prev) => prev,
  })
}
