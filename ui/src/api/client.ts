import type {
  ConfigResponse,
  GenerationsResponse,
  IndexInfo,
  Metrics,
  Overview,
  QueryEvent,
  RecordListResponse,
  SearchParams,
  SearchResponse,
} from "./types";

const TOKEN_KEY = "ragrep_token";

export function getToken(): string {
  try {
    return localStorage.getItem(TOKEN_KEY) ?? "";
  } catch {
    return "";
  }
}

export function setToken(token: string): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* private-mode / disabled storage — token simply won't persist */
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function readError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body && typeof body.error === "string") return body.error;
  } catch {}
  return res.statusText || `HTTP ${res.status}`;
}

async function request<T>(path: string, method: "GET" | "POST" = "GET"): Promise<T> {
  const res = await fetch(path, { method, headers: authHeaders() });
  if (!res.ok) throw new ApiError(res.status, await readError(res));
  return (await res.json()) as T;
}

function qs(params: Record<string, string | number | boolean | undefined>): string {
  const parts: string[] = [];
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === "") continue;
    parts.push(`${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`);
  }
  return parts.join("&");
}

export const api = {
  overview: () => request<Overview>("/admin/overview"),
  indexes: () => request<IndexInfo[]>("/admin/indexes"),
  generations: () => request<GenerationsResponse>("/admin/generations"),
  config: () => request<ConfigResponse>("/admin/config"),
  metrics: () => request<Metrics>("/admin/metrics"),
  recentQueries: (limit = 50) => request<QueryEvent[]>(`/admin/queries/recent?limit=${limit}`),
  reload: () => request<{ status: string; runtime: unknown }>("/knowledge/reload", "POST"),
  activate: (id: string) =>
    request<{ status: string; activated: string }>(
      `/admin/generations/${encodeURIComponent(id)}/activate`,
      "POST",
    ),
  search: (p: SearchParams) =>
    request<SearchResponse>(
      `/search?${qs({ q: p.q, mode: p.mode, index: p.index, n: p.n, scores: p.scores ?? true })}`,
    ),
  records: (indexId: string, opts: { limit?: number; offset?: number } = {}) =>
    request<RecordListResponse>(
      `/knowledge/records/${encodeURIComponent(indexId)}?${qs({
        limit: opts.limit ?? 200,
        offset: opts.offset ?? 0,
      })}`,
    ),
};
