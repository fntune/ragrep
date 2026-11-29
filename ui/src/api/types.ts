export interface Embedder {
  provider: string;
  model: string;
  dim: number;
}

export interface Overview {
  status: string;
  generation_id: string | null;
  embedder: Embedder;
  chunks: number;
  records: number;
  indexes: number;
  uptime_sec: number;
  version: string;
  auth_mode: string;
}

export interface IndexInfo {
  id: string;
  connector: string;
  chunks: number;
  records: number;
  last_publish_ms: number | null;
}

export interface Generation {
  id: string;
  created_ms: number;
  active: boolean;
  index_kind: string;
  chunks: { bytes: number; sha256: string; count: number };
  embeddings: { bytes: number; sha256: string; rows: number; dim: number };
  bm25: { bytes: number; sha256: string; n_docs: number };
}

export interface CacheFile {
  kind: string;
  file: string;
  entries: number | null;
  bytes: number;
}

export interface GenerationsResponse {
  generations: Generation[];
  caches: CacheFile[];
}

export interface IndexSource {
  order: number;
  src: string;
  value: string;
  active: boolean;
  note: string;
}

export interface ConfigResponse {
  config: Record<string, any>;
  index_source: IndexSource[];
  providers: Record<string, boolean>;
  auth_mode: string;
  routes: { protected: string[]; public: string[] };
}

export interface Quantiles {
  p50: number;
  p95: number;
  p99?: number;
}

export interface Metrics {
  search_total: { hybrid: number; semantic: number; grep: number; total: number };
  latency_buckets: { le: number; label: string; count: number }[];
  latency_by_mode: { grep: Quantiles; semantic: Quantiles; hybrid: Quantiles };
  errors: { kind: string; count: number }[];
  degraded: { reason: string; count: number }[];
  embed_query: { hit: number; miss: number; coalesced: number; breaker_open: number; error: number };
  embed_latency: { p50: number; p95: number };
  index_chunks: number;
  publisher: {
    pending_total: number;
    pending: { index: string }[];
    enqueued_total: number;
    enqueued: { index: string; count: number }[];
    attempts: { success: number; failure: number; total: number };
    latency: { p50: number; p95: number };
  };
  resilience: {
    request_rejected: { timeout: number; overload: number; total: number };
    embed_breaker_state: number;
    rerank_breaker_state: number;
    embed_inflight: number;
    embed_timeouts: number;
    query_cache_size: number;
    runtime_reloads: number;
  };
}

export interface QueryEvent {
  ts_ms: number;
  query: string;
  mode: string;
  index: string | null;
  hits: number;
  latency_ms: number;
}

export interface SearchResult {
  rank: number;
  id: string;
  index_id: string;
  record_id: string;
  title: string;
  snippet?: string | null;
  content?: string | null;
  score?: number | null;
  dense?: number | null;
  bm25?: number | null;
  rrf?: number | null;
  rerank?: number | null;
  metadata?: Record<string, unknown> | null;
}

export interface SearchResponse {
  query: string;
  mode: string;
  total_matches?: number | null;
  results: SearchResult[];
  has_more: boolean;
  next_cursor?: string | null;
  generation_id?: string | null;
  degraded?: string | null;
}

export interface RecordListResponse {
  index_id: string;
  count: number;
  records: Record<string, any>[] | null;
  offset: number;
  limit: number;
  has_more: boolean;
  skipped: number;
}

export interface SearchParams {
  q: string;
  mode: string;
  index?: string;
  n: number;
  scores?: boolean;
}
