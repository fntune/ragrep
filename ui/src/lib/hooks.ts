import { useCallback, useEffect, useRef, useState } from "react";

import type { IndexInfo, Metrics, Overview, QueryEvent } from "../api/types";
import { api, ApiError } from "../api/client";

const POLL_MS = 2000;
const SPARK_LEN = 24;

export interface ModeCounts {
  hybrid: number;
  semantic: number;
  grep: number;
}

export interface Live {
  on: boolean;
  /** Last poll error (e.g. 401 before a token is set), else null. */
  error: string | null;
  /** True until the first successful poll completes. */
  loading: boolean;
  uptimeSec: number;
  overview: Overview | null;
  indexes: IndexInfo[];
  metrics: Metrics | null;
  recent: QueryEvent[];
  /** A new recent-query row arrived on the latest tick (drives the row flash). */
  flash: boolean;
  searches: number;
  qps: number;
  p50: number;
  p95: number;
  cacheHit: number;
  errRate: number;
  // The server reports cumulative counters, so the client records their deltas.
  spark: { searches: number[]; p50: number[]; p95: number[]; cache: number[]; err: number[] };
  volumeSeries: ModeCounts[];
}

const EMPTY_LIVE: Live = {
  on: true,
  error: null,
  loading: true,
  uptimeSec: 0,
  overview: null,
  indexes: [],
  metrics: null,
  recent: [],
  flash: false,
  searches: 0,
  qps: 0,
  p50: 0,
  p95: 0,
  cacheHit: 0,
  errRate: 0,
  spark: { searches: [], p50: [], p95: [], cache: [], err: [] },
  volumeSeries: [],
};

function push(arr: number[], v: number): number[] {
  const next = arr.length >= SPARK_LEN ? arr.slice(1) : arr.slice();
  next.push(v);
  return next;
}

function pushVol(arr: ModeCounts[], v: ModeCounts): ModeCounts[] {
  const next = arr.length >= SPARK_LEN ? arr.slice(1) : arr.slice();
  next.push(v);
  return next;
}

function cacheHitRate(m: Metrics): number {
  const e = m.embed_query;
  const denom = e.hit + e.miss + e.coalesced;
  return denom > 0 ? e.hit / denom : 0;
}

function errorRate(m: Metrics): number {
  const errs = m.errors.reduce((s, x) => s + x.count, 0);
  return m.search_total.total > 0 ? errs / m.search_total.total : 0;
}

export function useLive(on: boolean, token: string): Live {
  const [live, setLive] = useState<Live>(EMPTY_LIVE);
  const prevTotal = useRef<number | null>(null);
  const prevMode = useRef<ModeCounts | null>(null);
  const prevTopTs = useRef<number | null>(null);
  const indexesLoaded = useRef(false);

  useEffect(() => {
    setLive((l) => ({ ...l, on }));
  }, [on]);

  useEffect(() => {
    const iv = setInterval(() => setLive((l) => ({ ...l, uptimeSec: l.uptimeSec + 1 })), 1000);
    return () => clearInterval(iv);
  }, []);

  useEffect(() => {
    // Token change invalidates cross-tick memory (scope/identity may differ).
    indexesLoaded.current = false;
    prevTotal.current = null;
    prevMode.current = null;
    let cancelled = false;

    async function tick() {
      try {
        const [overview, metrics, recent] = await Promise.all([
          api.overview(),
          api.metrics(),
          api.recentQueries(20),
        ]);
        if (cancelled) return;
        if (!indexesLoaded.current) {
          indexesLoaded.current = true;
          api
            .indexes()
            .then((ix) => !cancelled && setLive((l) => ({ ...l, indexes: ix })))
            .catch(() => {});
        }

        const total = metrics.search_total.total;
        const qps =
          prevTotal.current != null ? Math.max(0, (total - prevTotal.current) / (POLL_MS / 1000)) : 0;
        prevTotal.current = total;

        const m = metrics.search_total;
        const pm = prevMode.current;
        const volDelta: ModeCounts | null = pm
          ? {
              hybrid: Math.max(0, m.hybrid - pm.hybrid),
              semantic: Math.max(0, m.semantic - pm.semantic),
              grep: Math.max(0, m.grep - pm.grep),
            }
          : null;
        prevMode.current = { hybrid: m.hybrid, semantic: m.semantic, grep: m.grep };

        const topTs = recent[0]?.ts_ms ?? null;
        const flash = topTs != null && topTs !== prevTopTs.current;
        prevTopTs.current = topTs;

        const p50 = metrics.latency_by_mode.hybrid.p50;
        const p95 = metrics.latency_by_mode.hybrid.p95;
        const cacheHit = cacheHitRate(metrics);
        const errRate = errorRate(metrics);

        setLive((l) => ({
          ...l,
          error: null,
          loading: false,
          overview,
          metrics,
          recent,
          flash,
          searches: total,
          qps,
          p50,
          p95,
          cacheHit,
          errRate,
          uptimeSec: Math.max(l.uptimeSec, overview.uptime_sec),
          spark: {
            searches: push(l.spark.searches, total),
            p50: push(l.spark.p50, p50),
            p95: push(l.spark.p95, p95),
            cache: push(l.spark.cache, cacheHit * 100),
            err: push(l.spark.err, errRate * 100),
          },
          volumeSeries: volDelta ? pushVol(l.volumeSeries, volDelta) : l.volumeSeries,
        }));
      } catch (e) {
        if (cancelled) return;
        const msg = e instanceof ApiError ? `${e.status}: ${e.message}` : String(e);
        setLive((l) => ({ ...l, error: msg, loading: false, flash: false }));
      }
    }

    tick();
    if (!on) {
      return () => {
        cancelled = true;
      };
    }
    const iv = setInterval(tick, POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(iv);
    };
  }, [on, token]);

  return live;
}

export function useAsync<T>(
  fn: () => Promise<T>,
  deps: unknown[],
): { data: T | null; error: string | null; loading: boolean; reload: () => void } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [nonce, setNonce] = useState(0);
  const reload = useCallback(() => setNonce((n) => n + 1), []);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    fn()
      .then((d) => !cancelled && setData(d))
      .catch(
        (e) => !cancelled && setError(e instanceof ApiError ? `${e.status}: ${e.message}` : String(e)),
      )
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce]);

  return { data, error, loading, reload };
}
