import type { Live } from "../lib/hooks";

import { Badge, KV, Panel } from "../components";
import { api } from "../api/client";
import { useAsync } from "../lib/hooks";
import { fmtInt } from "../lib/format";

const ENV_VAR: Record<string, string> = {
  voyage: "VOYAGE_API_KEY",
  openai: "OPENAI_API_KEY",
  gemini: "GEMINI_API_KEY",
};

const STATUS_META: Record<string, { c: string; label: string }> = {
  active: { c: "var(--green-500)", label: "active" },
  idle: { c: "var(--fg-4)", label: "idle" },
  "no-key": { c: "var(--red-500)", label: "no key" },
};

export function ProvidersSurface({ live }: { live: Live }) {
  const { data: cfg } = useAsync(() => api.config(), []);
  const ov = live.overview;
  const m = live.metrics;
  const keys = cfg?.providers ?? {};
  const activeProvider = ov?.embedder.provider ?? "";
  const reranker = (cfg?.config?.reranker as { provider?: string; model_name?: string } | undefined) ?? {};
  const rerankDisabled = (reranker.provider ?? "none") === "none";
  const embedBreaker = m?.resilience.embed_breaker_state ?? 0;
  const rerankBreaker = m?.resilience.rerank_breaker_state ?? 0;

  const providers = ["voyage", "openai", "gemini"].map((id) => {
    const isActive = id === activeProvider;
    const hasKey = Boolean(keys[id]);
    const status = isActive ? "active" : hasKey ? "idle" : "no-key";
    return {
      id,
      isActive,
      hasKey,
      status,
      model: isActive ? (ov?.embedder.model ?? null) : null,
      dim: isActive ? (ov?.embedder.dim ?? null) : null,
      env: ENV_VAR[id],
    };
  });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 16 }} className="rg-3col">
        {providers.map((p) => {
          const sm = STATUS_META[p.status];
          return (
            <div
              key={p.id}
              style={{
                background: "var(--color-surface)",
                border: "1px solid var(--line-1)",
                borderRadius: "var(--radius-md)",
                padding: 16,
                display: "flex",
                flexDirection: "column",
                gap: 13,
                borderTop: `2px solid ${sm.c}`,
                opacity: p.status === "no-key" ? 0.78 : 1,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 15, fontWeight: 600, color: "var(--fg-1)" }}>{p.id}</span>
                <Badge mono color={sm.c} bg="var(--bg-3)" dot>{sm.label}</Badge>
              </div>
              <div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--fg-2)" }}>{p.model ?? "—"}</div>
                <div style={{ fontSize: 11, color: "var(--fg-5)", marginTop: 2 }}>embedder{p.dim ? ` · dim ${p.dim}` : ""}</div>
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "7px 10px", background: "var(--bg-0)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-xs)" }}>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-4)" }}>{p.env}</span>
                <span style={{ marginLeft: "auto", fontSize: 11, fontWeight: 600, color: p.hasKey ? "var(--green-400)" : "var(--red-400)" }}>
                  {p.hasKey ? "● set" : "○ missing"}
                </span>
              </div>
              {p.isActive && m ? (
                <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
                  <Stat n={fmtInt(m.embed_query.miss)} l="calls" />
                  <Stat n={`${m.embed_latency.p50}ms`} l="p50" />
                  <Stat n={`${m.embed_latency.p95}ms`} l="p95" />
                  <Stat n={fmtInt(m.embed_query.error)} l="errors" c={m.embed_query.error ? "var(--red-400)" : "var(--fg-1)"} />
                  <Stat n={breakerLabel(embedBreaker)} l="breaker" c={breakerColor(embedBreaker)} />
                </div>
              ) : (
                <div style={{ fontSize: 12, color: "var(--fg-5)", padding: "4px 0" }}>
                  {p.hasKey ? "configured · not the active embedder" : `set ${p.env} to enable`}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 16, alignItems: "start" }} className="rg-2col">
        <Panel
          title="Active embedder · call latency"
          kicker={`${activeProvider}/${ov?.embedder.model ?? ""} · ragrep_embed_query_duration · ${live.on ? "live" : "paused"}`}
          right={<Badge mono color="var(--accent-400)" bg="var(--bg-3)">p95 {m?.embed_latency.p95 ?? 0}ms</Badge>}
        >
          <div style={{ display: "flex", gap: 28, padding: "12px 4px", flexWrap: "wrap" }}>
            <BigStat label="p50" value={`${m?.embed_latency.p50 ?? 0} ms`} color="var(--green-400)" />
            <BigStat label="p95" value={`${m?.embed_latency.p95 ?? 0} ms`} color="var(--accent-400)" />
            <BigStat label="calls (miss)" value={fmtInt(m?.embed_query.miss ?? 0)} color="var(--fg-1)" />
            <BigStat label="cache hit" value={fmtInt(m?.embed_query.hit ?? 0)} color="var(--green-500)" />
            <BigStat label="inflight" value={fmtInt(m?.resilience.embed_inflight ?? 0)} color="var(--fg-1)" />
            <BigStat label="timeouts" value={fmtInt(m?.resilience.embed_timeouts ?? 0)} color={(m?.resilience.embed_timeouts ?? 0) ? "var(--red-400)" : "var(--fg-1)"} />
          </div>
          <p style={{ fontSize: 11, color: "var(--fg-5)", marginTop: 8 }}>
            Latency is the provider round-trip on a cache miss; hits and coalesced waiters make no call.
          </p>
        </Panel>

        <Panel title="Reranker" kicker="config.toml [reranker]">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 14 }}>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 15, color: "var(--fg-2)" }}>{reranker.provider ?? "none"}</span>
            <Badge mono color={rerankDisabled ? "var(--fg-4)" : breakerColor(rerankBreaker)} bg="var(--bg-3)" dot>
              {rerankDisabled ? "disabled" : breakerLabel(rerankBreaker)}
            </Badge>
          </div>
          <KV k="model_name" v={reranker.model_name ?? "—"} />
          <KV k="provider" v={reranker.provider ?? "none"} />
          <KV k="env" v="VOYAGE_API_KEY" />
          <p style={{ fontSize: 12, color: "var(--fg-4)", marginTop: 12, lineHeight: 1.5 }}>
            {rerankDisabled ? "hybrid ranks by dense + BM25 + RRF. " : ""}Set{" "}
            <span style={{ fontFamily: "var(--font-mono)", color: "var(--fg-2)" }}>[reranker] provider = "voyage"</span> to enable Voyage rerank-2.5.
          </p>
        </Panel>
      </div>
    </div>
  );
}

function Stat({ n, l, c = "var(--fg-1)" }: { n: string; l: string; c?: string }) {
  return (
    <div>
      <div className="num" style={{ fontSize: 16, fontWeight: 600, color: c }}>{n}</div>
      <div style={{ fontSize: 10, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".04em" }}>{l}</div>
    </div>
  );
}

function BigStat({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <div>
      <div className="num" style={{ fontSize: 24, fontWeight: 600, color }}>{value}</div>
      <div style={{ fontSize: 11, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".04em", marginTop: 2 }}>{label}</div>
    </div>
  );
}

function breakerLabel(state: number): string {
  if (state === 2) return "open";
  if (state === 1) return "half-open";
  return "closed";
}

function breakerColor(state: number): string {
  if (state === 2) return "var(--red-400)";
  if (state === 1) return "var(--accent-400)";
  return "var(--green-400)";
}
