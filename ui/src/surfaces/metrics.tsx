import type { Live } from "../lib/hooks";
import type { Metrics } from "../api/types";

import { Badge, Donut, MeterRow, Panel } from "../components";
import { fmtInt, fmtPct, MODE_COLOR } from "../lib/format";

export function MetricsSurface({ live }: { live: Live }) {
  const m = live.metrics;
  if (!m) {
    return <Panel title="Query Metrics" kicker="loading">Waiting for the first metrics poll…</Panel>;
  }
  const totalSearch = m.search_total.total;
  const totalErr = m.errors.reduce((s, e) => s + e.count, 0);
  const totalDegraded = m.degraded.reduce((s, d) => s + d.count, 0);
  const emb = m.embed_query;
  const embTot = emb.hit + emb.miss + emb.coalesced + emb.breaker_open + emb.error;
  const maxBucket = Math.max(1, ...m.latency_buckets.map((b) => b.count));
  const pendingIndexes = m.publisher.pending.map((p) => p.index).join(", ") || "none";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: 12 }}>
        <Counter label="ragrep_search_total" value={fmtInt(totalSearch)} sub="all modes" accent="var(--accent-500)" />
        <Counter
          label="search_errors_total"
          value={fmtInt(totalErr)}
          sub={totalSearch ? fmtPct(totalErr / totalSearch, 2) + " rate" : "—"}
          accent="var(--red-500)"
        />
        <Counter
          label="embed_query hit"
          value={embTot ? fmtPct(emb.hit / embTot, 1) : "—"}
          sub={`${fmtInt(emb.hit)} hits`}
          accent="var(--green-500)"
        />
        <Counter label="search_degraded_total" value={fmtInt(totalDegraded)} sub="bm25 / rrf fallback" accent="var(--accent-400)" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: 16 }} className="rg-2col">
        <Panel
          title="Latency distribution"
          kicker="ragrep_search_duration_seconds · histogram buckets"
          right={
            <div style={{ display: "flex", gap: 14, fontSize: 11 }}>
              <span style={{ color: "var(--fg-3)" }}>
                p50 <b className="num" style={{ color: "var(--green-400)" }}>{m.latency_by_mode.hybrid.p50}ms</b>
              </span>
              <span style={{ color: "var(--fg-3)" }}>
                p95 <b className="num" style={{ color: "var(--accent-400)" }}>{m.latency_by_mode.hybrid.p95}ms</b>
              </span>
              <span style={{ color: "var(--fg-3)" }}>
                p99 <b className="num" style={{ color: "var(--red-400)" }}>{m.latency_by_mode.hybrid.p99 ?? 0}ms</b>
              </span>
            </div>
          }
        >
          {m.latency_buckets.length === 0 ? (
            <div style={{ color: "var(--fg-5)", fontSize: 12, padding: "8px 10px" }}>No searches recorded yet.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              {m.latency_buckets.map((b) => {
                const hot = b.le > 0.25;
                return (
                  <MeterRow
                    key={b.label}
                    mono
                    label={"≤ " + b.label}
                    value={b.count}
                    max={maxBucket}
                    color={hot ? "var(--accent-400)" : "var(--green-500)"}
                    trackTint={hot ? "rgba(20, 184, 166,0.10)" : "rgba(34, 197, 94,0.10)"}
                  />
                );
              })}
            </div>
          )}
        </Panel>

        <Panel title="Volume by mode" kicker="ragrep_search_total{mode}">
          <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
            <Donut
              size={132}
              thickness={18}
              segments={[
                { value: m.search_total.hybrid, color: MODE_COLOR.hybrid },
                { value: m.search_total.semantic, color: MODE_COLOR.semantic },
                { value: m.search_total.grep, color: "var(--fg-4)" },
              ]}
              center={
                <>
                  <span className="num" style={{ fontSize: 22, fontWeight: 700, color: "var(--fg-1)" }}>
                    {(totalSearch / 1000).toFixed(1)}k
                  </span>
                  <span style={{ fontSize: 10, color: "var(--fg-5)" }}>queries</span>
                </>
              }
            />
            <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 8 }}>
              {(["hybrid", "semantic", "grep"] as const).map((mode) => (
                <div key={mode} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 7, fontSize: 12, color: "var(--fg-2)" }}>
                    <span style={{ width: 9, height: 9, borderRadius: 2, background: mode === "grep" ? "var(--fg-4)" : MODE_COLOR[mode] }} />
                    {mode}
                  </span>
                  <span style={{ display: "flex", gap: 8, alignItems: "baseline" }}>
                    <span className="num" style={{ fontSize: 13, color: "var(--fg-1)", fontWeight: 600 }}>
                      {fmtInt(m.search_total[mode])}
                    </span>
                    <span className="num" style={{ fontSize: 11, color: "var(--fg-5)", width: 36, textAlign: "right" }}>
                      {totalSearch ? fmtPct(m.search_total[mode] / totalSearch, 0) : "0%"}
                    </span>
                  </span>
                </div>
              ))}
            </div>
          </div>
        </Panel>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 }} className="rg-3col">
        <Panel title="Latency by mode" kicker="p50 / p95 / p99 ms">
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr>
                {["mode", "p50", "p95", "p99"].map((h, i) => (
                  <th key={h} style={{ textAlign: i ? "right" : "left", padding: "4px 0 8px", fontSize: 10, textTransform: "uppercase", letterSpacing: ".06em", color: "var(--fg-5)" }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(["grep", "semantic", "hybrid"] as const).map((mode) => {
                const l = m.latency_by_mode[mode];
                return (
                  <tr key={mode} style={{ borderTop: "1px solid var(--line-1)" }}>
                    <td style={{ padding: "9px 0" }}>
                      <Badge mono color={mode === "grep" ? "var(--fg-3)" : MODE_COLOR[mode]} bg="var(--bg-3)">{mode}</Badge>
                    </td>
                    <td className="num" style={{ textAlign: "right", color: "var(--fg-2)" }}>{l.p50}</td>
                    <td className="num" style={{ textAlign: "right", color: "var(--fg-2)" }}>{l.p95}</td>
                    <td className="num" style={{ textAlign: "right", color: "var(--accent-400)", fontWeight: 600 }}>{l.p99 ?? 0}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </Panel>

        <Panel title="Errors by kind" kicker="ragrep_search_errors_total{kind}">
          {m.errors.length === 0 ? (
            <div style={{ color: "var(--fg-5)", fontSize: 12 }}>No errors recorded.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
              {m.errors.map((e) => (
                <MeterRow
                  key={e.kind}
                  mono
                  label={e.kind}
                  value={e.count}
                  max={Math.max(1, ...m.errors.map((x) => x.count))}
                  color="var(--red-500)"
                  trackTint="rgba(239, 68, 68,0.10)"
                  valueText={fmtInt(e.count)}
                />
              ))}
            </div>
          )}
        </Panel>

        <Panel title="Query embed cache" kicker="ragrep_embed_query_total{outcome}">
          <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
            <Donut
              size={96}
              thickness={14}
              segments={[
                { value: emb.hit, color: "var(--green-500)" },
                { value: emb.miss, color: "var(--accent-400)" },
                { value: emb.coalesced, color: "var(--accent-600)" },
                { value: emb.breaker_open, color: "var(--fg-4)" },
                { value: emb.error, color: "var(--red-500)" },
              ]}
              center={
                <span className="num" style={{ fontSize: 16, fontWeight: 700, color: "var(--green-400)" }}>
                  {embTot ? fmtPct(emb.hit / embTot, 0) : "—"}
                </span>
              }
            />
            <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 7 }}>
              {([
                ["hit", emb.hit, "var(--green-500)"],
                ["miss", emb.miss, "var(--accent-400)"],
                ["coalesced", emb.coalesced, "var(--accent-600)"],
                ["breaker_open", emb.breaker_open, "var(--fg-4)"],
                ["error", emb.error, "var(--red-500)"],
              ] as const).map(([k, v, c]) => (
                <div key={k} style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                  <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--fg-3)" }}>
                    <span style={{ width: 8, height: 8, borderRadius: 2, background: c }} />
                    {k}
                  </span>
                  <span className="num" style={{ color: "var(--fg-1)", fontWeight: 600 }}>{fmtInt(v)}</span>
                </div>
              ))}
            </div>
          </div>
        </Panel>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }} className="rg-2col">
        <Panel
          title="Publisher"
          kicker="ragrep_publish_*"
          right={
            <Badge
              mono
              color={m.publisher.pending_total ? "var(--accent-400)" : "var(--green-400)"}
              bg="var(--bg-3)"
              dot
            >
              {m.publisher.pending_total ? `${m.publisher.pending_total} pending` : "idle"}
            </Badge>
          }
        >
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 12 }} className="rg-3col">
            <MiniStat label="enqueued" value={fmtInt(m.publisher.enqueued_total)} />
            <MiniStat label="success" value={fmtInt(m.publisher.attempts.success)} color="var(--green-400)" />
            <MiniStat label="failure" value={fmtInt(m.publisher.attempts.failure)} color={m.publisher.attempts.failure ? "var(--red-400)" : "var(--fg-1)"} />
            <MiniStat label="p95" value={`${m.publisher.latency.p95}ms`} color="var(--accent-400)" />
          </div>
          <div style={{ marginTop: 12, fontSize: 12, color: "var(--fg-4)", minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
            pending indexes: <span style={{ fontFamily: "var(--font-mono)", color: "var(--fg-2)" }}>{pendingIndexes}</span>
          </div>
        </Panel>

        <Panel title="Resilience" kicker="breakers · rejects · reloads">
          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 12 }} className="rg-3col">
            <MiniStat
              label="embed breaker"
              value={breakerLabel(m.resilience.embed_breaker_state)}
              color={breakerColor(m.resilience.embed_breaker_state)}
            />
            <MiniStat
              label="rerank breaker"
              value={breakerLabel(m.resilience.rerank_breaker_state)}
              color={breakerColor(m.resilience.rerank_breaker_state)}
            />
            <MiniStat label="rejects" value={fmtInt(m.resilience.request_rejected.total)} color={m.resilience.request_rejected.total ? "var(--red-400)" : "var(--fg-1)"} />
            <MiniStat label="reloads" value={fmtInt(m.resilience.runtime_reloads)} />
          </div>
          <div style={{ display: "flex", gap: 14, marginTop: 12, flexWrap: "wrap", fontSize: 12, color: "var(--fg-4)" }}>
            <span>inflight embeds <b className="num" style={{ color: "var(--fg-2)" }}>{fmtInt(m.resilience.embed_inflight)}</b></span>
            <span>embed timeouts <b className="num" style={{ color: m.resilience.embed_timeouts ? "var(--red-400)" : "var(--fg-2)" }}>{fmtInt(m.resilience.embed_timeouts)}</b></span>
            <span>query cache <b className="num" style={{ color: "var(--fg-2)" }}>{fmtInt(m.resilience.query_cache_size)}</b></span>
          </div>
        </Panel>
      </div>
    </div>
  );
}

function Counter({ label, value, sub, accent }: { label: string; value: string; sub: string; accent: string }) {
  return (
    <div
      style={{
        background: "var(--color-surface)",
        border: "1px solid var(--line-1)",
        borderRadius: "var(--radius-md)",
        padding: 14,
        borderTop: `2px solid ${accent}`,
      }}
    >
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-4)", marginBottom: 8, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
        {label}
      </div>
      <div className="num" style={{ fontSize: 24, fontWeight: 600, color: "var(--fg-1)", lineHeight: 1 }}>{value}</div>
      <div style={{ fontSize: 11, color: "var(--fg-5)", marginTop: 6 }}>{sub}</div>
    </div>
  );
}

function MiniStat({ label, value, color = "var(--fg-1)" }: { label: string; value: string; color?: string }) {
  return (
    <div style={{ minWidth: 0 }}>
      <div className="num" style={{ fontSize: 18, fontWeight: 600, color, lineHeight: 1.1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{value}</div>
      <div style={{ fontSize: 10, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".04em", marginTop: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{label}</div>
    </div>
  );
}

function breakerLabel(state: number): string {
  if (state === 2) return "open";
  if (state === 1) return "half";
  return "closed";
}

function breakerColor(state: number): string {
  if (state === 2) return "var(--red-400)";
  if (state === 1) return "var(--accent-400)";
  return "var(--green-400)";
}

export type { Metrics };
