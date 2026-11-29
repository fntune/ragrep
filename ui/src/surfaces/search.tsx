import { useEffect, useMemo, useState } from "react";

import type { ReactNode } from "react";
import type { Live } from "../lib/hooks";
import type { RecordListResponse, SearchResponse, SearchResult } from "../api/types";

import { api } from "../api/client";
import { Badge, ConnectorPill, KV, Panel, Segmented } from "../components";

const selectStyle: React.CSSProperties = {
  height: 26,
  padding: "0 8px",
  background: "var(--bg-2)",
  border: "1px solid var(--line-1)",
  borderRadius: "var(--radius-md)",
  color: "var(--fg-2)",
  fontFamily: "var(--font-mono)",
  fontSize: 12,
  cursor: "pointer",
  outline: "none",
};

export function SearchSurface({ live }: { live: Live }) {
  const indexes = live.indexes;
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [scope, setScope] = useState("all");
  const [n, setN] = useState(10);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const cli = useMemo(() => {
    const submitted = result?.query ?? query;
    return (
      `ragrep "${submitted}"` +
      (mode !== "hybrid" ? ` -m ${mode}` : "") +
      (scope !== "all" ? ` --index ${scope}` : "") +
      (n !== 10 ? ` -n ${n}` : "") +
      (mode !== "grep" ? " --scores" : "")
    );
  }, [result, query, mode, scope, n]);

  async function run() {
    const q = query.trim();
    if (!q) return;
    setRunning(true);
    setError(null);
    try {
      const res = await api.search({ q, mode, index: scope === "all" ? undefined : scope, n, scores: true });
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setResult(null);
    } finally {
      setRunning(false);
    }
  }

  const hits = result?.results ?? [];
  // The response always carries a `rerank` field (0.0 when the reranker is off),
  // so presence is not the signal — a non-zero score is. Mirrors [reranker] provider="none".
  const reranked = hits.some((h) => h.rerank != null && h.rerank > 0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div
        style={{
          background: "var(--color-surface)",
          border: "1px solid var(--line-1)",
          borderRadius: "var(--radius-md)",
          padding: 16,
          display: "flex",
          flexDirection: "column",
          gap: 14,
        }}
      >
        <div style={{ display: "flex", gap: 10 }}>
          <div style={{ flex: 1, position: "relative", display: "flex", alignItems: "center" }}>
            <span style={{ position: "absolute", left: 14, color: "var(--green-500)", fontFamily: "var(--font-mono)", fontSize: 14, pointerEvents: "none" }}>$</span>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && run()}
              placeholder="search your knowledge base…"
              spellCheck={false}
              style={{
                width: "100%",
                height: 44,
                padding: "0 14px 0 34px",
                background: "var(--bg-0)",
                border: "1px solid var(--line-1)",
                borderRadius: "var(--radius-md)",
                color: "var(--fg-1)",
                fontFamily: "var(--font-mono)",
                fontSize: 14,
                outline: "none",
              }}
            />
          </div>
          <button
            onClick={run}
            style={{
              height: 44,
              padding: "0 22px",
              border: 0,
              borderRadius: "var(--radius-md)",
              cursor: "pointer",
              background: "var(--color-primary)",
              color: "var(--color-on-primary)",
              fontFamily: "inherit",
              fontSize: 14,
              fontWeight: 600,
              whiteSpace: "nowrap",
            }}
          >
            {running ? "…" : "Search"}
          </button>
        </div>
        <div style={{ display: "flex", gap: 18, alignItems: "center", flexWrap: "wrap" }}>
          <Field label="mode">
            <Segmented size="sm" value={mode} onChange={setMode} options={["grep", "semantic", "hybrid"]} />
          </Field>
          <Field label="index">
            <select value={scope} onChange={(e) => setScope(e.target.value)} style={selectStyle}>
              <option value="all">all indexes</option>
              {indexes.map((ix) => (
                <option key={ix.id} value={ix.id}>{ix.id}</option>
              ))}
            </select>
          </Field>
          <Field label="top-n">
            <select value={n} onChange={(e) => setN(Number(e.target.value))} style={selectStyle}>
              {[5, 10, 20, 50].map((x) => (
                <option key={x} value={x}>{x}</option>
              ))}
            </select>
          </Field>
          <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 10, fontSize: 12, color: "var(--fg-4)" }}>
            <span>{hits.length} results</span>
            {result?.degraded && (
              <Badge color="var(--accent-400)" bg="rgba(20, 184, 166,0.12)">degraded: {result.degraded}</Badge>
            )}
          </div>
        </div>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            padding: "9px 12px",
            background: "var(--bg-0)",
            border: "1px solid var(--line-1)",
            borderRadius: "var(--radius-md)",
            fontFamily: "var(--font-mono)",
            fontSize: 12,
          }}
        >
          <span style={{ color: "var(--green-500)" }}>$</span>
          <span style={{ color: "var(--fg-2)" }}>{cli}</span>
        </div>
      </div>

      <ScoreLegend mode={mode} reranked={reranked} />

      {error && (
        <div style={{ padding: 16, border: "1px solid var(--red-700)", borderRadius: "var(--radius-md)", color: "var(--red-400)", fontFamily: "var(--font-mono)", fontSize: 13 }}>
          {error}
        </div>
      )}

      <div style={{ display: "flex", flexDirection: "column", gap: 10, opacity: running ? 0.5 : 1, transition: "opacity 150ms" }}>
        {!result && !error && (
          <div style={{ padding: 40, textAlign: "center", color: "var(--fg-4)", border: "1px dashed var(--line-2)", borderRadius: "var(--radius-md)" }}>
            Run a query to see ranked results with the score breakdown.
          </div>
        )}
        {result && hits.length === 0 && (
          <div style={{ padding: 40, textAlign: "center", color: "var(--fg-4)", border: "1px dashed var(--line-2)", borderRadius: "var(--radius-md)" }}>
            No matches for <b style={{ fontFamily: "var(--font-mono)" }}>{result.query}</b>.
          </div>
        )}
        {hits.map((h) => (
          <ResultRow key={h.id} hit={h} mode={mode} reranked={reranked} />
        ))}
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
      <span style={{ fontSize: 11, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".06em" }}>{label}</span>
      {children}
    </label>
  );
}

function ScoreLegend({ mode, reranked }: { mode: string; reranked: boolean }) {
  return (
    <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
      <span style={{ fontSize: 11, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".06em" }}>score fields</span>
      {mode === "grep" && <Badge color="var(--fg-3)" bg="var(--bg-3)">none · exact substring</Badge>}
      {mode === "semantic" && <Badge mono color="var(--green-400)" bg="var(--bg-3)" dot>score · cosine</Badge>}
      {mode === "hybrid" && (
        <>
          {reranked && <Badge mono color="var(--accent-500)" bg="var(--bg-3)" dot>rerank</Badge>}
          <Badge mono color="var(--accent-400)" bg="var(--bg-3)" dot>rrf</Badge>
          <Badge mono color="var(--green-400)" bg="var(--bg-3)" dot>dense</Badge>
          <Badge mono color="var(--fg-3)" bg="var(--bg-3)" dot>bm25</Badge>
          <span style={{ fontSize: 11, color: "var(--fg-5)" }}>
            fused by Reciprocal Rank Fusion · reranker {reranked ? "on" : "off"}
          </span>
        </>
      )}
    </div>
  );
}

function ResultRow({ hit, mode, reranked }: { hit: SearchResult; mode: string; reranked: boolean }) {
  const c = hit.index_id === "help-videos" ? "var(--red-500)" : "var(--accent-500)";
  const bars: { k: string; v: string; pct: number; color: string }[] = [];
  if (mode === "hybrid") {
    if (reranked && hit.rerank != null) bars.push({ k: "rerank", v: hit.rerank.toFixed(2), pct: hit.rerank * 100, color: "var(--accent-500)" });
    if (hit.rrf != null) bars.push({ k: "rrf", v: hit.rrf.toFixed(4), pct: (hit.rrf / 0.035) * 100, color: "var(--accent-400)" });
    if (hit.dense != null) bars.push({ k: "dense", v: hit.dense.toFixed(3), pct: hit.dense * 100, color: "var(--green-500)" });
    if (hit.bm25 != null) bars.push({ k: "bm25", v: hit.bm25.toFixed(1), pct: (hit.bm25 / 25) * 100, color: "var(--fg-3)" });
  } else if (mode === "semantic" && hit.score != null) {
    bars.push({ k: "score", v: hit.score.toFixed(3), pct: hit.score * 100, color: "var(--green-500)" });
  }
  const snippet = hit.snippet ?? hit.content ?? "";
  return (
    <div style={{ background: "var(--color-surface)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 14, display: "flex", gap: 14 }}>
      <div className="num" style={{ fontSize: 13, fontWeight: 700, color: c, width: 26, flexShrink: 0, fontFamily: "var(--font-mono)", paddingTop: 1 }}>
        [{hit.rank}]
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 6, flexWrap: "wrap" }}>
          <Badge mono color={c} bg="var(--bg-3)" dot>{hit.index_id}</Badge>
          <span style={{ fontSize: 14, fontWeight: 600, color: "var(--fg-1)" }}>{hit.title}</span>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-5)" }}>#{hit.record_id}</span>
        </div>
        {snippet && (
          <p style={{ fontSize: 13, color: "var(--fg-3)", lineHeight: 1.5, marginBottom: bars.length ? 10 : 0 }}>{snippet}</p>
        )}
        {bars.length > 0 && (
          <div style={{ display: "grid", gridTemplateColumns: `repeat(${bars.length}, 1fr)`, gap: 8 }}>
            {bars.map((s) => (
              <div key={s.k} style={{ position: "relative", background: "var(--bg-0)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-xs)", padding: "6px 9px", overflow: "hidden" }}>
                <div
                  style={{
                    position: "absolute",
                    left: 0,
                    top: 0,
                    bottom: 0,
                    width: Math.min(100, Math.max(4, s.pct)) + "%",
                    background: s.color.includes("accent")
                      ? "rgba(20, 184, 166,0.12)"
                      : s.color.includes("green")
                        ? "rgba(34, 197, 94,0.12)"
                        : "rgba(138,139,146,0.10)",
                  }}
                />
                <div style={{ position: "relative", display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 6 }}>
                  <span style={{ fontSize: 10, color: "var(--fg-5)", textTransform: "uppercase", letterSpacing: ".05em" }}>{s.k}</span>
                  <span className="num" style={{ fontSize: 13, fontWeight: 600, color: s.color }}>{s.v}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}


function recordId(r: Record<string, any>): string {
  return String(r.id ?? r.article_id ?? r.video_id ?? r.record_id ?? "?");
}
function recordTitle(r: Record<string, any>): string {
  return String(r.title ?? r.name ?? "(untitled)");
}

export function RecordsSurface({ live }: { live: Live }) {
  const indexes = live.indexes;
  const [ix, setIx] = useState<string | null>(null);
  const selId = ix ?? indexes[0]?.id ?? null;
  const [filter, setFilter] = useState("");
  const [data, setData] = useState<RecordListResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Record<string, any> | null>(null);

  useEffect(() => {
    if (!selId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    setData(null);
    api
      .records(selId, { limit: 500 })
      .then((d) => !cancelled && setData(d))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [selId]);

  const meta = indexes.find((i) => i.id === selId) ?? null;
  const all = data?.records ?? [];
  const list = all.filter(
    (r) => recordTitle(r).toLowerCase().includes(filter.toLowerCase()) || recordId(r).includes(filter),
  );

  if (indexes.length === 0) {
    return <Panel title="Records" kicker="browse raw knowledge records">No indexes configured.</Panel>;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16, position: "relative" }}>
      <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
        <div style={{ display: "inline-flex", background: "var(--bg-2)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 2, gap: 2 }}>
          {indexes.map((i) => {
            const active = i.id === selId;
            return (
              <button
                key={i.id}
                onClick={() => {
                  setIx(i.id);
                  setOpen(null);
                }}
                style={{
                  height: 30,
                  padding: "0 14px",
                  border: 0,
                  borderRadius: "var(--radius-sm)",
                  cursor: "pointer",
                  fontFamily: "var(--font-mono)",
                  fontSize: 12,
                  fontWeight: 600,
                  color: active ? "var(--fg-1)" : "var(--fg-4)",
                  background: active ? "var(--bg-4)" : "transparent",
                }}
              >
                {i.id}
                <span style={{ color: "var(--fg-5)", marginLeft: 6 }}>{i.records}</span>
              </button>
            );
          })}
        </div>
        {meta && <ConnectorPill connector={meta.connector} />}
        <input
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="filter title or id…"
          spellCheck={false}
          style={{
            marginLeft: "auto",
            width: 240,
            height: 30,
            padding: "0 12px",
            background: "var(--bg-2)",
            border: "1px solid var(--line-1)",
            borderRadius: "var(--radius-md)",
            color: "var(--fg-2)",
            fontFamily: "inherit",
            fontSize: 12,
            outline: "none",
          }}
        />
      </div>

      <Panel pad={false} style={{ overflow: "hidden" }}>
        <div style={{ maxHeight: 560, overflowY: "auto" }}>
          {loading && <div style={{ padding: 28, textAlign: "center", color: "var(--fg-5)" }}>Loading records…</div>}
          {error && <div style={{ padding: 28, textAlign: "center", color: "var(--red-400)", fontFamily: "var(--font-mono)" }}>{error}</div>}
          {!loading && !error && (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
              <thead>
                <tr style={{ position: "sticky", top: 0, background: "var(--color-surface)", zIndex: 1 }}>
                  {["id", "title", "status", "updated"].map((h) => (
                    <th key={h} style={{ textAlign: "left", padding: "10px 16px", fontSize: 10, textTransform: "uppercase", letterSpacing: ".06em", color: "var(--fg-5)", borderBottom: "1px solid var(--line-1)", whiteSpace: "nowrap" }}>
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {list.map((r, idx) => (
                  <tr
                    key={recordId(r) + idx}
                    onClick={() => setOpen(r)}
                    style={{ borderBottom: "1px solid var(--line-1)", cursor: "pointer" }}
                    onMouseEnter={(e) => (e.currentTarget.style.background = "var(--bg-3)")}
                    onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
                  >
                    <td style={{ padding: "10px 16px", fontFamily: "var(--font-mono)", color: "var(--fg-4)", whiteSpace: "nowrap" }}>{recordId(r)}</td>
                    <td style={{ padding: "10px 16px", color: "var(--fg-1)", maxWidth: 420, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{recordTitle(r)}</td>
                    <td style={{ padding: "10px 16px" }}>
                      {String(r.status) === "2" ? (
                        <Badge color="var(--green-400)" bg="rgba(34, 197, 94,0.12)">published</Badge>
                      ) : (
                        <Badge color="var(--fg-4)" bg="var(--bg-3)">{r.status != null ? `status ${r.status}` : "—"}</Badge>
                      )}
                    </td>
                    <td style={{ padding: "10px 16px", fontFamily: "var(--font-mono)", color: "var(--fg-4)", whiteSpace: "nowrap" }}>
                      {String(r.updated_at ?? r.updated ?? r.published_at ?? "").slice(0, 10) || "—"}
                    </td>
                  </tr>
                ))}
                {list.length === 0 && (
                  <tr>
                    <td colSpan={4} style={{ padding: 28, textAlign: "center", color: "var(--fg-5)" }}>No records.</td>
                  </tr>
                )}
              </tbody>
            </table>
          )}
        </div>
      </Panel>

      {open && selId && <RecordDrawer rec={open} ix={selId} onClose={() => setOpen(null)} />}
    </div>
  );
}

function RecordDrawer({ rec, ix, onClose }: { rec: Record<string, any>; ix: string; onClose: () => void }) {
  return (
    <>
      <div onClick={onClose} style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.5)", zIndex: 40 }} />
      <aside
        style={{
          position: "fixed",
          top: 0,
          right: 0,
          bottom: 0,
          width: 460,
          maxWidth: "92vw",
          background: "var(--color-surface)",
          borderLeft: "1px solid var(--line-2)",
          boxShadow: "var(--shadow-3)",
          zIndex: 41,
          display: "flex",
          flexDirection: "column",
          animation: "rgSlideIn 240ms var(--ease-out)",
        }}
      >
        <header style={{ padding: "16px 18px", borderBottom: "1px solid var(--line-1)", display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12 }}>
          <div>
            <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
              <Badge mono color="var(--accent-500)" bg="var(--bg-3)">{ix}</Badge>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-5)", paddingTop: 2 }}>#{recordId(rec)}</span>
            </div>
            <h3 style={{ fontSize: 16, color: "var(--fg-1)" }}>{recordTitle(rec)}</h3>
          </div>
          <button onClick={onClose} style={{ background: "transparent", border: "1px solid var(--line-2)", borderRadius: "var(--radius-md)", color: "var(--fg-3)", width: 28, height: 28, cursor: "pointer", flexShrink: 0, fontSize: 14 }}>
            ✕
          </button>
        </header>
        <div style={{ padding: 18, overflowY: "auto", flex: 1 }}>
          {rec.status != null && <KV k="status" v={String(rec.status)} />}
          {rec.updated_at != null && <KV k="updated_at" v={String(rec.updated_at)} />}
          <div style={{ marginTop: 16, marginBottom: 8, fontSize: 10, textTransform: "uppercase", letterSpacing: ".08em", color: "var(--fg-5)" }}>
            raw record · GET /knowledge/records/{ix}/{recordId(rec)}
          </div>
          <pre style={{ background: "var(--bg-0)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 14, fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--fg-2)", overflowX: "auto", lineHeight: 1.6 }}>
            {JSON.stringify(rec, null, 2)}
          </pre>
        </div>
      </aside>
    </>
  );
}
