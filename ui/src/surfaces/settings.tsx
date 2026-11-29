import { useState } from "react";

import type { IndexSource } from "../api/types";

import { Badge, Panel } from "../components";
import { api } from "../api/client";
import { useAsync } from "../lib/hooks";

const FORM_SECTIONS = ["embedding", "reranker", "retrieval", "ingest", "generation", "data"];

export function SettingsSurface() {
  const { data, error, loading } = useAsync(() => api.config(), []);
  const [view, setView] = useState<"form" | "toml">("form");

  if (loading && !data) {
    return <Panel title="Settings" kicker="loading">Reading live configuration…</Panel>;
  }
  if (error || !data) {
    return <Panel title="Settings" kicker="error"><span style={{ color: "var(--red-400)", fontFamily: "var(--font-mono)" }}>{error ?? "no config"}</span></Panel>;
  }

  const cfg = data.config as Record<string, any>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "1.3fr 1fr", gap: 16 }} className="rg-2col">
        <Panel
          title="config.toml"
          kicker="live server configuration · read-only"
          right={
            <div style={{ display: "inline-flex", background: "var(--bg-2)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 2, gap: 2 }}>
              {(["form", "toml"] as const).map((v) => (
                <button
                  key={v}
                  onClick={() => setView(v)}
                  style={{
                    height: 24,
                    padding: "0 10px",
                    border: 0,
                    borderRadius: "var(--radius-sm)",
                    cursor: "pointer",
                    fontFamily: "var(--font-mono)",
                    fontSize: 11,
                    fontWeight: 600,
                    color: view === v ? "var(--fg-1)" : "var(--fg-4)",
                    background: view === v ? "var(--bg-4)" : "transparent",
                  }}
                >
                  {v}
                </button>
              ))}
            </div>
          }
        >
          {view === "toml" ? (
            <pre style={{ background: "var(--bg-0)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 14, fontSize: 12, fontFamily: "var(--font-mono)", color: "var(--fg-2)", overflowX: "auto", lineHeight: 1.65, margin: 0 }}>
              {configToToml(cfg)}
            </pre>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              {FORM_SECTIONS.map(
                (name) =>
                  cfg[name] && <ConfigGroup key={name} name={name} obj={cfg[name]} highlight={name === "retrieval" ? "rrf_k" : undefined} />,
              )}
            </div>
          )}
        </Panel>

        <Panel title="Index source resolution" kicker="first match wins">
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {data.index_source.map((s: IndexSource) => (
              <div
                key={s.order}
                style={{
                  display: "flex",
                  gap: 10,
                  padding: "9px 11px",
                  borderRadius: "var(--radius-md)",
                  background: s.active ? "rgba(20, 184, 166,0.07)" : "var(--bg-2)",
                  border: `1px solid ${s.active ? "var(--accent-500)" : "var(--line-1)"}`,
                }}
              >
                <span className="num" style={{ fontSize: 12, color: s.active ? "var(--accent-500)" : "var(--fg-5)", fontWeight: 700, fontFamily: "var(--font-mono)" }}>{s.order}</span>
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--fg-2)" }}>{s.src}</span>
                    {s.active && <Badge color="var(--accent-500)" bg="rgba(20, 184, 166,0.14)">ACTIVE</Badge>}
                  </div>
                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-4)", marginTop: 2 }}>{s.value}</div>
                  <div style={{ fontSize: 10, color: "var(--fg-5)", marginTop: 2 }}>{s.note}</div>
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </div>

      <Panel title="Security & access" kicker={`auth mode: ${data.auth_mode}`}>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 24 }} className="rg-2col">
          <RouteList label="Protected" sub="require Authorization: Bearer …" routes={data.routes.protected} locked />
          <RouteList label="Always public" sub="K8s probes + Prometheus scrape" routes={data.routes.public} />
        </div>
      </Panel>
    </div>
  );
}

// f32 config values (e.g. temperature 0.3) arrive widened to f64 — 0.30000001192092896.
// Trim non-integers back to f32 precision so the rendered value matches config.toml.
function fmtValue(v: unknown): string {
  if (typeof v === "string") return `"${v}"`;
  if (typeof v === "number" && !Number.isInteger(v)) return String(Number(v.toPrecision(7)));
  return String(v);
}

function ConfigGroup({ name, obj, highlight }: { name: string; obj: Record<string, unknown>; highlight?: string }) {
  return (
    <div style={{ marginBottom: 6 }}>
      <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--accent-500)", margin: "8px 0 4px" }}>[{name}]</div>
      {Object.entries(obj).map(([k, v]) => (
        <div key={k} style={{ display: "flex", justifyContent: "space-between", gap: 12, padding: "5px 0", borderBottom: "1px solid var(--line-1)" }}>
          <span style={{ fontSize: 12, color: k === highlight ? "var(--accent-400)" : "var(--fg-4)", fontFamily: "var(--font-mono)" }}>{k}</span>
          <span style={{ fontSize: 12, color: "var(--fg-1)", fontFamily: "var(--font-mono)" }}>
            {fmtValue(v)}
          </span>
        </div>
      ))}
    </div>
  );
}

function RouteList({ label, sub, routes, locked }: { label: string; sub: string; routes: string[]; locked?: boolean }) {
  const c = locked ? "var(--accent-500)" : "var(--green-500)";
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
        <span style={{ fontSize: 13, fontWeight: 600, color: "var(--fg-1)" }}>{label}</span>
        <span style={{ fontSize: 11, color: "var(--fg-5)" }}>{sub}</span>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {routes.map((r) => (
          <div key={r} style={{ display: "flex", alignItems: "center", gap: 8, padding: "7px 11px", background: "var(--bg-0)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-xs)" }}>
            <span style={{ width: 6, height: 6, borderRadius: "50%", background: c, flexShrink: 0 }} />
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--fg-2)" }}>{r}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function configToToml(c: Record<string, any>): string {
  const section = (name: string, obj: Record<string, any>) =>
    `[${name}]\n` + Object.entries(obj).map(([k, v]) => `${k} = ${fmtValue(v)}`).join("\n");
  const order = ["data", "ingest", "embedding", "reranker", "retrieval", "generation"];
  const blocks = order.filter((n) => c[n]).map((n) => section(n, c[n]));
  const indexes: { id: string; connector: string }[] = c.index ?? [];
  const indexBlocks = indexes.map((ix) => `[[index]]\nid = "${ix.id}"\nconnector = "${ix.connector}"`);
  return [...blocks, ...indexBlocks].join("\n\n");
}
