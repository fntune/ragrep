import { Fragment, useState } from "react";

import type { Live } from "../lib/hooks";
import type { IndexInfo } from "../api/types";

import { CmdButton, ConnectorPill, KV, Panel } from "../components";
import { fmtAgo, fmtInt } from "../lib/format";

export function IndexesSurface({ live }: { live: Live }) {
  const indexes = live.indexes;
  const [sel, setSel] = useState<string | null>(null);
  const selId = sel ?? indexes[0]?.id ?? null;
  const selIx = indexes.find((i) => i.id === selId) ?? null;
  const maxChunks = Math.max(1, ...indexes.map((i) => i.chunks));
  const embedder = live.overview?.embedder;
  const now = Date.now();

  if (indexes.length === 0) {
    return <Panel title="Indexes" kicker="config.toml [[index]]">No indexes configured.</Panel>;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 12 }} className="rg-3col">
        {indexes.map((ix) => {
          const active = ix.id === selId;
          const c = ix.connector === "youtube" ? "var(--red-500)" : "var(--accent-500)";
          return (
            <button
              key={ix.id}
              onClick={() => setSel(ix.id)}
              style={{
                textAlign: "left",
                cursor: "pointer",
                border: `1px solid ${active ? c : "var(--line-1)"}`,
                background: "var(--color-surface)",
                borderRadius: "var(--radius-md)",
                padding: 16,
                display: "flex",
                flexDirection: "column",
                gap: 12,
                fontFamily: "inherit",
                boxShadow: active ? "var(--shadow-1)" : "none",
                outline: "none",
                borderLeft: `2px solid ${active ? c : "var(--line-2)"}`,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 14, color: "var(--fg-1)", fontWeight: 600 }}>
                  {ix.id}
                </span>
              </div>
              <ConnectorPill connector={ix.connector} />
              <div style={{ display: "flex", gap: 18 }}>
                <Metric n={ix.records} l="records" />
                <Metric n={ix.chunks} l="chunks" />
                <Metric n={ix.records > 0 ? (ix.chunks / ix.records).toFixed(1) : "—"} l="ch/rec" />
              </div>
              <div style={{ height: 4, background: "var(--bg-3)", borderRadius: 2, overflow: "hidden" }}>
                <div style={{ height: "100%", width: `${(ix.chunks / maxChunks) * 100}%`, background: c, borderRadius: 2 }} />
              </div>
            </button>
          );
        })}
      </div>

      {selIx && (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }} className="rg-2col">
          <Panel title={`${selIx.id} · ingest pipeline`} kicker={`connector: ${selIx.connector}`}>
            <PipelineFlow ix={selIx} embedderModel={embedder?.model ?? "embedder"} />
          </Panel>
          <Panel title="Index details" kicker="raw → normalize → chunk → embed → store">
            <KV k="index_id" v={selIx.id} />
            <KV k="connector" v={selIx.connector} />
            <KV k="raw records" v={`data/raw/${selIx.id}/records.jsonl`} />
            <KV k="records" v={fmtInt(selIx.records)} />
            <KV k="chunks" v={fmtInt(selIx.chunks)} />
            <KV k="embedded vectors" v={`${fmtInt(selIx.chunks)}${embedder ? ` · dim ${embedder.dim}` : ""}`} />
            <KV
              k="last publish"
              v={selIx.last_publish_ms ? fmtAgo(selIx.last_publish_ms, now) : "no generation"}
            />
            <div style={{ marginTop: 14, display: "flex", gap: 8 }}>
              <CmdButton>{`ragrep ingest --index ${selIx.id}`}</CmdButton>
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}

function Metric({ n, l }: { n: number | string; l: string }) {
  return (
    <div style={{ display: "flex", flexDirection: "column" }}>
      <span className="num" style={{ fontSize: 19, fontWeight: 600, color: "var(--fg-1)" }}>
        {typeof n === "number" ? fmtInt(n) : n}
      </span>
      <span style={{ fontSize: 10, color: "var(--fg-5)", letterSpacing: ".04em", textTransform: "uppercase" }}>{l}</span>
    </div>
  );
}

function PipelineFlow({ ix, embedderModel }: { ix: IndexInfo; embedderModel: string }) {
  const steps = [
    { name: "records", v: ix.records, sub: "raw JSONL" },
    { name: "chunks", v: ix.chunks, sub: "≤512 tok" },
    { name: "embed", v: ix.chunks, sub: embedderModel },
    { name: "store", v: ix.chunks, sub: "flat + bm25" },
  ];
  return (
    <div style={{ display: "flex", alignItems: "stretch", gap: 0 }}>
      {steps.map((s, i) => (
        <Fragment key={s.name}>
          <div
            style={{
              flex: 1,
              background: "var(--bg-2)",
              border: "1px solid var(--line-1)",
              borderRadius: "var(--radius-md)",
              padding: "12px 10px",
              textAlign: "center",
            }}
          >
            <div className="num" style={{ fontSize: 20, fontWeight: 600, color: "var(--fg-1)" }}>{fmtInt(s.v)}</div>
            <div style={{ fontSize: 11, color: "var(--accent-500)", fontWeight: 600, marginTop: 2 }}>{s.name}</div>
            <div style={{ fontSize: 10, color: "var(--fg-5)", marginTop: 2 }}>{s.sub}</div>
          </div>
          {i < steps.length - 1 && (
            <div style={{ display: "flex", alignItems: "center", padding: "0 4px", color: "var(--fg-5)" }}>→</div>
          )}
        </Fragment>
      ))}
    </div>
  );
}
