import type { ReactNode } from "react";
import type { Live } from "../lib/hooks";
import type { QueryEvent } from "../api/types";

import { Badge, MeterRow, Panel, StatTile, StatusDot } from "../components";
import { fmtClockMs, fmtInt, fmtPct, fmtUptime, MODE_COLOR } from "../lib/format";

export function OverviewSurface({ live }: { live: Live }) {
  const ov = live.overview;
  const gen = ov?.generation_id ?? null;
  const maxChunks = Math.max(1, ...live.indexes.map((i) => i.chunks));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Health strip */}
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
          background: "var(--color-surface)",
          border: "1px solid var(--line-1)",
          borderRadius: "var(--radius-md)",
          overflow: "hidden",
        }}
      >
        <HealthCell
          label="Service"
          main={<StatusDot ok={ov?.status !== "down"} label={ov?.status ?? "—"} />}
          sub={`/ready · auth ${ov?.auth_mode ?? "—"}`}
        />
        <HealthCell
          label="Active generation"
          main={
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--accent-500)" }}>
              {gen ? gen.slice(0, 13) + "…" : "none"}
            </span>
          }
          sub={gen ? "serving" : "empty — publish to serve"}
        />
        <HealthCell
          label="Embedder"
          main={
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--fg-1)" }}>
              {ov?.embedder.model ?? "—"}
            </span>
          }
          sub={ov ? `${ov.embedder.provider} · dim ${ov.embedder.dim}` : ""}
        />
        <HealthCell
          label="Indexed chunks"
          main={
            <span className="num" style={{ fontSize: 18, fontWeight: 600, color: "var(--fg-1)" }}>
              {fmtInt(ov?.chunks ?? 0)}
            </span>
          }
          sub={ov ? `${fmtInt(ov.records)} records · ${ov.indexes} indexes` : ""}
        />
        <HealthCell
          label="Uptime"
          main={
            <span className="num" style={{ fontSize: 15, color: "var(--fg-1)", fontFamily: "var(--font-mono)" }}>
              {fmtUptime(live.uptimeSec)}
            </span>
          }
          sub={ov ? `ragrep ${ov.version}` : ""}
          last
        />
      </div>

      {/* KPI tiles */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 12 }}>
        <StatTile
          label="Searches"
          value={fmtInt(live.searches)}
          spark={live.spark.searches}
          sparkColor="var(--accent-500)"
          sub={`${live.qps.toFixed(1)} req/s now`}
          flash={live.flash ? "var(--green-400)" : null}
        />
        <StatTile label="p50 latency" value={live.p50.toFixed(0)} unit="ms" spark={live.spark.p50} sparkColor="var(--green-500)" sub="hybrid" />
        <StatTile label="p95 latency" value={live.p95.toFixed(0)} unit="ms" spark={live.spark.p95} sparkColor="var(--accent-400)" sub="hybrid worst-case" />
        <StatTile label="Query-cache hit" value={fmtPct(live.cacheHit, 1)} spark={live.spark.cache} sparkColor="var(--green-500)" sub="embed_query reuse" />
        <StatTile label="Error rate" value={fmtPct(live.errRate, 2)} spark={live.spark.err} sparkColor="var(--red-500)" sub="of all /search" />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1.5fr 1fr", gap: 16 }} className="rg-2col">
        <Panel title="Search volume" kicker="live · /search by mode" right={<ModeLegend />}>
          <VolumeChart live={live} />
        </Panel>

        <Panel
          title="Indexes"
          kicker="config.toml [[index]]"
          right={<Badge mono color="var(--fg-4)" bg="var(--bg-3)">{`${live.indexes.length} live`}</Badge>}
        >
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {live.indexes.map((ix) => (
              <MeterRow
                key={ix.id}
                mono
                label={ix.id}
                value={ix.chunks}
                max={maxChunks}
                color={ix.connector === "youtube" ? "var(--red-500)" : "var(--accent-500)"}
                valueText={`${ix.chunks} ch`}
                sub={`${ix.connector} · ${ix.records} records`}
              />
            ))}
            {live.indexes.length === 0 && (
              <div style={{ fontSize: 12, color: "var(--fg-5)", padding: "8px 10px" }}>No indexes configured.</div>
            )}
          </div>
        </Panel>
      </div>

      {/* Live search stream */}
      <Panel
        title="Live query stream"
        kicker="GET /search · POST /search/batch"
        pad={false}
        right={
          <span
            style={{
              display: "inline-flex",
              alignItems: "center",
              gap: 6,
              fontSize: 11,
              color: live.on ? "var(--green-400)" : "var(--fg-5)",
            }}
          >
            <span
              style={{
                width: 6,
                height: 6,
                borderRadius: "50%",
                background: live.on ? "var(--green-400)" : "var(--fg-5)",
                animation: live.on ? "rgBlink 1.4s steps(2) infinite" : "none",
              }}
            />
            {live.on ? "streaming" : "paused"}
          </span>
        }
      >
        <StreamTable rows={live.recent} flashTop={live.flash} />
      </Panel>
    </div>
  );
}

function HealthCell({ label, main, sub, last }: { label: string; main: ReactNode; sub: ReactNode; last?: boolean }) {
  return (
    <div
      style={{
        padding: "14px 16px",
        borderRight: last ? "none" : "1px solid var(--line-1)",
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <span style={{ fontSize: 10, letterSpacing: ".1em", textTransform: "uppercase", color: "var(--fg-5)" }}>{label}</span>
      <div>{main}</div>
      <span style={{ fontSize: 11, color: "var(--fg-4)" }}>{sub}</span>
    </div>
  );
}

function ModeLegend() {
  return (
    <div style={{ display: "flex", gap: 12 }}>
      {["hybrid", "semantic", "grep"].map((m) => (
        <span key={m} style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 11, color: "var(--fg-3)" }}>
          <span style={{ width: 8, height: 8, borderRadius: 2, background: MODE_COLOR[m] }} />
          {m}
        </span>
      ))}
    </div>
  );
}

function VolumeChart({ live }: { live: Live }) {
  const data = live.volumeSeries;
  const max = Math.max(1, ...data.map((d) => d.hybrid + d.semantic + d.grep));
  if (data.length === 0) {
    return (
      <div style={{ height: 150, display: "flex", alignItems: "center", justifyContent: "center", color: "var(--fg-5)", fontSize: 12 }}>
        accumulating live volume…
      </div>
    );
  }
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 150 }}>
      {data.map((d, i) => (
        <div
          key={i}
          title={`${d.hybrid + d.semantic + d.grep} searches`}
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            justifyContent: "flex-end",
            gap: 1,
            height: "100%",
            opacity: i === data.length - 1 ? 1 : 0.92,
          }}
        >
          <div style={{ height: `${(d.grep / max) * 100}%`, background: MODE_COLOR.grep, borderRadius: "2px 2px 0 0" }} />
          <div style={{ height: `${(d.semantic / max) * 100}%`, background: MODE_COLOR.semantic }} />
          <div style={{ height: `${(d.hybrid / max) * 100}%`, background: MODE_COLOR.hybrid }} />
        </div>
      ))}
    </div>
  );
}

export function modeBadge(mode: string) {
  const c = MODE_COLOR[mode] === "var(--fg-4)" ? "var(--fg-3)" : MODE_COLOR[mode] ?? "var(--fg-3)";
  return (
    <Badge mono color={c} bg="var(--bg-3)">
      {mode}
    </Badge>
  );
}

function StreamTable({ rows, flashTop }: { rows: QueryEvent[]; flashTop: boolean }) {
  return (
    <div style={{ maxHeight: 280, overflowY: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
        <thead>
          <tr style={{ position: "sticky", top: 0, background: "var(--color-surface)", zIndex: 1 }}>
            {["time", "query", "mode", "index", "hits", "latency"].map((h, i) => (
              <th
                key={h}
                style={{
                  textAlign: i >= 4 ? "right" : "left",
                  padding: "8px 16px",
                  fontSize: 10,
                  letterSpacing: ".08em",
                  textTransform: "uppercase",
                  color: "var(--fg-5)",
                  fontWeight: 600,
                  borderBottom: "1px solid var(--line-1)",
                }}
              >
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr
              key={`${r.ts_ms}-${i}`}
              style={{
                borderBottom: "1px solid var(--line-1)",
                animation: i === 0 && flashTop ? "rgRowIn 500ms var(--ease-out)" : "none",
              }}
            >
              <td style={{ padding: "8px 16px", fontFamily: "var(--font-mono)", color: "var(--fg-4)", whiteSpace: "nowrap" }}>
                {fmtClockMs(r.ts_ms)}
              </td>
              <td style={{ padding: "8px 16px", color: "var(--fg-1)", maxWidth: 280, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {r.query}
              </td>
              <td style={{ padding: "8px 16px" }}>{modeBadge(r.mode)}</td>
              <td style={{ padding: "8px 16px", fontFamily: "var(--font-mono)", color: "var(--fg-3)" }}>{r.index ?? "all"}</td>
              <td className="num" style={{ padding: "8px 16px", textAlign: "right", color: "var(--fg-2)" }}>{r.hits}</td>
              <td
                className="num"
                style={{
                  padding: "8px 16px",
                  textAlign: "right",
                  color: r.latency_ms > 150 ? "var(--accent-400)" : "var(--fg-2)",
                  fontWeight: 600,
                }}
              >
                {r.latency_ms} ms
              </td>
            </tr>
          ))}
          {rows.length === 0 && (
            <tr>
              <td colSpan={6} style={{ padding: 28, textAlign: "center", color: "var(--fg-5)" }}>
                No searches yet — run one from the Search Console.
              </td>
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
