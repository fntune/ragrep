import { useState } from "react";

import type { Generation } from "../api/types";

import { api } from "../api/client";
import {
  ActionButton,
  Badge,
  CmdButton,
  ConfirmModal,
  KV,
  MeterRow,
  Panel,
  rgToast,
} from "../components";
import { useAsync } from "../lib/hooks";
import { fmtBytesMB, fmtInt, fmtMB } from "../lib/format";

type Confirm = { kind: "publish" } | { kind: "activate"; gen: Generation } | null;

export function GenerationsSurface() {
  const { data, error, loading, reload } = useAsync(() => api.generations(), []);
  const [confirm, setConfirm] = useState<Confirm>(null);
  const [busy, setBusy] = useState(false);

  if (loading && !data) {
    return <Panel title="Generations" kicker="loading">Reading generation manifests…</Panel>;
  }
  if (error) {
    return <Panel title="Generations" kicker="error"><span style={{ color: "var(--red-400)", fontFamily: "var(--font-mono)" }}>{error}</span></Panel>;
  }

  const gens = data?.generations ?? [];
  const caches = data?.caches ?? [];
  const active = gens.find((g) => g.active) ?? gens[0] ?? null;

  async function doReload() {
    setBusy(true);
    try {
      await api.reload();
      rgToast("POST /knowledge/reload · runtime reloaded", "success");
      reload();
    } catch (e) {
      rgToast(e instanceof Error ? e.message : String(e), "error");
    } finally {
      setBusy(false);
    }
  }

  async function doActivate(id: string) {
    setBusy(true);
    try {
      await api.activate(id);
      rgToast(`CURRENT → ${id.slice(0, 13)}… · reloaded`, "success");
      reload();
    } catch (e) {
      rgToast(e instanceof Error ? e.message : String(e), "error");
    } finally {
      setBusy(false);
    }
  }

  const storage = active
    ? [
        { name: "embeddings.bin", bytes: active.embeddings.bytes, color: "var(--accent-500)" },
        { name: "chunks.msgpack", bytes: active.chunks.bytes, color: "var(--green-500)" },
        { name: "bm25.msgpack", bytes: active.bm25.bytes, color: "var(--fg-4)" },
      ]
    : [];
  const totalBytes = storage.reduce((s, x) => s + x.bytes, 0) || 1;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div style={{ display: "grid", gridTemplateColumns: "1.5fr 1fr", gap: 16 }} className="rg-2col">
        <Panel
          title="Generations"
          kicker="data/index/g/ · CURRENT → active"
          pad={false}
          right={
            <div style={{ display: "flex", gap: 8 }}>
              <ActionButton small disabled={busy} onClick={doReload}>↻ Reload</ActionButton>
              <ActionButton small primary disabled={busy} onClick={() => setConfirm({ kind: "publish" })}>＋ Publish</ActionButton>
            </div>
          }
        >
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr>
                {["generation_id", "created", "chunks", "size", ""].map((h, i) => (
                  <th key={i} style={{ textAlign: i === 2 || i === 3 ? "right" : "left", padding: "10px 16px", fontSize: 10, textTransform: "uppercase", letterSpacing: ".06em", color: "var(--fg-5)", borderBottom: "1px solid var(--line-1)" }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {gens.map((g) => {
                const size = (g.embeddings.bytes + g.chunks.bytes + g.bm25.bytes) / 1024 / 1024;
                return (
                  <tr
                    key={g.id}
                    style={{
                      borderBottom: "1px solid var(--line-1)",
                      background: g.active ? "rgba(20, 184, 166,0.05)" : "transparent",
                      borderLeft: g.active ? "2px solid var(--accent-500)" : "2px solid transparent",
                    }}
                  >
                    <td style={{ padding: "11px 16px" }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <span style={{ fontFamily: "var(--font-mono)", color: g.active ? "var(--accent-500)" : "var(--fg-2)" }}>{g.id}</span>
                        {g.active && <Badge color="var(--accent-500)" bg="rgba(20, 184, 166,0.14)">ACTIVE</Badge>}
                      </div>
                    </td>
                    <td style={{ padding: "11px 16px", fontFamily: "var(--font-mono)", color: "var(--fg-4)" }}>
                      {new Date(g.created_ms).toISOString().slice(5, 16).replace("T", " ")}
                    </td>
                    <td className="num" style={{ padding: "11px 16px", textAlign: "right", color: "var(--fg-2)" }}>{fmtInt(g.chunks.count)}</td>
                    <td className="num" style={{ padding: "11px 16px", textAlign: "right", color: "var(--fg-1)", fontWeight: 600 }}>{size.toFixed(2)} MB</td>
                    <td style={{ padding: "8px 16px", textAlign: "right" }}>
                      {g.active ? (
                        <span style={{ fontSize: 11, color: "var(--fg-5)" }}>serving</span>
                      ) : (
                        <ActionButton small disabled={busy} onClick={() => setConfirm({ kind: "activate", gen: g })}>Activate</ActionButton>
                      )}
                    </td>
                  </tr>
                );
              })}
              {gens.length === 0 && (
                <tr>
                  <td colSpan={5} style={{ padding: 28, textAlign: "center", color: "var(--fg-5)" }}>
                    No generations published. Run <span style={{ fontFamily: "var(--font-mono)" }}>ragrep ingest</span>.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
          <div style={{ padding: "12px 16px", display: "flex", gap: 8, borderTop: "1px solid var(--line-1)" }}>
            <CmdButton>ragrep ingest --publish</CmdButton>
            <CmdButton>ragrep stats</CmdButton>
          </div>
        </Panel>

        <Panel
          title="Active generation storage"
          kicker={active ? `${active.id.slice(0, 13)}… · ${(totalBytes / 1024 / 1024).toFixed(2)} MB on disk` : "no active generation"}
        >
          {active ? (
            <>
              <div style={{ display: "flex", height: 12, borderRadius: 3, overflow: "hidden", marginBottom: 14, border: "1px solid var(--line-1)" }}>
                {storage.map((s) => (
                  <div key={s.name} title={s.name} style={{ width: `${(s.bytes / totalBytes) * 100}%`, background: s.color }} />
                ))}
              </div>
              {storage.map((s) => (
                <MeterRow
                  key={s.name}
                  mono
                  label={s.name}
                  value={s.bytes}
                  max={totalBytes}
                  color={s.color}
                  trackTint={s.color.includes("accent") ? "rgba(20, 184, 166,0.10)" : s.color.includes("green") ? "rgba(34, 197, 94,0.10)" : "rgba(138,139,146,0.12)"}
                  valueText={fmtBytesMB(s.bytes)}
                />
              ))}
              <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--line-1)" }}>
                <KV k="sha256 embeddings" v={active.embeddings.sha256.slice(0, 8) + "…"} />
                <KV k="vectors × dim" v={`${fmtInt(active.embeddings.rows)} × ${active.embeddings.dim}`} />
                <KV k="bm25 n_docs" v={fmtInt(active.bm25.n_docs)} />
              </div>
            </>
          ) : (
            <div style={{ color: "var(--fg-5)", fontSize: 12 }}>Nothing published yet.</div>
          )}
        </Panel>
      </div>

      <Panel title="Embedding & query caches" kicker="data/index/embed_cache · query_cache · content-hashed">
        {caches.length === 0 ? (
          <div style={{ color: "var(--fg-5)", fontSize: 12 }}>No cache files on disk.</div>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
            <thead>
              <tr>
                {["cache", "file", "entries", "size"].map((h, i) => (
                  <th key={h} style={{ textAlign: i >= 2 ? "right" : "left", padding: "0 0 8px", fontSize: 10, textTransform: "uppercase", letterSpacing: ".06em", color: "var(--fg-5)" }}>
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {caches.map((c) => (
                <tr key={c.kind + c.file} style={{ borderTop: "1px solid var(--line-1)" }}>
                  <td style={{ padding: "9px 0" }}>
                    <Badge mono color={c.kind === "query_cache" ? "var(--green-400)" : "var(--accent-400)"} bg="var(--bg-3)">{c.kind}</Badge>
                  </td>
                  <td style={{ padding: "9px 0", fontFamily: "var(--font-mono)", color: "var(--fg-2)" }}>{c.file}</td>
                  <td className="num" style={{ padding: "9px 0", textAlign: "right", color: "var(--fg-3)" }}>{c.entries != null ? fmtInt(c.entries) : "—"}</td>
                  <td className="num" style={{ padding: "9px 0", textAlign: "right", color: "var(--fg-1)", fontWeight: 600 }}>{fmtBytesMB(c.bytes)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </Panel>

      {confirm?.kind === "publish" && (
        <ConfirmModal
          title="Publish a new generation"
          body={
            <>
              Publishing is a CLI / job operation (it embeds every changed chunk). Run it in a shell with index
              access, then the runtime hot-reloads on its own — or use <b style={{ fontFamily: "var(--font-mono)", color: "var(--fg-1)" }}>↻ Reload</b> here.
              <div style={{ marginTop: 12 }}>
                <CmdButton>ragrep ingest --publish</CmdButton>
              </div>
            </>
          }
          confirmLabel="Got it"
          onConfirm={() => {}}
          onClose={() => setConfirm(null)}
        />
      )}
      {confirm?.kind === "activate" && (
        <ConfirmModal
          title="Roll back to generation"
          danger
          body={
            <>
              Point <span style={{ fontFamily: "var(--font-mono)" }}>CURRENT</span> at{" "}
              <b style={{ fontFamily: "var(--font-mono)", color: "var(--fg-1)" }}>{confirm.gen.id}</b> and reload. The
              current generation stays on disk and can be re-activated.
            </>
          }
          confirmLabel="Activate"
          onConfirm={() => doActivate(confirm.gen.id)}
          onClose={() => setConfirm(null)}
        />
      )}
    </div>
  );
}

export { fmtMB };
