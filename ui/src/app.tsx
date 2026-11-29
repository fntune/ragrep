import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import type { Live } from "./lib/hooks";

import { Badge, Icon, StatusDot, Toaster } from "./components";
import { getToken, setToken } from "./api/client";
import { useLive } from "./lib/hooks";
import { fmtUptime } from "./lib/format";

import { OverviewSurface } from "./surfaces/overview";
import { IndexesSurface } from "./surfaces/indexes";
import { MetricsSurface } from "./surfaces/metrics";
import { SearchSurface, RecordsSurface } from "./surfaces/search";
import { GenerationsSurface } from "./surfaces/generations";
import { ProvidersSurface } from "./surfaces/providers";
import { SettingsSurface } from "./surfaces/settings";

type RouteId =
  | "overview"
  | "indexes"
  | "metrics"
  | "search"
  | "records"
  | "generations"
  | "providers"
  | "settings";

const NAV: { id: RouteId; label: string; kicker: string; icon: string }[] = [
  { id: "overview", label: "Overview", kicker: "service health · live query stream", icon: "activity" },
  { id: "indexes", label: "Indexes", kicker: "named indexes · ingest pipeline", icon: "layers" },
  { id: "metrics", label: "Query Metrics", kicker: "latency · volume · cache · errors", icon: "bars" },
  { id: "search", label: "Search Console", kicker: "run hybrid retrieval · score breakdown", icon: "search" },
  { id: "records", label: "Records", kicker: "browse raw knowledge records", icon: "db" },
  { id: "generations", label: "Generations", kicker: "index generations · storage · caches", icon: "branch" },
  { id: "providers", label: "Providers", kicker: "embedder & provider health", icon: "zap" },
  { id: "settings", label: "Settings", kicker: "config.toml · index source · auth & routes", icon: "sliders" },
];

function renderSurface(route: RouteId, live: Live): ReactNode {
  switch (route) {
    case "overview":
      return <OverviewSurface live={live} />;
    case "indexes":
      return <IndexesSurface live={live} />;
    case "metrics":
      return <MetricsSurface live={live} />;
    case "search":
      return <SearchSurface live={live} />;
    case "records":
      return <RecordsSurface live={live} />;
    case "generations":
      return <GenerationsSurface />;
    case "providers":
      return <ProvidersSurface live={live} />;
    case "settings":
      return <SettingsSurface />;
  }
}

export function App() {
  const [route, setRoute] = useState<RouteId>("overview");
  const [on, setOn] = useState(true);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [token, setTokenState] = useState(getToken());
  const [tokenOpen, setTokenOpen] = useState(false);

  const live = useLive(on, token);

  useEffect(() => {
    if (theme === "light") document.documentElement.dataset.theme = "light";
    else delete document.documentElement.dataset.theme;
  }, [theme]);

  const nav = NAV.find((n) => n.id === route)!;
  const authRequired = Boolean(live.error && live.error.startsWith("401"));

  function saveToken(next: string) {
    setToken(next);
    setTokenState(next);
    setTokenOpen(false);
  }

  return (
    <div style={{ display: "flex", height: "100vh", background: "var(--color-bg)", color: "var(--color-text)" }}>
      <Sidebar route={route} setRoute={setRoute} live={live} authRequired={authRequired} onEditToken={() => setTokenOpen(true)} />
      <main style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
        <TopBar nav={nav} live={live} on={on} setOn={setOn} theme={theme} setTheme={setTheme} />
        <div style={{ flex: 1, overflowY: "auto", padding: 24 }}>
          <div style={{ maxWidth: 1320, margin: "0 auto" }}>
            {authRequired && <AuthBanner onSetToken={() => setTokenOpen(true)} />}
            {live.error && !authRequired && <ErrorBanner message={live.error} />}
            {renderSurface(route, live)}
          </div>
        </div>
      </main>
      {tokenOpen && <TokenModal initial={token} onSave={saveToken} onClose={() => setTokenOpen(false)} />}
      <Toaster />
    </div>
  );
}

function Sidebar({
  route,
  setRoute,
  live,
  authRequired,
  onEditToken,
}: {
  route: RouteId;
  setRoute: (r: RouteId) => void;
  live: Live;
  authRequired: boolean;
  onEditToken: () => void;
}) {
  return (
    <aside
      style={{
        width: 240,
        flexShrink: 0,
        background: "var(--bg-1)",
        borderRight: "1px solid var(--line-1)",
        display: "flex",
        flexDirection: "column",
      }}
    >
      <div style={{ padding: "18px 18px 16px", display: "flex", alignItems: "center", gap: 11, borderBottom: "1px solid var(--line-1)" }}>
        <span style={{ width: 30, height: 30, flexShrink: 0, borderRadius: 7, background: "var(--bg-3)", display: "flex", alignItems: "center", justifyContent: "center" }}>
          <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700, fontSize: 16, letterSpacing: "-.06em", color: "var(--accent-500)", lineHeight: 1 }}>rg</span>
        </span>
        <div style={{ lineHeight: 1.1 }}>
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 17, fontWeight: 600, letterSpacing: "-.02em" }}>
            <span style={{ color: "var(--fg-1)" }}>ra</span>
            <span style={{ color: "var(--accent-500)" }}>grep</span>
          </div>
          <div style={{ fontSize: 10, color: "var(--fg-5)", letterSpacing: ".04em" }}>retrieval console</div>
        </div>
      </div>

      <nav style={{ padding: 10, display: "flex", flexDirection: "column", gap: 2, flex: 1 }}>
        {NAV.map((n) => {
          const active = n.id === route;
          return (
            <button
              key={n.id}
              onClick={() => setRoute(n.id)}
              className={"rg-nav" + (active ? " rg-nav-active" : "")}
              style={{
                display: "flex",
                alignItems: "center",
                gap: 11,
                padding: "9px 11px",
                border: 0,
                cursor: "pointer",
                borderRadius: "var(--radius-md)",
                fontFamily: "inherit",
                fontSize: 13,
                fontWeight: 500,
                textAlign: "left",
                color: active ? "var(--fg-1)" : "var(--fg-3)",
                background: active ? "var(--bg-3)" : "transparent",
                borderLeft: `2px solid ${active ? "var(--accent-500)" : "transparent"}`,
                transition: "background var(--dur-fast), color var(--dur-fast)",
              }}
            >
              <span style={{ color: active ? "var(--accent-500)" : "var(--fg-4)", display: "flex" }}>
                <Icon name={n.icon} />
              </span>
              {n.label}
            </button>
          );
        })}
      </nav>

      <div style={{ padding: 12, borderTop: "1px solid var(--line-1)" }}>
        <div style={{ background: "var(--bg-2)", border: "1px solid var(--line-1)", borderRadius: "var(--radius-md)", padding: 12, display: "flex", flexDirection: "column", gap: 9 }}>
          <StatusDot ok={!authRequired && !live.error} label={<span style={{ fontSize: 12, color: "var(--fg-2)" }}>{authRequired ? "auth required" : "serving"}</span>} />
          <Row k="bind" v={window.location.host} />
          <Row
            k="auth"
            raw
            v={
              <button
                onClick={onEditToken}
                title="set bearer token"
                style={{ border: 0, background: "transparent", padding: 0, cursor: "pointer" }}
              >
                <Badge mono color="var(--green-400)" bg="var(--bg-3)">
                  {live.overview?.auth_mode ?? "—"}
                </Badge>
              </button>
            }
          />
          <Row k="uptime" v={fmtUptime(live.uptimeSec)} />
          <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--fg-5)", paddingTop: 2, borderTop: "1px solid var(--line-1)" }}>
            ragrep {live.overview?.version ?? "—"}
          </div>
        </div>
      </div>
    </aside>
  );
}

function Row({ k, v, raw }: { k: string; v: ReactNode; raw?: boolean }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
      <span style={{ fontSize: 11, color: "var(--fg-5)" }}>{k}</span>
      {raw ? v : <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--fg-3)" }}>{v}</span>}
    </div>
  );
}

function TopBar({
  nav,
  live,
  on,
  setOn,
  theme,
  setTheme,
}: {
  nav: { label: string; kicker: string };
  live: Live;
  on: boolean;
  setOn: (b: boolean) => void;
  theme: "dark" | "light";
  setTheme: (t: "dark" | "light") => void;
}) {
  const [clock, setClock] = useState(new Date().toISOString().slice(11, 19));
  useEffect(() => {
    const iv = setInterval(() => setClock(new Date().toISOString().slice(11, 19)), 1000);
    return () => clearInterval(iv);
  }, []);
  const emb = live.overview?.embedder;
  return (
    <header
      style={{
        height: 64,
        flexShrink: 0,
        borderBottom: "1px solid var(--line-1)",
        background: "var(--color-bg)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        padding: "0 24px",
        gap: 16,
      }}
    >
      <div style={{ minWidth: 0 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600, color: "var(--fg-1)" }}>{nav.label}</h2>
        <div style={{ fontSize: 11, color: "var(--fg-4)" }}>{nav.kicker}</div>
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 14, flexShrink: 0 }}>
        {emb && (
          <Badge mono color="var(--fg-3)" bg="var(--bg-2)" dot style={{ borderColor: "var(--line-1)" }}>
            {emb.provider}/{emb.model}
          </Badge>
        )}
        <IconToggle title={theme === "dark" ? "switch to light" : "switch to dark"} onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
          {theme === "dark" ? "◐" : "◑"}
        </IconToggle>
        <button
          onClick={() => setOn(!on)}
          title={on ? "pause live updates" : "resume live updates"}
          style={{
            display: "flex",
            alignItems: "center",
            gap: 7,
            fontSize: 12,
            color: on ? "var(--green-400)" : "var(--fg-5)",
            background: "transparent",
            border: 0,
            cursor: "pointer",
            fontFamily: "inherit",
          }}
        >
          <span
            style={{
              width: 7,
              height: 7,
              borderRadius: "50%",
              background: on ? "var(--green-400)" : "var(--fg-5)",
              animation: on ? "rgBlink 1.4s steps(2) infinite" : "none",
            }}
          />
          {on ? "live" : "paused"}
        </button>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--fg-3)", fontVariantNumeric: "tabular-nums" }}>
          {clock} <span style={{ color: "var(--fg-5)", fontSize: 11 }}>UTC</span>
        </span>
      </div>
    </header>
  );
}

function IconToggle({ children, onClick, title }: { children: ReactNode; onClick: () => void; title: string }) {
  return (
    <button
      onClick={onClick}
      title={title}
      style={{
        width: 26,
        height: 26,
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--line-1)",
        background: "var(--bg-2)",
        color: "var(--fg-3)",
        cursor: "pointer",
        fontSize: 14,
        lineHeight: 1,
      }}
    >
      {children}
    </button>
  );
}

function AuthBanner({ onSetToken }: { onSetToken: () => void }) {
  return (
    <div
      style={{
        marginBottom: 16,
        padding: "12px 16px",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--accent-700)",
        background: "rgba(20, 184, 166,0.08)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: 12,
      }}
    >
      <span style={{ fontSize: 13, color: "var(--fg-2)" }}>
        This server requires a bearer token. Set one to load live data.
      </span>
      <button
        onClick={onSetToken}
        style={{ height: 30, padding: "0 14px", border: 0, borderRadius: "var(--radius-md)", background: "var(--color-primary)", color: "#fff", fontWeight: 600, fontSize: 12, cursor: "pointer", fontFamily: "inherit" }}
      >
        Set token
      </button>
    </div>
  );
}

function ErrorBanner({ message }: { message: string }) {
  return (
    <div
      style={{
        marginBottom: 16,
        padding: "10px 14px",
        borderRadius: "var(--radius-md)",
        border: "1px solid var(--red-700)",
        background: "rgba(239, 68, 68,0.08)",
        fontSize: 12,
        fontFamily: "var(--font-mono)",
        color: "var(--red-400)",
      }}
    >
      {message}
    </div>
  );
}

function TokenModal({ initial, onSave, onClose }: { initial: string; onSave: (t: string) => void; onClose: () => void }) {
  const [value, setValue] = useState(initial);
  return (
    <>
      <div onClick={onClose} style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.55)", zIndex: 50 }} />
      <div
        style={{
          position: "fixed",
          top: "50%",
          left: "50%",
          transform: "translate(-50%,-50%)",
          zIndex: 51,
          width: 440,
          maxWidth: "92vw",
          background: "var(--color-surface)",
          border: "1px solid var(--line-2)",
          borderRadius: "var(--radius-lg)",
          boxShadow: "var(--shadow-3)",
          overflow: "hidden",
        }}
      >
        <div style={{ padding: "16px 18px", borderBottom: "1px solid var(--line-1)" }}>
          <h3 style={{ fontSize: 15, color: "var(--fg-1)" }}>Bearer token</h3>
        </div>
        <div style={{ padding: 18, display: "flex", flexDirection: "column", gap: 10 }}>
          <p style={{ fontSize: 12, color: "var(--fg-4)", lineHeight: 1.5 }}>
            Stored in this browser only and sent as <span style={{ fontFamily: "var(--font-mono)" }}>Authorization: Bearer …</span> to the same-origin server. Leave blank for an unauthenticated (open) server.
          </p>
          <input
            value={value}
            onChange={(e) => setValue(e.target.value)}
            type="password"
            placeholder="paste token…"
            autoFocus
            onKeyDown={(e) => e.key === "Enter" && onSave(value.trim())}
            style={{
              height: 38,
              padding: "0 12px",
              background: "var(--bg-0)",
              border: "1px solid var(--line-2)",
              borderRadius: "var(--radius-md)",
              color: "var(--fg-1)",
              fontFamily: "var(--font-mono)",
              fontSize: 13,
              outline: "none",
            }}
          />
        </div>
        <div style={{ padding: "12px 18px", borderTop: "1px solid var(--line-1)", display: "flex", justifyContent: "flex-end", gap: 8 }}>
          <button onClick={onClose} style={{ height: 32, padding: "0 14px", border: "1px solid var(--line-2)", background: "transparent", color: "var(--fg-2)", borderRadius: "var(--radius-md)", fontFamily: "inherit", fontSize: 13, cursor: "pointer" }}>
            Cancel
          </button>
          <button
            onClick={() => onSave(value.trim())}
            style={{ height: 32, padding: "0 16px", border: 0, background: "var(--color-primary)", color: "#fff", borderRadius: "var(--radius-md)", fontFamily: "inherit", fontSize: 13, fontWeight: 600, cursor: "pointer" }}
          >
            Save
          </button>
        </div>
      </div>
    </>
  );
}
