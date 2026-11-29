import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";

import { fmtInt } from "./lib/format";

export function Panel({
  title,
  kicker,
  right,
  children,
  pad = true,
  style,
}: {
  title?: ReactNode;
  kicker?: ReactNode;
  right?: ReactNode;
  children?: ReactNode;
  pad?: boolean;
  style?: CSSProperties;
}) {
  return (
    <section
      style={{
        background: "var(--color-surface)",
        border: "1px solid var(--line-1)",
        borderRadius: "var(--radius-md)",
        display: "flex",
        flexDirection: "column",
        minWidth: 0,
        ...style,
      }}
    >
      {(title || right) && (
        <header
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            padding: "12px 16px",
            borderBottom: "1px solid var(--line-1)",
          }}
        >
          <div style={{ minWidth: 0 }}>
            {kicker && (
              <div
                style={{
                  fontSize: 10,
                  letterSpacing: ".1em",
                  textTransform: "uppercase",
                  color: "var(--fg-5)",
                  marginBottom: 3,
                }}
              >
                {kicker}
              </div>
            )}
            <h4 style={{ fontSize: 13, fontWeight: 600, color: "var(--fg-1)" }}>{title}</h4>
          </div>
          {right && <div style={{ flexShrink: 0 }}>{right}</div>}
        </header>
      )}
      <div style={{ padding: pad ? 16 : 0, flex: 1, minWidth: 0 }}>{children}</div>
    </section>
  );
}

export function Badge({
  children,
  color = "var(--fg-3)",
  bg,
  dot,
  mono,
  style,
}: {
  children?: ReactNode;
  color?: string;
  bg?: string;
  dot?: boolean;
  mono?: boolean;
  style?: CSSProperties;
}) {
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 5,
        padding: "2px 7px",
        borderRadius: "var(--radius-xs)",
        fontSize: 11,
        fontWeight: 600,
        lineHeight: 1.4,
        fontFamily: mono ? "var(--font-mono)" : "inherit",
        color,
        background: bg || "transparent",
        border: bg ? "none" : "1px solid var(--line-2)",
        ...style,
      }}
    >
      {dot && (
        <span style={{ width: 6, height: 6, borderRadius: "50%", background: color }} />
      )}
      {children}
    </span>
  );
}

export function StatusDot({ ok = true, label }: { ok?: boolean; label?: ReactNode }) {
  const c = ok ? "var(--green-500)" : "var(--red-500)";
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 7,
        fontSize: 12,
        color: "var(--fg-2)",
      }}
    >
      <span style={{ position: "relative", width: 8, height: 8 }}>
        <span
          style={{ position: "absolute", inset: 0, borderRadius: "50%", background: c }}
        />
        {ok && (
          <span
            style={{
              position: "absolute",
              inset: -3,
              borderRadius: "50%",
              border: `1px solid ${c}`,
              opacity: 0.4,
              animation: "rgPulse 2s var(--ease-out) infinite",
            }}
          />
        )}
      </span>
      {label}
    </span>
  );
}

export function Sparkline({
  data,
  color = "var(--accent-500)",
  width = 120,
  height = 34,
  fill = true,
  strokeW = 1.5,
  responsive = false,
}: {
  data: number[];
  color?: string;
  width?: number;
  height?: number;
  fill?: boolean;
  strokeW?: number;
  responsive?: boolean;
}) {
  const { line, area } = useMemo(() => {
    if (!data || data.length < 2) return { line: "", area: "" };
    const min = Math.min(...data);
    const max = Math.max(...data);
    const span = max - min || 1;
    const step = width / (data.length - 1);
    const pts = data.map((v, i) => [i * step, height - 2 - ((v - min) / span) * (height - 4)]);
    const ln = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    return { line: ln, area: ln + ` L${width} ${height} L0 ${height} Z` };
  }, [data, width, height]);
  const gid = useRef("sg" + Math.random().toString(36).slice(2, 8)).current;
  return (
    <svg
      width={responsive ? "100%" : width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio={responsive ? "none" : "xMidYMid meet"}
      style={{ display: "block", overflow: "visible" }}
    >
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.28" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      {fill && <path d={area} fill={`url(#${gid})`} />}
      <path
        d={line}
        fill="none"
        stroke={color}
        strokeWidth={strokeW}
        strokeLinejoin="round"
        strokeLinecap="round"
      />
    </svg>
  );
}

export function StatTile({
  label,
  value,
  unit,
  delta,
  deltaGood,
  spark,
  sparkColor,
  sub,
  flash,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  delta?: number | null;
  deltaGood?: boolean;
  spark?: number[];
  sparkColor?: string;
  sub?: string;
  flash?: string | null;
}) {
  return (
    <div
      style={{
        background: "var(--color-surface)",
        border: "1px solid var(--line-1)",
        borderRadius: "var(--radius-md)",
        padding: 14,
        display: "flex",
        flexDirection: "column",
        gap: 8,
        minWidth: 0,
      }}
    >
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "baseline",
          gap: 8,
        }}
      >
        <span
          style={{
            fontSize: 11,
            color: "var(--fg-4)",
            letterSpacing: ".04em",
            textTransform: "uppercase",
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {label}
        </span>
        {delta != null && (
          <span
            style={{
              fontSize: 11,
              fontWeight: 600,
              fontVariantNumeric: "tabular-nums",
              color: deltaGood ? "var(--green-400)" : "var(--red-400)",
            }}
          >
            {delta >= 0 ? "▲" : "▼"} {Math.abs(delta).toFixed(delta % 1 === 0 ? 0 : 1)}
          </span>
        )}
      </div>
      <div style={{ display: "flex", alignItems: "flex-end", gap: 5 }}>
        <span
          className="num"
          style={{
            fontSize: 26,
            fontWeight: 600,
            color: "var(--fg-1)",
            lineHeight: 1,
            transition: "color 300ms",
            ...(flash ? { color: flash } : {}),
          }}
        >
          {value}
        </span>
        {unit && (
          <span style={{ fontSize: 13, color: "var(--fg-4)", fontWeight: 500, marginBottom: 2 }}>
            {unit}
          </span>
        )}
      </div>
      {spark ? <Sparkline data={spark} color={sparkColor || "var(--accent-500)"} width={200} height={28} /> : null}
      {sub && <span style={{ fontSize: 11, color: "var(--fg-5)" }}>{sub}</span>}
    </div>
  );
}

export function MeterRow({
  label,
  value,
  max,
  pct,
  color = "var(--accent-500)",
  trackTint,
  valueText,
  sub,
  mono,
}: {
  label: ReactNode;
  value?: number;
  max?: number;
  pct?: number;
  color?: string;
  trackTint?: string;
  valueText?: ReactNode;
  sub?: ReactNode;
  mono?: boolean;
}) {
  const w = pct != null ? pct : Math.min(100, ((value ?? 0) / (max || 1)) * 100);
  const tint =
    trackTint ||
    (color.includes("green")
      ? "rgba(34, 197, 94,0.10)"
      : color.includes("red")
        ? "rgba(239, 68, 68,0.10)"
        : "rgba(20, 184, 166,0.10)");
  return (
    <div style={{ position: "relative", padding: "7px 10px", borderRadius: "var(--radius-xs)", overflow: "hidden" }}>
      <div
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: 0,
          width: w + "%",
          background: tint,
          transition: "width 600ms var(--ease-out)",
        }}
      />
      <div
        style={{
          position: "relative",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 10,
        }}
      >
        <span
          style={{
            fontSize: 12,
            color: "var(--fg-2)",
            fontFamily: mono ? "var(--font-mono)" : "inherit",
            whiteSpace: "nowrap",
            overflow: "hidden",
            textOverflow: "ellipsis",
          }}
        >
          {label}
        </span>
        <span className="num" style={{ fontSize: 12, fontWeight: 600, color, flexShrink: 0 }}>
          {valueText != null ? valueText : fmtInt(value ?? 0)}
        </span>
      </div>
      {sub && (
        <div style={{ position: "relative", fontSize: 10, color: "var(--fg-5)", marginTop: 1 }}>
          {sub}
        </div>
      )}
    </div>
  );
}

export function Donut({
  segments,
  size = 120,
  thickness = 16,
  center,
}: {
  segments: { value: number; color: string }[];
  size?: number;
  thickness?: number;
  center?: ReactNode;
}) {
  const total = segments.reduce((s, x) => s + x.value, 0) || 1;
  const r = (size - thickness) / 2;
  const c = 2 * Math.PI * r;
  let offset = 0;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
      <g transform={`rotate(-90 ${size / 2} ${size / 2})`}>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--bg-3)" strokeWidth={thickness} />
        {segments.map((s, i) => {
          const len = (s.value / total) * c;
          const el = (
            <circle
              key={i}
              cx={size / 2}
              cy={size / 2}
              r={r}
              fill="none"
              stroke={s.color}
              strokeWidth={thickness}
              strokeDasharray={`${len} ${c - len}`}
              strokeDashoffset={-offset}
              style={{ transition: "stroke-dasharray 600ms var(--ease-out)" }}
            />
          );
          offset += len;
          return el;
        })}
      </g>
      {center && (
        <foreignObject x="0" y="0" width={size} height={size}>
          <div
            style={{
              width: "100%",
              height: "100%",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            {center}
          </div>
        </foreignObject>
      )}
    </svg>
  );
}

export function ConnectorPill({ connector }: { connector: string }) {
  const c =
    connector === "youtube" ? "var(--red-500)" : connector === "freshdesk" ? "var(--accent-500)" : "var(--fg-3)";
  return (
    <Badge mono color={c} bg="var(--bg-3)" dot>
      {connector}
    </Badge>
  );
}

export function Segmented({
  options,
  value,
  onChange,
  size = "md",
}: {
  options: string[];
  value: string;
  onChange: (v: string) => void;
  size?: "sm" | "md";
}) {
  const h = size === "sm" ? 26 : 30;
  return (
    <div
      style={{
        display: "inline-flex",
        background: "var(--bg-2)",
        border: "1px solid var(--line-1)",
        borderRadius: "var(--radius-md)",
        padding: 2,
        gap: 2,
      }}
    >
      {options.map((o) => {
        const active = o === value;
        return (
          <button
            key={o}
            onClick={() => onChange(o)}
            style={{
              height: h,
              padding: "0 12px",
              border: 0,
              cursor: "pointer",
              borderRadius: "var(--radius-sm)",
              fontFamily: "inherit",
              fontSize: 12,
              fontWeight: 600,
              letterSpacing: ".01em",
              color: active ? "var(--color-on-primary)" : "var(--fg-3)",
              background: active ? "var(--color-primary)" : "transparent",
              transition: "background var(--dur-fast), color var(--dur-fast)",
            }}
          >
            {o}
          </button>
        );
      })}
    </div>
  );
}

export function KV({
  k,
  v,
  mono = true,
  vColor = "var(--fg-2)",
}: {
  k: ReactNode;
  v: ReactNode;
  mono?: boolean;
  vColor?: string;
}) {
  return (
    <div
      style={{
        display: "flex",
        justifyContent: "space-between",
        gap: 12,
        padding: "7px 0",
        borderBottom: "1px solid var(--line-1)",
      }}
    >
      <span style={{ fontSize: 12, color: "var(--fg-4)" }}>{k}</span>
      <span
        style={{
          fontSize: 12,
          color: vColor,
          fontFamily: mono ? "var(--font-mono)" : "inherit",
          textAlign: "right",
        }}
      >
        {v}
      </span>
    </div>
  );
}

export function CmdButton({ children }: { children: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      onClick={() => {
        if (navigator.clipboard) navigator.clipboard.writeText(children);
        setCopied(true);
        setTimeout(() => setCopied(false), 1200);
      }}
      style={{
        display: "inline-flex",
        alignItems: "center",
        gap: 8,
        fontFamily: "var(--font-mono)",
        fontSize: 12,
        color: copied ? "var(--green-400)" : "var(--fg-3)",
        background: "var(--bg-0)",
        border: "1px solid var(--line-1)",
        borderRadius: "var(--radius-md)",
        padding: "7px 11px",
        cursor: "pointer",
      }}
    >
      <span style={{ color: "var(--green-500)" }}>$</span> {children}
      <span style={{ color: copied ? "var(--green-400)" : "var(--fg-5)", marginLeft: 4, fontSize: 10 }}>
        {copied ? "copied" : "copy"}
      </span>
    </button>
  );
}

type ToastKind = "info" | "success" | "error";

export function rgToast(message: string, kind: ToastKind = "info"): void {
  window.dispatchEvent(
    new CustomEvent("rg-toast", { detail: { message, kind, id: Math.random() } }),
  );
}

export function Toaster() {
  const [items, setItems] = useState<{ id: number; message: string; kind: ToastKind }[]>([]);
  useEffect(() => {
    const on = (e: Event) => {
      const it = (e as CustomEvent).detail as { id: number; message: string; kind: ToastKind };
      setItems((xs) => [...xs, it]);
      setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== it.id)), 3000);
    };
    window.addEventListener("rg-toast", on);
    return () => window.removeEventListener("rg-toast", on);
  }, []);
  const tone: Record<ToastKind, string> = {
    info: "var(--accent-500)",
    success: "var(--green-500)",
    error: "var(--red-500)",
  };
  return (
    <div
      style={{
        position: "fixed",
        right: 20,
        bottom: 20,
        zIndex: 60,
        display: "flex",
        flexDirection: "column",
        gap: 8,
        pointerEvents: "none",
      }}
    >
      {items.map((it) => (
        <div
          key={it.id}
          style={{
            minWidth: 240,
            maxWidth: 360,
            background: "var(--bg-2)",
            border: "1px solid var(--line-2)",
            borderLeft: `2px solid ${tone[it.kind]}`,
            borderRadius: "var(--radius-md)",
            boxShadow: "var(--shadow-3)",
            padding: "11px 14px",
            fontSize: 13,
            color: "var(--fg-2)",
            display: "flex",
            alignItems: "center",
            gap: 10,
            animation: "rgSlideIn 220ms var(--ease-out)",
          }}
        >
          <span style={{ width: 7, height: 7, borderRadius: "50%", background: tone[it.kind], flexShrink: 0 }} />
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>{it.message}</span>
        </div>
      ))}
    </div>
  );
}

export function ConfirmModal({
  title,
  body,
  confirmLabel = "Confirm",
  danger,
  onConfirm,
  onClose,
}: {
  title: string;
  body: ReactNode;
  confirmLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onClose: () => void;
}) {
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
          width: 420,
          maxWidth: "92vw",
          background: "var(--color-surface)",
          border: "1px solid var(--line-2)",
          borderRadius: "var(--radius-lg)",
          boxShadow: "var(--shadow-3)",
          overflow: "hidden",
        }}
      >
        <div style={{ padding: "16px 18px", borderBottom: "1px solid var(--line-1)" }}>
          <h3 style={{ fontSize: 15, color: "var(--fg-1)" }}>{title}</h3>
        </div>
        <div style={{ padding: 18, fontSize: 13, color: "var(--fg-3)", lineHeight: 1.55 }}>{body}</div>
        <div
          style={{
            padding: "12px 18px",
            borderTop: "1px solid var(--line-1)",
            display: "flex",
            justifyContent: "flex-end",
            gap: 8,
          }}
        >
          <button
            onClick={onClose}
            style={{
              height: 32,
              padding: "0 14px",
              border: "1px solid var(--line-2)",
              background: "transparent",
              color: "var(--fg-2)",
              borderRadius: "var(--radius-md)",
              fontFamily: "inherit",
              fontSize: 13,
              cursor: "pointer",
            }}
          >
            Cancel
          </button>
          <button
            onClick={() => {
              onConfirm();
              onClose();
            }}
            style={{
              height: 32,
              padding: "0 16px",
              border: 0,
              background: danger ? "var(--red-500)" : "var(--color-primary)",
              color: "#fff",
              borderRadius: "var(--radius-md)",
              fontFamily: "inherit",
              fontSize: 13,
              fontWeight: 600,
              cursor: "pointer",
            }}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </>
  );
}

export function ActionButton({
  children,
  onClick,
  primary,
  danger,
  small,
  disabled,
}: {
  children: ReactNode;
  onClick?: () => void;
  primary?: boolean;
  danger?: boolean;
  small?: boolean;
  disabled?: boolean;
}) {
  const h = small ? 28 : 32;
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        height: h,
        padding: small ? "0 11px" : "0 14px",
        borderRadius: "var(--radius-md)",
        cursor: disabled ? "not-allowed" : "pointer",
        fontFamily: "inherit",
        fontSize: 12,
        fontWeight: 600,
        display: "inline-flex",
        alignItems: "center",
        gap: 7,
        border: primary || danger ? 0 : "1px solid var(--line-2)",
        background: disabled
          ? "var(--bg-3)"
          : primary
            ? "var(--color-primary)"
            : danger
              ? "rgba(239, 68, 68,0.12)"
              : "var(--bg-2)",
        color: disabled
          ? "var(--fg-5)"
          : primary
            ? "var(--color-on-primary)"
            : danger
              ? "var(--red-400)"
              : "var(--fg-2)",
      }}
    >
      {children}
    </button>
  );
}

export function Icon({ name, size = 17 }: { name: string; size?: number }) {
  const paths: Record<string, ReactNode> = {
    activity: <polyline points="3 12 7 12 10 4 14 20 17 12 21 12" />,
    layers: (
      <>
        <polygon points="12 3 21 8 12 13 3 8 12 3" />
        <polyline points="3 13 12 18 21 13" />
      </>
    ),
    bars: (
      <>
        <line x1="5" y1="20" x2="5" y2="11" />
        <line x1="12" y1="20" x2="12" y2="4" />
        <line x1="19" y1="20" x2="19" y2="14" />
      </>
    ),
    search: (
      <>
        <circle cx="11" cy="11" r="7" />
        <line x1="21" y1="21" x2="16.5" y2="16.5" />
      </>
    ),
    db: (
      <>
        <ellipse cx="12" cy="5" rx="8" ry="3" />
        <path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5" />
        <path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3" />
      </>
    ),
    branch: (
      <>
        <circle cx="6" cy="6" r="2.5" />
        <circle cx="6" cy="18" r="2.5" />
        <circle cx="18" cy="8" r="2.5" />
        <path d="M6 8.5v7M18 10.5c0 4-6 2.5-6 6" />
      </>
    ),
    zap: <polygon points="13 2 4 13 11 13 10 22 19 11 12 11 13 2" />,
    sliders: (
      <>
        <line x1="4" y1="8" x2="20" y2="8" />
        <line x1="4" y1="16" x2="20" y2="16" />
        <circle cx="9" cy="8" r="2.2" />
        <circle cx="15" cy="16" r="2.2" />
      </>
    ),
  };
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {paths[name]}
    </svg>
  );
}
