import https from "node:https";
import http from "node:http";
import { lookup } from "node:dns/promises";
import { isIP } from "node:net";

export function isPublicAddress(address) {
  if (isIP(address) === 4) {
    const [a, b] = address.split(".").map(Number);
    return !(a === 0 || a === 10 || a === 127 || a >= 224 || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127) || (a === 198 && [18, 19].includes(b)) || (a === 192 && b === 0));
  }
  if (isIP(address) === 6) {
    const v = address.toLowerCase();
    // Reject local/reserved and IPv4-mapped forms; only public global-unicast is used.
    return /^[23][0-9a-f]{0,3}:/.test(v) && !v.startsWith("2001:db8:");
  }
  return false;
}

function decode(text) {
  return text.replace(/&#(x[\da-f]+|\d+);/gi, (_, n) => {
    const code = n[0].toLowerCase() === "x" ? parseInt(n.slice(1), 16) : Number(n);
    return code > 0 && code <= 0x10ffff ? String.fromCodePoint(code) : "";
  }).replace(/&(amp|lt|gt|quot|apos|nbsp);/g, (_, name) => ({ amp: "&", lt: "<", gt: ">", quot: '"', apos: "'", nbsp: " " })[name]);
}

export function readableText(html) {
  const cleaned = html.replace(/<(script|style|svg|nav|footer|header|noscript)\b[^>]*>[\s\S]*?<\/\1>/gi, " ");
  const main = cleaned.match(/<(?:article|main)\b[^>]*>([\s\S]*?)<\/(?:article|main)>/i)?.[1] ?? cleaned.match(/<body\b[^>]*>([\s\S]*?)<\/body>/i)?.[1] ?? cleaned;
  return decode(main.replace(/<\/(?:p|div|li|h[1-6]|section)>|<br\s*\/?>/gi, "\n").replace(/<[^>]*>/g, " ")).replace(/[\t ]+/g, " ").replace(/\n\s*\n+/g, "\n\n").trim().slice(0, 100_000);
}

/** Public pages never receive browser cookies or source credentials. DNS answers are pinned. */
export async function fetchPublicPage(value, { signal, resolver = lookup, request } = {}) {
  let url = new URL(value);
  for (let redirects = 0; redirects <= 4; redirects++) {
    signal?.throwIfAborted();
    if (!["http:", "https:"].includes(url.protocol) || url.username || url.password || (url.port && !["80", "443"].includes(url.port))) throw new Error("Unsupported public page URL");
    const host = url.hostname.replace(/^\[|\]$/g, "");
    const addresses = await resolver(host, { all: true, verbatim: true });
    if (!addresses.length || addresses.some(item => !isPublicAddress(item.address))) throw new Error("Page resolves to a non-public network");
    const target = addresses[0];
    const response = await new Promise((resolve, reject) => {
      const send = request ?? (url.protocol === "https:" ? https.request : http.request);
      const req = send(url, {
        method: "GET", signal, timeout: 10_000,
        headers: { "User-Agent": "ragrep/1.0 public-bookmark-reader", Accept: "text/html,text/plain" },
        lookup: (_hostname, options, callback) => {
          if (options?.all) callback(null, [target]); else callback(null, target.address, target.family);
        },
      }, res => {
        if ([301, 302, 303, 307, 308].includes(res.statusCode)) { res.resume(); resolve({ redirect: res.headers.location }); return; }
        if (res.statusCode !== 200) { res.resume(); reject(new Error(`Page returned HTTP ${res.statusCode}`)); return; }
        const type = String(res.headers["content-type"] ?? "");
        if (!/^text\/(?:html|plain)\b/i.test(type)) { res.resume(); reject(new Error("Unsupported public page content type")); return; }
        const chunks = []; let bytes = 0;
        res.on("data", chunk => { bytes += chunk.length; if (bytes > 2 * 1024 * 1024) res.destroy(new Error("Page exceeds size limit")); else chunks.push(chunk); });
        res.on("error", reject);
        res.on("end", () => resolve({ text: Buffer.concat(chunks).toString("utf8"), type }));
      });
      req.on("timeout", () => req.destroy(new Error("Page extraction timed out")));
      req.on("error", reject);
      req.end();
    });
    if (response.redirect) { url = new URL(response.redirect, url); continue; }
    if (response.text === undefined) throw new Error("Invalid page redirect");
    return response.type.startsWith("text/html") ? readableText(response.text) : response.text.slice(0, 100_000);
  }
  throw new Error("Too many page redirects");
}
