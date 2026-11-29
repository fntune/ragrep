import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const ROOT = "https://aietalks.com";
const MAX_BODY_BYTES = 12 * 1024 * 1024;

function decodeXml(value) {
  return value.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&apos;/g, "'");
}

export function sitemapLocations(xml) {
  return [...xml.matchAll(/<loc>\s*([^<]+)\s*<\/loc>/g)].map(match => decodeXml(match[1].trim()));
}

export function itemsFromLocations(locations, root = ROOT) {
  const origin = new URL(root).origin;
  const items = new Map();
  for (const value of locations) {
    const url = new URL(value);
    if (url.origin !== origin) continue;
    const match = url.pathname.match(/^\/(talks|packs)\/([^/]+)\/?$/);
    if (!match || /^\d{4}$/.test(match[2]) || match[2].endsWith(".md")) continue;
    const kind = match[1] === "talks" ? "talk" : "pack";
    const id = `${kind}:${match[2]}`;
    items.set(id, { id, slug: match[2], kind });
  }
  return [...items.values()].sort((a, b) => a.id.localeCompare(b.id));
}

async function readBody(response) {
  if (!response.body) throw new Error("Empty source response");
  const reader = response.body.getReader();
  const chunks = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > MAX_BODY_BYTES) { await reader.cancel(); throw new Error("Source response exceeds limit"); }
    chunks.push(Buffer.from(value));
  }
  return Buffer.concat(chunks).toString("utf8");
}

export class AieTalksSource {
  constructor({ root = ROOT, fetcher = fetch } = {}) {
    this.root = root;
    this.fetcher = fetcher;
    this.sessionId = null;
    this.requestId = 0;
    this.initialized = false;
    this.pageSize = 10;
  }

  configure(config = {}) {
    const size = config.pageSize ?? 10;
    if (!Number.isInteger(size) || size < 1 || size > 20) throw new Error("pageSize must be an integer from 1 to 20");
    if (Object.keys(config).some(key => key !== "pageSize")) throw new Error("Unsupported AIETalks configuration field");
    this.pageSize = size;
    return {};
  }

  async request(url, options, signal) {
    for (let attempt = 0; ; attempt++) {
      const response = await this.fetcher(url, { ...options, signal: AbortSignal.any([signal ?? new AbortController().signal, AbortSignal.timeout(20_000)]) });
      if ((response.status === 429 || response.status === 503) && attempt < 2) {
        const retry = Number(response.headers.get("retry-after"));
        const wait = Math.min(10_000, Number.isFinite(retry) && retry > 0 ? retry * 1000 : 1000 * 2 ** attempt);
        await response.body?.cancel();
        await new Promise((resolve, reject) => {
          const abort = () => { clearTimeout(timer); reject(new Error("cancelled")); };
          const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); resolve(); }, wait);
          signal?.addEventListener("abort", abort, { once: true });
        });
        continue;
      }
      if (!response.ok) throw new Error(`AIETalks returned HTTP ${response.status}`);
      return response;
    }
  }

  async rpc(method, params, signal) {
    const id = ++this.requestId;
    const headers = { "Content-Type": "application/json", Accept: "application/json, text/event-stream", "MCP-Protocol-Version": "2025-03-26" };
    if (this.sessionId) headers["Mcp-Session-Id"] = this.sessionId;
    const response = await this.request(`${this.root}/mcp`, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", id, method, params }) }, signal);
    this.sessionId = response.headers.get("mcp-session-id") ?? this.sessionId;
    const body = await readBody(response);
    const messages = response.headers.get("content-type")?.includes("event-stream")
      ? body.split(/\r?\n\r?\n/).flatMap(event => {
        const data = event.split(/\r?\n/).filter(line => line.startsWith("data:")).map(line => line.slice(5).trim()).join("\n");
        return data ? [JSON.parse(data)] : [];
      }) : [JSON.parse(body)];
    const message = messages.find(entry => entry.id === id);
    if (!message || message.error) throw new Error(message?.error?.message ?? "Invalid MCP response");
    return message.result;
  }

  async initialize(signal) {
    if (this.initialized) return;
    await this.rpc("initialize", { protocolVersion: "2025-03-26", capabilities: {}, clientInfo: { name: "ragrep-aietalks", version: "1.0.0" } }, signal);
    const headers = { "Content-Type": "application/json", Accept: "application/json, text/event-stream", "MCP-Protocol-Version": "2025-03-26" };
    if (this.sessionId) headers["Mcp-Session-Id"] = this.sessionId;
    const response = await this.request(`${this.root}/mcp`, { method: "POST", headers, body: JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) }, signal);
    await response.body?.cancel();
    this.initialized = true;
  }

  async discover(signal) {
    const urls = [];
    const queue = [`${this.root}/sitemap-index.xml`];
    const visited = new Set();
    while (queue.length) {
      const url = queue.shift();
      if (visited.has(url)) continue;
      if (visited.size >= 100) throw new Error("Too many sitemap documents");
      if (new URL(url).origin !== new URL(this.root).origin) throw new Error("Sitemap escaped the source origin");
      visited.add(url);
      const xml = await readBody(await this.request(url, {}, signal));
      const locations = sitemapLocations(xml);
      if (/<sitemapindex[\s>]/.test(xml)) queue.push(...locations);
      else if (/<urlset[\s>]/.test(xml)) urls.push(...locations);
      else throw new Error("Invalid sitemap; refusing reconciliation");
    }
    const items = itemsFromLocations(urls, this.root);
    if (!items.length) throw new Error("Empty sitemap; refusing reconciliation");
    return items;
  }

  async fetchRecord(item, signal) {
    const result = await this.rpc("tools/call", { name: item.kind === "talk" ? "fetch" : "get_pack", arguments: { id: item.slug } }, signal);
    if (result?.isError) throw new Error(`MCP could not fetch ${item.id}`);
    let record = result?.structuredContent;
    if (!record) {
      const text = result?.content?.find(entry => entry.type === "text")?.text;
      if (typeof text !== "string") throw new Error(`Missing content for ${item.id}`);
      record = JSON.parse(text);
    }
    if (typeof record?.text !== "string" || !record.text.trim() || typeof record.title !== "string" || typeof record.url !== "string") throw new Error(`Invalid content for ${item.id}`);
    const metadata = { source_url: record.url, source_name: "AIE Talks", content_kind: item.kind === "talk" ? "talk_summary" : "curated_pack", citation_kind: "url", channel: "AI Engineer" };
    for (const key of ["youtube_url", "speakers", "event", "duration"]) {
      if (typeof record.metadata?.[key] === "string") metadata[key] = record.metadata[key];
    }
    if (Array.isArray(record.metadata?.tags)) metadata.tags = record.metadata.tags.filter(value => typeof value === "string").join(", ");
    const published = record.text.match(/^Published:\s*(.+)$/m)?.[1];
    if (published) metadata.updated_at = published;
    return { id: item.id, title: record.title, content: record.text, metadata };
  }

  async sync(checkpoint, config, signal) {
    if (config) this.configure(config);
    let items, offset;
    if (checkpoint !== null && checkpoint !== undefined) {
      if (checkpoint.version !== 1 || !Array.isArray(checkpoint.items) || !Number.isInteger(checkpoint.offset) || checkpoint.offset < 0 || checkpoint.offset > checkpoint.items.length) throw new Error("Invalid AIETalks checkpoint");
      items = checkpoint.items;
      offset = checkpoint.offset;
      if (items.some(item => !item || !["talk", "pack"].includes(item.kind) || typeof item.slug !== "string" || !item.slug || item.id !== `${item.kind}:${item.slug}`)) throw new Error("Invalid checkpoint item");
    } else {
      items = await this.discover(signal);
      offset = 0;
    }
    await this.initialize(signal);
    const page = items.slice(offset, offset + this.pageSize);
    const records = [];
    for (let start = 0; start < page.length; start += 2) {
      const batch = await Promise.all(page.slice(start, start + 2).map(item => this.fetchRecord(item, signal)));
      records.push(...batch);
    }
    const next = offset + page.length;
    const complete = next >= items.length;
    return { records, deletedIds: [], progress: { completed: next, total: items.length }, checkpoint: complete ? null : { version: 1, items, offset: next }, complete,
      ...(complete ? { discoveredIds: items.map(item => item.id) } : {}) };
  }
}

export function serve(source = new AieTalksSource()) {
  const pending = new Map();
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const stop = () => { for (const controller of pending.values()) controller.abort(); lines.close(); };
  lines.on("line", line => {
    let message;
    try { message = JSON.parse(line); } catch { process.stderr.write("Invalid JSON-RPC input\n"); return; }
    if (message.method === "cancel") { pending.get(message.params?.id)?.abort(); return; }
    if (message.method === "shutdown") { stop(); return; }
    if (message.jsonrpc !== "2.0" || message.id === undefined) return;
    const controller = new AbortController();
    pending.set(message.id, controller);
    Promise.resolve().then(() => {
      switch (message.method) {
        case "initialize": return { protocolVersion: 1, capabilities: ["sync", "full-reconciliation"] };
        case "configure": return source.configure(message.params?.config ?? {});
        case "sync": return source.sync(message.params?.checkpoint, message.params?.config, controller.signal);
        default: throw new Error(`Unsupported method: ${message.method}`);
      }
    }).then(result => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: message.id, result }) + "\n"),
      error => process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: message.id, error: { code: -32000, message: error instanceof Error ? error.message : String(error) } }) + "\n"))
      .finally(() => pending.delete(message.id));
  });
  lines.on("close", () => { for (const controller of pending.values()) controller.abort(); });
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) serve();
