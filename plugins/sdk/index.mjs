import { createInterface } from "node:readline";
import { createHash } from "node:crypto";
import { readFile, stat } from "node:fs/promises";
import { pathToFileURL } from "node:url";

export const MAX_BYTES = 8 * 1024 * 1024;
export const MAX_ITEMS = 50_000;
const MAX_RESPONSE_BYTES = 15 * 1024 * 1024;
// Reserve the JSON-RPC wrapper, including any numeric request ID accepted by serve.
const MAX_SYNC_RESULT_BYTES = MAX_RESPONSE_BYTES - 128;
const jsonBytes = value => Buffer.byteLength(JSON.stringify(value));
function boundedPage(page, detail = "Source checkpoint") {
  if (jsonBytes(page) > MAX_SYNC_RESULT_BYTES) throw new Error(`${detail} exceeds the protocol limit; split the source into smaller selections or reduce individual record sizes`);
  return page;
}
export const hash = value => createHash("sha256").update(value).digest("hex");
export const checkAbort = signal => signal?.throwIfAborted();
export const scalar = value => typeof value === "string" || typeof value === "number";

export function document(id, title, content, metadata = {}) {
  if (typeof id !== "string" || !id.trim() || id.length > 1024 || /[\x00-\x1f]/.test(id)) throw new Error("Invalid source record ID");
  const text = String(content ?? "").trim() || String(title ?? "").trim() || id;
  if (Buffer.byteLength(text) > MAX_BYTES) throw new Error("Source record exceeds content limit");
  return { id, title: String(title ?? id), content: text, metadata: { ...Object.fromEntries(Object.entries(metadata).filter(([, v]) => scalar(v))), content_hash: hash(text) } };
}

export function options(config, allowed) {
  if (!config || typeof config !== "object" || Array.isArray(config)) throw new Error("Configuration must be an object");
  for (const key of Object.keys(config)) if (!allowed.includes(key)) throw new Error(`Unsupported configuration field: ${key}`);
}
export function integer(value, fallback, min, max, name) {
  const n = value ?? fallback;
  if (!Number.isInteger(n) || n < min || n > max) throw new Error(`${name} must be an integer between ${min} and ${max}`);
  return n;
}
export function strings(value, name, { required = false } = {}) {
  if (value === undefined && !required) return [];
  if (!Array.isArray(value) || value.some(v => typeof v !== "string" || !v.trim()) || (required && !value.length)) throw new Error(`${name} must contain nonempty strings`);
  return [...new Set(value)];
}
export function credential(credentials, name = "accessToken") {
  const token = credentials?.[name] ?? (name === "accessToken" ? credentials?.token : undefined);
  if (typeof token !== "string" || !token.trim()) throw new Error(`Authentication required: ${name}`);
  return token;
}
export function apiBase(value, fallback) {
  const url = new URL(value ?? fallback);
  if (url.protocol !== "https:" || url.username || url.password || url.search || url.hash) throw new Error("API base URL must be HTTPS without credentials, query, or fragment");
  return url.href.replace(/\/$/, "");
}

export async function readText(path, max = MAX_BYTES) {
  const info = await stat(path);
  if (!info.isFile() || info.size > max) throw new Error("Source file is not a regular file or exceeds the size limit");
  const bytes = await readFile(path);
  if (bytes.length > max) throw new Error("Source file exceeds the size limit");
  return bytes.toString("utf8");
}

async function bodyText(response) {
  if (!response.body) return "";
  const reader = response.body.getReader();
  const chunks = [];
  let length = 0;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    length += value.length;
    if (length > MAX_BYTES) { await reader.cancel(); throw new Error("Source response exceeds size limit"); }
    chunks.push(Buffer.from(value));
  }
  return Buffer.concat(chunks).toString("utf8");
}

export class Http {
  constructor({ fetcher = fetch, retries = 2 } = {}) { this.fetcher = fetcher; this.retries = retries; }
  async json(url, { signal, headers = {}, method = "GET", body } = {}) {
    for (let attempt = 0; ; attempt++) {
      checkAbort(signal);
      const response = await this.fetcher(url, { method, headers: { Accept: "application/json", ...headers }, body: body === undefined ? undefined : JSON.stringify(body), redirect: "manual", signal: AbortSignal.any([signal ?? new AbortController().signal, AbortSignal.timeout(15_000)]) });
      if ([429, 502, 503, 504].includes(response.status) && attempt < this.retries) {
        const raw = response.headers.get("retry-after");
        const seconds = Number(raw);
        const delay = Math.min(5000, Number.isFinite(seconds) && seconds > 0 ? seconds * 1000 : 500 * 2 ** attempt);
        await response.body?.cancel();
        await new Promise((resolve, reject) => {
          const abort = () => { clearTimeout(timer); reject(new Error("Source operation cancelled")); };
          const timer = setTimeout(() => { signal?.removeEventListener("abort", abort); resolve(); }, delay);
          signal?.addEventListener("abort", abort, { once: true });
          if (signal?.aborted) abort();
        });
        continue;
      }
      if (!response.ok) { await response.body?.cancel(); const error = new Error(`Source API returned HTTP ${response.status}`); error.status = response.status; throw error; }
      const parsed = JSON.parse(await bodyText(response));
      return { data: parsed, headers: response.headers };
    }
  }
}

/** Complete discovery happens before paging records. Checkpoints contain only source descriptors. */
export class SnapshotSource {
  constructor() { this.pageSize = 10; this.archive = false; }
  async sync(checkpoint, config, signal, credentials) {
    this.configure(config ?? {});
    checkAbort(signal);
    const configHash = hash(JSON.stringify(config ?? {}));
    const previous = checkpoint?.phase === "idle" ? checkpoint.state : null;
    if (checkpoint?.phase === "idle") {
      if (checkpoint.version !== 1 || checkpoint.configHash !== configHash) throw new Error("Source configuration changed; reset checkpoint");
      checkpoint = null;
    }
    const run = checkpoint?.run ?? this.beginRun?.(previous);
    this.run = run;
    let items, offset;
    if (checkpoint != null) {
      if (checkpoint.version !== 1 || !Array.isArray(checkpoint.items) || !Number.isInteger(checkpoint.offset) || checkpoint.offset < 0 || checkpoint.offset > checkpoint.items.length) throw new Error("Invalid source checkpoint");
      if (checkpoint.configHash !== configHash) throw new Error("Source configuration changed; reset checkpoint");
      ({ items, offset } = checkpoint);
    } else {
      items = this.discoverPage ? [] : await this.discover(signal, credentials);
      offset = 0;
    }
    if (this.discoverPage && (!checkpoint || checkpoint.phase === "discover")) {
      const page = await this.discoverPage(checkpoint?.discovery ?? null, signal, credentials);
      if (!Array.isArray(page.items) || typeof page.complete !== "boolean") throw new Error("Invalid discovery page");
      const indexed = new Map(items.map(item => [item.id, item]));
      for (const item of page.items) indexed.set(item.id, this.mergeItem ? this.mergeItem(indexed.get(item.id), item) : item);
      items = [...indexed.values()];
      if (items.length > MAX_ITEMS) throw new Error("Source inventory exceeds limit");
      if (!page.complete) {
        const visited = checkpoint?.discoveryVisited ?? [];
        const key = hash(JSON.stringify(page.cursor));
        if (visited.includes(key) || visited.length >= 1000) throw new Error("Source discovery pagination repeated or exceeded its limit");
        return boundedPage({ records: [], deletedIds: [], complete: false, checkpoint: { version: 1, configHash, phase: "discover", discovery: page.cursor, discoveryVisited: [...visited, key], items, offset: 0, ...(run ? { run } : {}) } });
      }
    }
    if (items.length > MAX_ITEMS || items.some(item => !item || typeof item.id !== "string")) throw new Error("Invalid or oversized source inventory");
    const records = [];
    const partial = next => ({ records, deletedIds: [], complete: false, checkpoint: { version: 1, configHash, phase: "records", items, offset: next, ...(run ? { run } : {}) }, progress: { completed: next, total: items.length } });
    const finished = () => ({
      records, deletedIds: [], complete: true,
      checkpoint: this.finishRun ? { version: 1, configHash, phase: "idle", state: this.finishRun(run) } : null,
      progress: { completed: items.length, total: items.length },
      ...(!this.archive && run?.full !== false ? { discoveredIds: items.map(item => item.id) } : {}),
    });
    if (offset === items.length) return boundedPage(finished(), "Source completion metadata");
    // Serialize the potentially large descriptor inventory once, not once per record.
    // Only offset and progress.completed change size as the cursor advances.
    const baseBytes = jsonBytes(partial(0));
    let next = offset, recordBytes = 0;
    for (const item of items.slice(offset, offset + this.pageSize)) {
      checkAbort(signal);
      const result = await this.fetchRecord(item, signal, credentials);
      const addedBytes = result ? jsonBytes(result) : 0;
      const candidate = next + 1;
      const count = records.length + (result ? 1 : 0);
      if (candidate === items.length) {
        if (result) records.push(result);
        const page = finished();
        if (jsonBytes(page) <= MAX_SYNC_RESULT_BYTES) return page;
        if (result) records.pop();
        if (next === offset) throw new Error("Source record and completion metadata exceed the protocol limit; split the source into smaller selections or reduce individual record sizes");
        break;
      }
      const bytes = baseBytes + 2 * (String(candidate).length - 1) + recordBytes + addedBytes + Math.max(0, count - 1);
      if (bytes > MAX_SYNC_RESULT_BYTES) {
        if (next === offset) throw new Error("Source record and checkpoint exceed the protocol limit; split the source into smaller selections or reduce individual record sizes");
        break;
      }
      if (result) records.push(result);
      recordBytes += addedBytes;
      next = candidate;
    }
    return boundedPage(partial(next), "Source record and checkpoint");
  }
}

export function serve(source) {
  const lines = createInterface({ input: process.stdin, crlfDelay: Infinity });
  const pending = new Map();
  let configured = {}, secrets = {};
  const stop = () => { for (const controller of pending.values()) controller.abort(); lines.close(); };
  lines.on("line", line => {
    if (Buffer.byteLength(line) > 16 * 1024 * 1024) { process.stderr.write("Source request too large\n"); stop(); return; }
    let message;
    try { message = JSON.parse(line); } catch { process.stderr.write("Invalid source JSON-RPC input\n"); return; }
    if (message.method === "cancel") { pending.get(message.params?.id)?.abort(); return; }
    if (message.method === "shutdown") { stop(); return; }
    if (message.jsonrpc !== "2.0" || !Number.isInteger(message.id)) return;
    const controller = new AbortController();
    pending.set(message.id, controller);
    Promise.resolve().then(() => {
      switch (message.method) {
        case "initialize":
          if (message.params?.protocolVersion !== 1) throw new Error("Unsupported source protocol version");
          return { protocolVersion: 1, capabilities: ["sync"] };
        case "configure":
          configured = message.params?.config ?? {};
          secrets = message.params?.credentials ?? {};
          return source.configure(configured);
        case "sync":
          if (message.params?.credentials !== undefined) secrets = message.params.credentials;
          return source.sync(message.params?.checkpoint, message.params?.config ?? configured, controller.signal, secrets);
        default: throw new Error("Unsupported source method");
      }
    }).then(result => {
      const response = JSON.stringify({ jsonrpc: "2.0", id: message.id, result });
      if (Buffer.byteLength(response) > MAX_RESPONSE_BYTES) throw new Error("Source response exceeds protocol limit");
      process.stdout.write(response + "\n");
    }).catch(error => {
      // Errors from adapters must not contain response bodies, authorization headers, or tokens.
      let messageText = error instanceof Error ? error.message : "Source operation failed";
      for (const value of Object.values(secrets)) if (typeof value === "string" && value) messageText = messageText.split(value).join("[redacted]");
      process.stdout.write(JSON.stringify({ jsonrpc: "2.0", id: message.id, error: { code: -32000, message: messageText } }) + "\n");
    }).finally(() => pending.delete(message.id));
  });
  lines.on("close", () => { for (const controller of pending.values()) controller.abort(); });
  process.on("SIGTERM", stop);
  process.on("SIGINT", stop);
}

export function main(url, source) {
  if (process.argv[1] && url === pathToFileURL(process.argv[1]).href) serve(source);
}
