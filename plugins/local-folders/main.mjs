import path from "node:path";
import { pathToFileURL } from "node:url";
import { SnapshotSource, document, options, strings, integer, readText, hash, main, MAX_BYTES, MAX_ITEMS } from "../sdk/index.mjs";
import { filesInRoot, safeFile, vanished } from "../sdk/files.mjs";

const TEXT_EXTENSIONS = [".md", ".mdx", ".txt", ".jsonl", ".rst", ".org", ".csv", ".json"];
const CODE_EXTENSIONS = [...TEXT_EXTENSIONS, ".rs", ".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".swift", ".go", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".rb", ".sh", ".zsh", ".bash", ".sql", ".toml", ".yaml", ".yml", ".html", ".css", ".scss", ".vue", ".svelte", ".proto", ".graphql", ".ex", ".exs", ".tf"];

export class LocalFoldersSource extends SnapshotSource {
  constructor() { super(); this.cache = new Map(); }
  configure(config = {}) {
    options(config, ["paths", "mode", "extensions", "pageSize", "maxFileBytes"]);
    this.paths = strings(config.paths, "paths", { required: true });
    this.mode = config.mode ?? "memory";
    if (!["memory", "code"].includes(this.mode)) throw new Error("mode must be memory or code");
    this.extensions = config.extensions === undefined ? (this.mode === "code" ? CODE_EXTENSIONS : TEXT_EXTENSIONS) : strings(config.extensions, "extensions", { required: true }).map(x => x.startsWith(".") ? x.toLowerCase() : `.${x.toLowerCase()}`);
    this.pageSize = integer(config.pageSize, 10, 1, 50, "pageSize");
    this.maxFileBytes = integer(config.maxFileBytes, 2 * 1024 * 1024, 1, MAX_BYTES, "maxFileBytes");
    return {};
  }
  async load(item) {
    await safeFile(item.root, item.file);
    let file = this.cache.get(item.file);
    if (!file) {
      if (this.cache.size >= 4) this.cache.delete(this.cache.keys().next().value);
      const text = await readText(item.file, this.maxFileBytes);
      file = { text, digest: hash(text), rows: undefined };
      this.cache.set(item.file, file);
    }
    return file;
  }
  async discover(signal) {
    this.cache.clear();
    const items = [];
    for (const root of this.paths) {
      for (const item of await filesInRoot(root, { extensions: this.extensions, git: this.mode === "code", signal })) {
        if (item.size > this.maxFileBytes) continue;
        const id = `${hash(item.root).slice(0, 16)}:${item.relative}`;
        const file = await this.load(item);
        const { text, digest } = file;
        if (text.includes("\0")) continue;
        if (path.extname(item.file).toLowerCase() === ".jsonl" && this.mode === "memory") {
          const rows = lines(file);
          const seen = new Map();
          for (let line = 0; line < rows.length; line++) {
            if (!rows[line].trim()) continue;
            let record;
            try { record = JSON.parse(rows[line]); } catch { throw new Error(`Malformed JSONL in ${item.relative} at line ${line + 1}`); }
            if (!record || typeof record !== "object") throw new Error(`Invalid JSONL record in ${item.relative}`);
            const key = String(record.external_id ?? record.id ?? line + 1);
            seen.set(key, { ...item, id: `${id}:${key}`, line, fingerprint: digest });
          }
          items.push(...seen.values());
        } else if (text.trim()) items.push({ ...item, id, fingerprint: digest });
        if (items.length > MAX_ITEMS) throw new Error("Source inventory exceeds record limit");
      }
    }
    return items.sort((a, b) => a.id.localeCompare(b.id));
  }
  async fetchRecord(item) {
    const file = await this.load(item).catch(vanished);
    if (file === null) return null;
    // A changing JSONL file can move line offsets. Retain its old records until the next inventory.
    if (item.line !== undefined && file.digest !== item.fingerprint) return null;
    const metadata = { source_kind: this.mode === "code" ? "code" : "memory", source_url: pathToFileURL(item.file).href, file_path: item.file, relative_path: item.relative, updated_at: item.modified, line_start: 1 };
    if (item.line !== undefined) {
      const row = JSON.parse(lines(file)[item.line]);
      const content = typeof row.content === "string" ? row.content : typeof row.body === "string" ? row.body : JSON.stringify(row);
      return document(item.id, row.title ?? item.relative, content, { ...metadata, source_url: row.source_url ?? row.url ?? metadata.source_url, external_id: String(row.external_id ?? row.id ?? item.line + 1), occurred_at: row.occurred_at, updated_at: row.updated_at ?? row.occurred_at ?? item.modified, line_start: item.line + 1 });
    }
    return document(item.id, item.relative, file.text, metadata);
  }
}

function lines(file) {
  file.rows ??= file.text.split(/\r?\n/);
  return file.rows;
}
main(import.meta.url, new LocalFoldersSource());
