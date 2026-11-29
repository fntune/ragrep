import path from "node:path";
import os from "node:os";
import { pathToFileURL } from "node:url";
import { SnapshotSource, document, options, strings, integer, readText, hash, main, MAX_BYTES } from "../sdk/index.mjs";
import { filesInRoot, safeFile, vanished } from "../sdk/files.mjs";

function messageText(value) {
  if (typeof value === "string") return value;
  if (!Array.isArray(value)) return "";
  return value.flatMap(block => {
    if (block?.type === "text" && typeof block.text === "string") return [block.text];
    if (block?.type === "tool_result") return [messageText(block.content)];
    return [];
  }).filter(Boolean).join("\n");
}

export function parseSession(text) {
  const messages = new Map();
  let cwd = "", title = "", timestamp = "", sessionId = "";
  const lines = text.split(/\r?\n/);
  for (let index = 0; index < lines.length; index++) {
    if (!lines[index].trim()) continue;
    let value;
    try { value = JSON.parse(lines[index]); } catch {
      if (index === lines.length - 1 && !text.endsWith("\n")) break;
      throw new Error(`Malformed Claude transcript at line ${index + 1}`);
    }
    if (typeof value.cwd === "string") cwd = value.cwd;
    if (typeof value.sessionId === "string") sessionId = value.sessionId;
    if (typeof value.timestamp === "string" && value.timestamp > timestamp) timestamp = value.timestamp;
    const role = value.message?.role ?? value.type;
    if (!["user", "assistant"].includes(role)) continue;
    const content = messageText(value.message?.content ?? value.content);
    if (!content.trim()) continue;
    if (!title && role === "user") title = content.split("\n")[0].slice(0, 200);
    messages.set(value.uuid ?? value.message?.id ?? hash(`${role}:${content}`), `${role}: ${content}`);
  }
  return { content: [...messages.values()].join("\n\n"), cwd, title, timestamp, sessionId };
}

export class ClaudeCodeSource extends SnapshotSource {
  constructor() { super(); this.archive = true; }
  configure(config = {}) {
    options(config, ["paths", "projects", "excludeSessions", "pageSize", "maxFileBytes"]);
    this.paths = config.paths === undefined ? [path.join(process.env.CLAUDE_CONFIG_DIR ?? path.join(os.homedir(), ".claude"), "projects")] : strings(config.paths, "paths", { required: true });
    this.projects = strings(config.projects, "projects");
    this.excluded = new Set(strings(config.excludeSessions, "excludeSessions"));
    this.pageSize = integer(config.pageSize, 5, 1, 20, "pageSize");
    this.maxFileBytes = integer(config.maxFileBytes, MAX_BYTES, 1, MAX_BYTES, "maxFileBytes");
    return {};
  }
  async discover(signal) {
    const items = [];
    for (const root of this.paths) for (const file of await filesInRoot(root, { extensions: [".jsonl", ".md", ".txt"], signal })) {
      if (file.size > this.maxFileBytes) continue;
      const session = path.basename(file.file, path.extname(file.file));
      if (this.excluded.has(session)) continue;
      if (this.projects.length && !this.projects.some(project => file.relative.split(path.sep).includes(project))) continue;
      items.push({ ...file, id: `${hash(file.root).slice(0, 12)}:${file.relative}`, session });
    }
    return items;
  }
  async fetchRecord(item) {
    const text = await safeFile(item.root, item.file).then(() => readText(item.file, this.maxFileBytes)).catch(vanished);
    if (text === null) return null;
    const parsed = item.file.endsWith(".jsonl") ? parseSession(text) : { content: text, title: item.session };
    if (!parsed.content.trim()) return null;
    return document(item.id, parsed.title || item.session, parsed.content, { source_kind: "claude_code", source_url: pathToFileURL(item.file).href, file_path: item.file, project_path: parsed.cwd ?? "", session_id: parsed.sessionId || item.session, updated_at: parsed.timestamp || item.modified, retained_archive: "true" });
  }
}
main(import.meta.url, new ClaudeCodeSource());
