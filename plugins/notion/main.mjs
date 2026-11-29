import { Http, apiBase, credential, document, options, strings, integer, main, MAX_ITEMS, MAX_BYTES, hash, checkAbort } from "../sdk/index.mjs";
import { richText } from "../sdk/content.mjs";

function notionId(value) {
  if (!/^(?:[\da-f]{32}|[\da-f]{8}-[\da-f]{4}-[\da-f]{4}-[\da-f]{4}-[\da-f]{12})$/i.test(value)) throw new Error("Notion roots must use page/data-source IDs");
  return value.replaceAll("-", "").toLowerCase();
}

/** One upstream page per sync call; block traversal is durable and resumable. */
export class NotionSource {
  constructor({ http = new Http() } = {}) { this.http = http; }
  configure(config = {}) {
    options(config, ["pages", "dataSources", "apiBase", "pageSize"]);
    this.pages = strings(config.pages, "pages").map(notionId);
    this.dataSources = strings(config.dataSources, "dataSources").map(notionId);
    if (!this.pages.length && !this.dataSources.length) throw new Error("Select Notion pages or dataSources");
    this.base = apiBase(config.apiBase, "https://api.notion.com/v1");
    this.pageSize = integer(config.pageSize, 100, 1, 100, "pageSize");
    return {};
  }
  headers(credentials) { return { Authorization: `Bearer ${credential(credentials)}`, "Content-Type": "application/json", "Notion-Version": "2025-09-03" }; }
  async sync(checkpoint, config, signal, credentials) {
    this.configure(config ?? {});
    checkAbort(signal);
    const digest = hash(JSON.stringify(config ?? {}));
    const state = checkpoint == null ? { version: 1, configHash: digest, queue: [], known: [], seen: [], current: null, step: 0 } : structuredClone(checkpoint);
    if (state.version !== 1 || state.configHash !== digest || !Array.isArray(state.queue) || !Array.isArray(state.known) || !Array.isArray(state.seen) || !Number.isInteger(state.step)) throw new Error("Invalid Notion checkpoint");
    const enqueue = (kind, id) => {
      id = notionId(id);
      const key = `${kind}:${id}`;
      if (!state.known.includes(key)) { state.known.push(key); state.queue.push({ kind, id }); }
      if (state.known.length > MAX_ITEMS) throw new Error("Notion inventory exceeds limit");
    };
    if (!checkpoint) {
      for (const id of this.pages) enqueue("page", id);
      for (const id of this.dataSources) enqueue("dataSource", id);
    }
    const headers = this.headers(credentials), records = [];
    const request = async (route, body) => (await this.http.json(`${this.base}${route}`, { signal, headers, ...(body ? { method: "POST", body } : {}) })).data;
    const validatePage = data => {
      if (!Array.isArray(data.results) || typeof data.has_more !== "boolean") throw new Error("Invalid Notion paginated response");
      if (data.has_more && (typeof data.next_cursor !== "string" || !data.next_cursor)) throw new Error("Missing Notion pagination cursor");
    };
    if (state.current) {
      const current = state.current;
      if (!Array.isArray(current.blocks) || !Array.isArray(current.lines) || !current.blocks.length) throw new Error("Invalid Notion block checkpoint");
      const block = current.blocks.shift();
      const query = new URLSearchParams({ page_size: String(this.pageSize), ...(block.cursor ? { start_cursor: block.cursor } : {}) });
      const data = await request(`/blocks/${notionId(block.id)}/children?${query}`);
      validatePage(data);
      if (data.has_more) {
        if (data.next_cursor === block.cursor) throw new Error("Notion pagination did not advance");
        current.blocks.unshift({ ...block, cursor: data.next_cursor });
      }
      for (const child of data.results) {
        if (child.in_trash || child.archived) continue;
        const value = child[child.type] ?? {};
        if (child.type === "child_page") { enqueue("page", child.id); continue; }
        if (child.type === "child_database") { enqueue("database", child.id); continue; }
        if (Array.isArray(value.rich_text)) current.lines.push(richText(value.rich_text));
        if (Array.isArray(value.cells)) current.lines.push(value.cells.map(richText).join(" | "));
        if (["bookmark", "link_preview", "embed"].includes(child.type) && typeof value.url === "string") current.lines.push(value.url);
        if (typeof value.expression === "string") current.lines.push(value.expression);
        if (child.has_children) {
          const id = notionId(child.id);
          if (current.visited.includes(id)) throw new Error("Notion block cycle");
          current.visited.push(id); current.blocks.push({ id });
        }
      }
      if (current.visited.length > 5000 || Buffer.byteLength(current.lines.join("\n")) > MAX_BYTES) throw new Error("Notion page exceeds content limit");
      if (!current.blocks.length) {
        records.push(document(current.id, current.title, `${current.title}\n\n${current.lines.filter(Boolean).join("\n\n")}`, { source_kind: "notion", source_url: current.url, page_id: current.id, updated_at: current.updated, created_at: current.created }));
        state.seen.push(current.id); state.current = null;
      }
    } else if (state.queue.length) {
      const task = state.queue.shift();
      const id = notionId(task.id);
      if (task.kind === "page") {
        const page = await request(`/pages/${id}`);
        if (page.object !== "page") throw new Error("Invalid Notion page response");
        if (!page.in_trash && !page.archived) {
          const title = Object.values(page.properties ?? {}).filter(value => value?.type === "title").map(value => richText(value.title)).join(" ") || "Untitled Notion page";
          state.current = { id, title, url: page.url, updated: page.last_edited_time, created: page.created_time, lines: [], blocks: [{ id }], visited: [id] };
        }
      } else if (task.kind === "database") {
        const database = await request(`/databases/${id}`);
        if (!Array.isArray(database.data_sources)) throw new Error("Invalid Notion database response");
        for (const source of database.data_sources) enqueue("dataSource", source.id);
      } else if (task.kind === "dataSource") {
        const data = await request(`/data_sources/${id}/query`, { page_size: this.pageSize, ...(task.cursor ? { start_cursor: task.cursor } : {}) });
        validatePage(data);
        for (const page of data.results) { if (page.object !== "page") throw new Error("Invalid Notion data-source page"); if (!page.in_trash && !page.archived) enqueue("page", page.id); }
        if (data.has_more) { if (data.next_cursor === task.cursor) throw new Error("Notion pagination did not advance"); state.queue.unshift({ ...task, cursor: data.next_cursor }); }
      } else throw new Error("Invalid Notion traversal task");
    }
    state.step++;
    if (state.step > 9500) throw new Error("Notion traversal exceeds limit; narrow the selected roots");
    const complete = !state.current && !state.queue.length;
    return { records, deletedIds: [], complete, checkpoint: complete ? null : state, ...(complete ? { discoveredIds: state.seen, progress: { completed: state.seen.length, total: state.seen.length } } : {}) };
  }
}
main(import.meta.url, new NotionSource());
