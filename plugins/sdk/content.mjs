export function richText(value) {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(richText).filter(Boolean).join("");
  if (!value || typeof value !== "object") return "";
  if (typeof value.plain_text === "string") return value.plain_text;
  if (typeof value.text?.content === "string") return value.text.content;
  if (typeof value.text === "string") return value.text;
  if (value.type === "hardBreak") return "\n";
  const content = richText(value.content);
  return ["paragraph", "heading", "bulletList", "orderedList", "listItem", "codeBlock", "blockquote", "tableRow"].includes(value.type) ? `${content}\n` : content;
}

export async function collectPages(fetchPage, { maxPages = 500, items = data => data, next = data => data.length === 100 } = {}) {
  const all = [];
  for (let page = 1; page <= maxPages; page++) {
    const data = await fetchPage(page, all.length);
    const values = items(data);
    if (!Array.isArray(values)) throw new Error("Invalid source pagination response");
    all.push(...values);
    if (!next(data, page, all.length)) return all;
  }
  throw new Error("Source pagination exceeds limit; refusing partial reconciliation");
}

export function pollingRun(previous, intervalHours, now = Date.now()) {
  if (previous != null && (!Number.isFinite(previous.lastSyncAt) || !Number.isFinite(previous.lastFullAt))) throw new Error("Invalid source polling checkpoint");
  const full = !previous || now - previous.lastFullAt >= intervalHours * 3_600_000;
  return { startedAt: now, full, since: previous ? new Date(previous.lastSyncAt - 10 * 60_000).toISOString() : null, lastFullAt: full ? now : previous.lastFullAt };
}
export const finishPolling = run => ({ lastSyncAt: run.startedAt, lastFullAt: run.lastFullAt });

/** JQL ordering is a top-level suffix, not part of an issue filter. */
export function jqlFilter(jql) {
  let quote = null, depth = 0;
  for (let i = 0; i < jql.length; i++) {
    const c = jql[i];
    if (c === "\\") { i++; continue; }
    if (quote) { if (c === quote) quote = null; continue; }
    if (c === '"' || c === "'") { quote = c; continue; }
    if (c === "(") depth++;
    if (c === ")") depth--;
    if (!depth && /^(?:order)\s+by\b/i.test(jql.slice(i)) && (i === 0 || /\s/.test(jql[i - 1]))) return jql.slice(0, i).trim();
  }
  return jql;
}
