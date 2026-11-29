import { SnapshotSource, Http, apiBase, credential, document, options, integer, main, hash } from "../sdk/index.mjs";
import { richText, collectPages, pollingRun, finishPolling, jqlFilter } from "../sdk/content.mjs";

export class JiraSource extends SnapshotSource {
  constructor({ http = new Http() } = {}) { super(); this.http = http; }
  configure(config = {}) {
    options(config, ["site", "jql", "pageSize", "fullSyncIntervalHours"]);
    if (typeof config.site !== "string" || typeof config.jql !== "string" || !config.jql.trim()) throw new Error("Jira requires site and nonempty jql");
    this.site = apiBase(config.site);
    this.jql = config.jql;
    this.pageSize = integer(config.pageSize, 5, 1, 10, "pageSize");
    this.fullSyncIntervalHours = integer(config.fullSyncIntervalHours, 24, 1, 168, "fullSyncIntervalHours");
    return {};
  }
  beginRun(previous) { return pollingRun(previous, this.fullSyncIntervalHours); }
  finishRun(run) { return finishPolling(run); }
  headers(credentials) {
    const token = credential(credentials);
    return { "Content-Type": "application/json", Authorization: credentials?.email ? `Basic ${Buffer.from(`${credentials.email}:${token}`).toString("base64")}` : `Bearer ${token}` };
  }
  async endpoint(signal, credentials) {
    if (credentials?.email) return this.site;
    const token = credential(credentials);
    const identity = hash(`${this.site}:${token}`);
    if (this.oauthSite?.identity === identity) return this.oauthSite.base;
    // OAuth 3LO uses Atlassian's gateway, while API-token basic auth uses the
    // tenant URL. Resolve the selected site without persisting token material.
    const { data } = await this.http.json("https://api.atlassian.com/oauth/token/accessible-resources", { signal, headers: { Authorization: `Bearer ${token}` } });
    if (!Array.isArray(data)) throw new Error("Invalid Jira accessible-resources response");
    const site = data.find(resource => typeof resource.url === "string" && resource.url.replace(/\/$/, "") === this.site);
    if (!site || typeof site.id !== "string" || !/^[A-Za-z0-9-]{1,128}$/.test(site.id)) throw new Error("Authentication required: the Jira OAuth grant cannot access the configured site");
    this.oauthSite = { identity, base: `https://api.atlassian.com/ex/jira/${site.id}` };
    return this.oauthSite.base;
  }
  async discoverPage(cursor, signal, credentials) {
    const token = cursor?.nextPageToken;
    if (cursor && (typeof token !== "string" || !token)) throw new Error("Invalid Jira discovery checkpoint");
    const minutes = this.run?.since ? Math.max(1, Math.ceil((Date.now() - Date.parse(this.run.since)) / 60000)) : 10;
    const jql = this.run?.full === false ? `(${jqlFilter(this.jql)}) AND updated >= -${minutes}m ORDER BY updated ASC` : this.jql;
    const base = await this.endpoint(signal, credentials);
    const { data } = await this.http.json(`${base}/rest/api/3/search/jql`, { method: "POST", signal, headers: this.headers(credentials), body: { jql, fields: ["id", "key"], maxResults: 100, ...(token ? { nextPageToken: token } : {}) } });
    if (!Array.isArray(data.issues)) throw new Error("Invalid Jira inventory response");
    const items = data.issues.map(issue => {
      if (typeof issue.id !== "string" || typeof issue.key !== "string") throw new Error("Invalid Jira issue identity");
      return { id: issue.id, key: issue.key };
    });
    const next = data.nextPageToken;
    if ((data.isLast === false && !next) || (next && (typeof next !== "string" || next === token))) throw new Error("Invalid Jira pagination token");
    return { items, complete: !next, cursor: next ? { nextPageToken: next } : null };
  }
  async fetchRecord(item, signal, credentials) {
    const headers = this.headers(credentials);
    const base = await this.endpoint(signal, credentials);
    const { data: issue } = await this.http.json(`${base}/rest/api/3/issue/${encodeURIComponent(item.id)}?fields=summary,description,status,updated,created,labels,assignee`, { headers, signal });
    if (!issue.fields || typeof issue.key !== "string") throw new Error("Invalid Jira issue response");
    const comments = await collectPages(async (_page, startAt) => {
      const { data } = await this.http.json(`${base}/rest/api/3/issue/${encodeURIComponent(item.id)}/comment?startAt=${startAt}&maxResults=100`, { headers, signal });
      if (data.startAt !== undefined && data.startAt !== startAt) throw new Error("Jira comment pagination did not advance");
      return data;
    }, { maxPages: 100, items: data => data.comments, next: (data, _page, count) => { if (!Number.isInteger(data.total)) throw new Error("Missing Jira comment total"); if (count < data.total && !data.comments.length) throw new Error("Incomplete Jira comments"); return count < data.total; } });
    const title = `${issue.key}: ${issue.fields.summary ?? ""}`;
    const content = [title, richText(issue.fields.description), ...comments.map(comment => `${comment.author?.displayName ?? "Comment"}: ${richText(comment.body)}`)].filter(Boolean).join("\n\n");
    return document(item.id, title, content, { source_kind: "jira", source_url: `${this.site}/browse/${encodeURIComponent(issue.key)}`, issue_key: issue.key, status: issue.fields.status?.name, updated_at: issue.fields.updated, created_at: issue.fields.created, labels: (issue.fields.labels ?? []).join(","), assignee: issue.fields.assignee?.displayName });
  }
}
main(import.meta.url, new JiraSource());
