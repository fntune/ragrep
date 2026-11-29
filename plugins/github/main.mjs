import { SnapshotSource, Http, apiBase, credential, document, options, strings, integer, main } from "../sdk/index.mjs";
import { collectPages, pollingRun, finishPolling } from "../sdk/content.mjs";

export class GitHubSource extends SnapshotSource {
  constructor({ http = new Http() } = {}) { super(); this.http = http; }
  configure(config = {}) {
    options(config, ["repositories", "apiBase", "pageSize", "fullSyncIntervalHours"]);
    this.repositories = strings(config.repositories, "repositories", { required: true });
    if (this.repositories.some(repo => !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo))) throw new Error("Repositories must use owner/name format");
    this.base = apiBase(config.apiBase, "https://api.github.com");
    this.pageSize = integer(config.pageSize, 5, 1, 10, "pageSize");
    this.fullSyncIntervalHours = integer(config.fullSyncIntervalHours, 24, 1, 168, "fullSyncIntervalHours");
    return {};
  }
  beginRun(previous) { return pollingRun(previous, this.fullSyncIntervalHours); }
  finishRun(run) { return finishPolling(run); }
  mergeItem(previous, item) { return { ...previous, ...item, pull: Boolean(previous?.pull || item.pull) }; }
  headers(credentials) { return { Authorization: `Bearer ${credential(credentials)}`, Accept: "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28" }; }
  async discoverPage(cursor, signal, credentials) {
    const repository = cursor?.repository ?? 0, page = cursor?.page ?? 1, phase = cursor?.phase ?? 0;
    const incremental = this.run?.full === false;
    if (!Number.isInteger(repository) || repository < 0 || repository >= this.repositories.length || !Number.isInteger(page) || page < 1 || page > 500 || ![0, 1, 2].includes(phase) || (!incremental && phase)) throw new Error("Invalid GitHub discovery checkpoint");
    const repo = this.repositories[repository];
    const routes = ["issues", "issues/comments", "pulls/comments"];
    const url = new URL(`${this.base}/repos/${repo}/${routes[phase]}`);
    url.searchParams.set("per_page", "100"); url.searchParams.set("page", String(page));
    url.searchParams.set("sort", incremental ? "updated" : "created"); url.searchParams.set("direction", "asc");
    if (!phase) url.searchParams.set("state", "all");
    if (incremental) url.searchParams.set("since", this.run.since);
    const { data, headers } = await this.http.json(url, { signal, headers: this.headers(credentials) });
    if (!Array.isArray(data)) throw new Error("Invalid GitHub inventory response");
    const items = data.map(issue => {
      const number = !phase ? issue.number : Number((phase === 1 ? issue.issue_url : issue.pull_request_url)?.split("/").at(-1));
      if (!Number.isInteger(number) || number < 1) throw new Error("Invalid GitHub work-item identity");
      return { id: `${repo}:${number}`, repo, number, pull: phase === 2 || Boolean(issue.pull_request) };
    });
    const more = /rel="next"/.test(headers.get("link") ?? "") || data.length === 100;
    const next = more ? { repository, page: page + 1, phase } : incremental && phase < 2 ? { repository, page: 1, phase: phase + 1 } : { repository: repository + 1, page: 1, phase: 0 };
    return { items, complete: next.repository === this.repositories.length, cursor: next };
  }
  async list(route, signal, credentials) {
    return collectPages(async page => {
      const url = new URL(`${this.base}${route}`);
      url.searchParams.set("per_page", "100"); url.searchParams.set("page", String(page));
      const { data } = await this.http.json(url, { signal, headers: this.headers(credentials) });
      return data;
    });
  }
  async fetchRecord(item, signal, credentials) {
    const headers = this.headers(credentials);
    const route = `/repos/${item.repo}/issues/${item.number}`;
    const { data: issue } = await this.http.json(`${this.base}${route}`, { signal, headers });
    if (typeof issue.title !== "string" || typeof issue.html_url !== "string") throw new Error("Invalid GitHub issue response");
    const comments = await this.list(`${route}/comments`, signal, credentials);
    let pull, reviews = [];
    const isPull = item.pull || Boolean(issue.pull_request);
    if (isPull) {
      ({ data: pull } = await this.http.json(`${this.base}/repos/${item.repo}/pulls/${item.number}`, { signal, headers }));
      reviews = await this.list(`/repos/${item.repo}/pulls/${item.number}/comments`, signal, credentials);
    }
    const title = `${item.repo}#${item.number}: ${issue.title}`;
    const content = [title, issue.body ?? "", ...comments.map(comment => `${comment.user?.login ?? "Comment"}: ${comment.body ?? ""}`), ...reviews.map(comment => `${comment.path ?? "Review"}${comment.line ? `:${comment.line}` : ""}\n${comment.diff_hunk ?? ""}\n${comment.user?.login ?? "Reviewer"}: ${comment.body ?? ""}`)].filter(Boolean).join("\n\n");
    return document(item.id, title, content, { source_kind: isPull ? "github_pr" : "github_issue", source_url: issue.html_url, repository: item.repo, number: item.number, status: pull?.merged_at ? "merged" : issue.state, author: issue.user?.login, updated_at: issue.updated_at, created_at: issue.created_at, base_branch: pull?.base?.ref, head_branch: pull?.head?.ref });
  }
}
main(import.meta.url, new GitHubSource());
