import test from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, mkdir, readdir, readFile, stat, writeFile, rm, symlink } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";
import { Http, SnapshotSource, hash } from "./index.mjs";
import { fetchPublicPage, isPublicAddress, readableText } from "./public-page.mjs";
import { LocalFoldersSource } from "../local-folders/main.mjs";
import { ClaudeCodeSource, parseSession } from "../claude-code/main.mjs";
import { ChromeBookmarksSource, defaultChromeProfile } from "../chrome-bookmarks/main.mjs";
import { YouTubeSource, parseImports } from "../youtube/main.mjs";
import { JiraSource } from "../jira/main.mjs";
import { GitHubSource } from "../github/main.mjs";
import { NotionSource } from "../notion/main.mjs";

const exec = promisify(execFile);
const credentials = { accessToken: "secret-test-token", email: "fixture@example.test" };
function http(handler) { return new Http({ retries: 0, fetcher: async (url, options) => {
  const value = await handler(new URL(url), options);
  return value instanceof Response ? value : Response.json(value);
} }); }
async function fixture(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), "ragrep-source-"));
  t.after(() => rm(root, { recursive: true, force: true })); return root;
}
async function inventory(source, config, { restart } = {}) {
  let checkpoint = null, output, count = 0;
  const records = new Map(), checkpoints = [];
  do {
    output = await source.sync(checkpoint, config, new AbortController().signal, credentials);
    for (const record of output.records) records.set(record.id, record);
    if (!output.complete) {
      assert.notDeepEqual(output.checkpoint, checkpoint);
      assert.equal(output.discoveredIds, undefined);
      assert(!JSON.stringify(output.checkpoint).includes(credentials.accessToken));
      checkpoints.push(structuredClone(output.checkpoint));
    }
    checkpoint = output.checkpoint;
    if (restart) source = restart();
    assert(++count < 100, "sync must complete within fixture page bound");
  } while (!output.complete);
  return { records: [...records.values()], output, checkpoints };
}

test("Chrome resolves the default stable profile for each desktop platform", () => {
  assert.equal(defaultChromeProfile("darwin", "/Users/test", {}), "/Users/test/Library/Application Support/Google/Chrome/Default");
  assert.equal(defaultChromeProfile("linux", "/home/test", {}), "/home/test/.config/google-chrome/Default");
  assert.equal(defaultChromeProfile("linux", "/home/test", { XDG_CONFIG_HOME: "/config" }), "/config/google-chrome/Default");
  const configHomes = { CHROME_CONFIG_HOME: "/chrome-config", XDG_CONFIG_HOME: "/config" };
  assert.equal(defaultChromeProfile("linux", "/home/test", configHomes), "/chrome-config/google-chrome/Default");
  assert.equal(defaultChromeProfile("linux", "/home/test", { ...configHomes, CHROME_USER_DATA_DIR: "/chrome-data" }), "/chrome-data/Default");
  assert.equal(defaultChromeProfile("win32", "C:\\Users\\test", { LOCALAPPDATA: "D:\\local" }), "D:\\local\\Google\\Chrome\\User Data\\Default");
  assert.equal(defaultChromeProfile("win32", "C:\\Users\\test", {}), "C:\\Users\\test\\AppData\\Local\\Google\\Chrome\\User Data\\Default");
});

test("snapshot byte budget preserves restart progress and final reconciliation with a large inventory", async t => {
  const items = Array.from({ length: 18_000 }, (_, i) => ({ id: String(i), descriptor: "d".repeat(400) }));
  // Quotes, backslashes, and non-ASCII text make character counts unsafe as byte budgets.
  const content = '"🙂\\'.repeat(256 * 1024);
  const config = { pageSize: 50 };
  for (const mode of ["full", "incremental", "archive"]) await t.test(mode, async () => {
    let finishes = 0;
    class LargeSource extends SnapshotSource {
      constructor() { super(); this.archive = mode === "archive"; }
      configure(config) { this.pageSize = config.pageSize; }
      async fetchRecord(item) { return { id: item.id, title: item.id, content, metadata: {} }; }
      finishRun(run) { finishes++; return { lastRun: run.startedAt }; }
    }
    const run = { full: mode !== "incremental", startedAt: "fixture-start" };
    let checkpoint = { version: 1, configHash: hash(JSON.stringify(config)), phase: "records", items, offset: items.length - 10, run };
    const seen = [];
    let pages = 0, result;
    do {
      const before = checkpoint.offset;
      result = await new LargeSource().sync(checkpoint, config);
      assert.equal(checkpoint.offset, before, "input checkpoint must remain unchanged");
      assert(Buffer.byteLength(JSON.stringify({ jsonrpc: "2.0", id: Number.MAX_SAFE_INTEGER, result })) <= 15 * 1024 * 1024);
      seen.push(...result.records.map(record => record.id));
      if (!result.complete) {
        assert(result.checkpoint.offset > before);
        assert.equal(result.checkpoint.offset, before + result.records.length);
        assert.equal(result.checkpoint.configHash, checkpoint.configHash);
        assert.deepEqual(result.checkpoint.run, run);
        assert.equal(result.discoveredIds, undefined);
        assert.equal(finishes, 0);
      }
      checkpoint = result.checkpoint;
      assert(++pages < 10);
    } while (!result.complete);
    assert(pages > 1, "record count alone must not determine the page size");
    assert.deepEqual(seen, items.slice(-10).map(item => item.id));
    assert.equal(finishes, 1);
    assert.equal(result.checkpoint.phase, "idle");
    assert.deepEqual(result.checkpoint.state, { lastRun: "fixture-start" });
    assert.equal(result.progress.completed, items.length);
    if (mode === "full") assert.deepEqual(result.discoveredIds, items.map(item => item.id));
    else assert.equal(result.discoveredIds, undefined);
  });
});

test("snapshot byte budget advances past skipped records and rejects an individually oversized page", async () => {
  const items = Array.from({ length: 18_000 }, (_, i) => ({ id: String(i), descriptor: "d".repeat(400) }));
  const config = { pageSize: 50 };
  const checkpoint = { version: 1, configHash: hash(JSON.stringify(config)), phase: "records", items, offset: items.length - 10 };
  class LargeSource extends SnapshotSource {
    configure(config) { this.pageSize = config.pageSize; }
    async fetchRecord(item) {
      if (Number(item.id) < items.length - 8) return null;
      return { id: item.id, title: item.id, content: "x".repeat(this.contentBytes), metadata: {} };
    }
  }
  const source = new LargeSource(); source.contentBytes = 2 * 1024 * 1024;
  const first = await source.sync(checkpoint, config);
  assert.equal(first.complete, false);
  assert.equal(first.checkpoint.offset, checkpoint.offset + first.records.length + 2);
  assert.equal(first.discoveredIds, undefined);
  const resumed = { ...first.checkpoint, offset: items.length - 2 };
  source.contentBytes = 8 * 1024 * 1024;
  await assert.rejects(source.sync(resumed, config), /record and checkpoint exceed.*split the source/);
  assert.equal(resumed.offset, items.length - 2);
});

test("snapshot rejects oversized final reconciliation instead of returning a repeating checkpoint", async () => {
  const items = Array.from({ length: 16_000 }, (_, i) => ({ id: String(i).padEnd(1024, "x") }));
  const checkpoint = { version: 1, configHash: hash("{}"), phase: "records", items, offset: items.length - 1 };
  class LargeIdsSource extends SnapshotSource {
    configure() {}
    async fetchRecord(item) { return { id: item.id, title: "last", content: "last", metadata: {} }; }
  }
  await assert.rejects(new LargeIdsSource().sync(checkpoint, {}), /completion metadata exceed.*split the source/);
  assert.equal(checkpoint.offset, items.length - 1);
});

test("stdio sync emits bounded large-inventory pages and actionable oversize errors", async t => {
  const program = `
    import { SnapshotSource, serve } from ${JSON.stringify(new URL("./index.mjs", import.meta.url).href)};
    class LargeSource extends SnapshotSource {
      configure(config) { this.pageSize = 50; this.content = "x".repeat(config.contentBytes); }
      async discover() { return Array.from({ length: 18_000 }, (_, i) => ({ id: String(i), descriptor: "d".repeat(400) })); }
      async fetchRecord(item) { return { id: item.id, title: item.id, content: this.content, metadata: {} }; }
    }
    serve(new LargeSource());
  `;
  async function request(contentBytes) {
    const child = spawn(process.execPath, ["--input-type=module", "-e", program], { stdio: ["pipe", "pipe", "pipe"] });
    t.after(() => child.kill());
    let output = "", error = "";
    child.stderr.setEncoding("utf8"); child.stderr.on("data", value => { error += value; });
    child.stdout.setEncoding("utf8"); child.stdout.on("data", value => { output += value; if (output.endsWith("\n")) child.stdin.end(); });
    const exited = new Promise((resolve, reject) => { child.once("error", reject); child.once("exit", resolve); });
    child.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: Number.MAX_SAFE_INTEGER, method: "sync", params: { config: { contentBytes } } }) + "\n");
    assert.equal(await exited, 0, error);
    assert(Buffer.byteLength(output) <= 15 * 1024 * 1024);
    return JSON.parse(output);
  }
  const success = await request(2 * 1024 * 1024);
  assert.equal(success.error, undefined);
  assert.equal(success.result.complete, false);
  assert(success.result.records.length > 0 && success.result.records.length < 50);
  assert.equal(success.result.checkpoint.offset, success.result.records.length);
  assert.equal(success.result.discoveredIds, undefined);
  const oversized = await request(8 * 1024 * 1024);
  assert.equal(oversized.error.code, -32000);
  assert.match(oversized.error.message, /record and checkpoint exceed.*split the source/);
  assert.equal(oversized.result, undefined);
});

test("memory adapter parses source JSONL, excludes runtime/secrets, and stays within roots", async t => {
  const root = await fixture(t);
  await writeFile(path.join(root, "note.md"), "A durable design note");
  await writeFile(path.join(root, "records.jsonl"), JSON.stringify({ external_id: "issue:1", title: "Issue", content: "Ticket content", url: "https://example.test/ticket/1" }) + "\n");
  await writeFile(path.join(root, ".env"), "PRIVATE=secret");
  await mkdir(path.join(root, "state")); await writeFile(path.join(root, "state", "cache.json"), '{"secret":true}');
  await symlink("/etc/passwd", path.join(root, "outside.txt"));
  const { records, output } = await inventory(new LocalFoldersSource(), { paths: [root], pageSize: 1 }, { restart: () => new LocalFoldersSource() });
  assert.equal(records.length, 2); assert.equal(output.discoveredIds.length, 2);
  assert(records.some(record => record.metadata.source_url === "https://example.test/ticket/1"));
  assert(records.every(record => typeof record.metadata.content_hash === "string"));
});

test("code adapter respects Git ignores and excludes tracked secret names", async t => {
  const root = await fixture(t);
  await exec("git", ["init", root]);
  await writeFile(path.join(root, ".gitignore"), "ignored.py\n");
  await writeFile(path.join(root, "main.rs"), "fn main() {}");
  await writeFile(path.join(root, "ignored.py"), "private = True");
  await writeFile(path.join(root, ".env.json"), '{"token":"secret"}');
  const { records } = await inventory(new LocalFoldersSource(), { paths: [root], mode: "code" });
  assert.deepEqual(records.map(record => record.title), ["main.rs"]);
});

test("incomplete or malformed local snapshot fails without authorizing reconciliation", async t => {
  const root = await fixture(t);
  await writeFile(path.join(root, "bad.jsonl"), '{"content":"valid"}\n{broken}\n');
  await assert.rejects(inventory(new LocalFoldersSource(), { paths: [root] }), /Malformed JSONL/);
  await assert.rejects(inventory(new LocalFoldersSource(), { paths: [path.join(root, "missing")] }), /ENOENT/);
});

test("a file deleted between checkpoint pages keeps its old record until the next inventory", async t => {
  for (const [Source, config] of [[LocalFoldersSource, { pageSize: 1 }], [ClaudeCodeSource, { pageSize: 1 }]]) {
    const root = await fixture(t);
    await writeFile(path.join(root, "a.md"), "First note");
    await writeFile(path.join(root, "b.md"), "Second note");
    const options = { ...config, paths: [root] };
    const first = await new Source().sync(null, options);
    assert.equal(first.complete, false);
    await rm(path.join(root, "b.md"));
    const last = await new Source().sync(first.checkpoint, options);
    assert.equal(last.complete, true);
    assert.deepEqual(last.records, []);
    if (!new Source().archive) assert.equal(last.discoveredIds.length, 2);
    const next = await inventory(new Source(), options);
    assert.deepEqual(next.records.map(record => record.title), Source === LocalFoldersSource ? ["a.md"] : ["a"]);
  }
});

test("JSONL import reads, hashes and splits each file once", async t => {
  const root = await fixture(t);
  const rows = Array.from({ length: 10_000 }, (_, i) => JSON.stringify({ id: i, content: `note ${i} ${"x".repeat(30)}` }));
  await writeFile(path.join(root, "notes.jsonl"), rows.join("\n"));
  const source = new LocalFoldersSource();
  source.configure({ paths: [root] });
  const started = performance.now();
  const items = await source.discover();
  const records = [];
  for (const item of items) records.push(await source.fetchRecord(item));
  assert.equal(records.filter(Boolean).length, rows.length);
  // Work that repeats per row over the whole file takes tens of seconds at this size.
  assert(performance.now() - started < 3000, `JSONL import took ${Math.round(performance.now() - started)} ms`);
});

test("Claude parser tolerates unknown events and partial tails and archives retained sessions", async t => {
  const root = await fixture(t);
  const text = [
    { type: "progress", data: "ignored" },
    { type: "user", uuid: "u1", sessionId: "session", cwd: "/project", message: { content: "Why did this fail?" } },
    { type: "assistant", uuid: "a1", message: { content: [{ type: "text", text: "The request timed out." }, { type: "thinking", thinking: "internal" }] } },
    { type: "assistant", uuid: "a1", message: { content: [{ type: "text", text: "The request timed out." }] } },
  ].map(JSON.stringify).join("\n") + '\n{"type":';
  await writeFile(path.join(root, "session.jsonl"), text);
  const parsed = parseSession(text);
  assert.equal(parsed.content.match(/The request/g).length, 1);
  assert(!parsed.content.includes("internal"));
  const { records, output } = await inventory(new ClaudeCodeSource(), { paths: [root] });
  assert.equal(records.length, 1); assert.equal(output.discoveredIds, undefined);
  await rm(path.join(root, "session.jsonl"));
  const empty = await inventory(new ClaudeCodeSource(), { paths: [root] });
  assert.equal(empty.records.length, 0); assert.equal(empty.output.discoveredIds, undefined);
});

test("bookmarks retain metadata when public extraction is unavailable", async t => {
  const root = await fixture(t);
  await writeFile(path.join(root, "Bookmarks"), JSON.stringify({ roots: { bookmark_bar: { name: "Work", children: [{ type: "url", id: "1", name: "Guide", url: "https://example.test/guide" }] } } }));
  const source = new ChromeBookmarksSource({ pageFetcher: async () => { throw new Error("login required"); } });
  const { records } = await inventory(source, { profiles: [root] });
  assert.equal(records[0].metadata.extraction, "unavailable");
  assert(records[0].content.includes("Guide")); assert(records[0].content.includes("Work"));
  const extracted = new ChromeBookmarksSource({ pageFetcher: async () => "Public article text" });
  assert((await inventory(extracted, { profiles: [root] })).records[0].content.includes("Public article text"));
});

test("malformed bookmark nodes fail the scan instead of deleting the previous inventory", async t => {
  const root = await fixture(t);
  for (const node of [{ type: "folder", children: null }, { type: "url", name: "Broken", url: "invalid-url" }, null]) {
    await writeFile(path.join(root, "Bookmarks"), JSON.stringify({ roots: { bookmark_bar: { type: "folder", children: [node] } } }));
    await assert.rejects(inventory(new ChromeBookmarksSource(), { profiles: [root], fetchPages: false }), /Invalid Chrome bookmark/);
  }
});

test("public page reader refuses private destinations and strips executable page content", async () => {
  for (const address of ["127.0.0.1", "10.0.0.2", "192.168.1.1", "169.254.169.254", "::1", "::ffff:127.0.0.1", "fc00::1"]) assert.equal(isPublicAddress(address), false);
  assert.equal(isPublicAddress("8.8.8.8"), true);
  await assert.rejects(fetchPublicPage("https://example.test/", { resolver: async () => [{ address: "127.0.0.1", family: 4 }] }), /non-public/);
  assert.equal(readableText("<html><nav>noise</nav><main><p>Hello &amp; goodbye</p><script>bad()</script></main></html>"), "Hello & goodbye");
});

test("YouTube paginates likes/playlists and merges memberships without checkpoint credentials", async () => {
  const requests = [];
  const remote = http((url, options) => {
    requests.push(url); assert.equal(options.headers.Authorization, `Bearer ${credentials.accessToken}`);
    if (url.pathname.endsWith("/videos")) return url.searchParams.has("pageToken") ? { items: [{ id: "lmnopqrstuv", snippet: { title: "Video two" } }] } : { items: [{ id: "abcdefghijk", snippet: { title: "Video one" } }], nextPageToken: "second" };
    return { items: [{ contentDetails: { videoId: "abcdefghijk" }, snippet: { title: "Video one" } }] };
  });
  const config = { likes: true, playlists: ["PLfixture"], pageSize: 1 };
  const { records, output, checkpoints } = await inventory(new YouTubeSource({ http: remote }), config, { restart: () => new YouTubeSource({ http: remote }) });
  assert.equal(records.length, 2); assert.equal(requests.length, 3); assert.equal(output.discoveredIds.length, 2);
  assert(records[0].metadata.memberships.includes("liked")); assert(records[0].metadata.memberships.includes("PLfixture"));
  assert(checkpoints.some(value => value.phase === "discover"));
  assert.throws(() => new YouTubeSource().configure({ playlists: ["WL"] }), /Watch Later/);
});

test("YouTube imports video URLs and supplied captions without network access", async t => {
  const root = await fixture(t);
  await writeFile(path.join(root, "videos.csv"), "Video URL,Title\nhttps://www.youtube.com/watch?v=abcdefghijk,Sample\n");
  await writeFile(path.join(root, "captions.vtt"), "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nA useful transcript.\n");
  const config = { likes: false, importFiles: [path.join(root, "videos.csv")], transcripts: { abcdefghijk: path.join(root, "captions.vtt") } };
  const { records } = await inventory(new YouTubeSource({ http: http(() => { throw new Error("must not contact upstream"); }) }), config);
  assert(records[0].content.includes("A useful transcript."));
  assert.equal(records[0].metadata.transcript_status, "imported");
  assert.equal(parseImports("https://youtu.be/abcdefghijk\n")[0].id, "abcdefghijk");
});

test("malformed YouTube identities never produce a partial deletion inventory", async () => {
  const source = new YouTubeSource({ http: http(() => ({ items: [{ id: "abcdefghijk" }, { id: "bad" }] })) });
  await assert.rejects(source.sync(null, { likes: true }, undefined, credentials), /refusing partial reconciliation/);
});

test("Jira uses complete JQL inventory and paginated comments before reconciliation", async () => {
  const remote = http((url, options) => {
    if (url.pathname.endsWith("/search/jql")) {
      const body = JSON.parse(options.body);
      return body.nextPageToken ? { issues: [{ id: "2", key: "P-2" }], isLast: true } : { issues: [{ id: "1", key: "P-1" }], isLast: false, nextPageToken: "next" };
    }
    if (url.pathname.endsWith("/comment")) {
      const second = url.searchParams.get("startAt") === "100";
      return { total: 101, comments: second ? [{ body: { type: "paragraph", content: [{ type: "text", text: "Final comment" }] } }] : Array.from({ length: 100 }, () => ({ body: "Earlier comment" })) };
    }
    return { key: url.pathname.endsWith("/2") ? "P-2" : "P-1", fields: { summary: "Issue title", description: { type: "doc", content: [{ type: "paragraph", content: [{ type: "text", text: "Issue description" }] }] }, status: { name: "Open" }, labels: [] } };
  });
  const { records, output } = await inventory(new JiraSource({ http: remote }), { site: "https://team.atlassian.net", jql: "project=P", pageSize: 1 }, { restart: () => new JiraSource({ http: remote }) });
  assert.equal(records.length, 2); assert(records.every(record => record.content.includes("Final comment"))); assert.deepEqual(output.discoveredIds, ["1", "2"]);
});

test("Jira follows returned comment counts when the server caps page size", async () => {
  const offsets = [];
  const remote = http(url => {
    if (url.pathname.endsWith("/search/jql")) return { issues: [{ id: "1", key: "P-1" }], isLast: true };
    if (url.pathname.endsWith("/comment")) {
      const startAt = Number(url.searchParams.get("startAt")); offsets.push(startAt);
      return { startAt, maxResults: 2, total: 5, comments: Array.from({ length: Math.min(2, 5 - startAt) }, (_, i) => ({ body: `Comment ${startAt + i}` })) };
    }
    return { key: "P-1", fields: { summary: "Issue" } };
  });
  const { records } = await inventory(new JiraSource({ http: remote }), { site: "https://team.atlassian.net", jql: "project=P" });
  assert.deepEqual(offsets, [0, 2, 4]);
  for (let i = 0; i < 5; i++) assert(records[0].content.includes(`Comment ${i}`));
});

test("Jira OAuth resolves the selected cloud site and preserves tenant record links", async () => {
  const routes = [];
  const remote = http((url, options) => {
    routes.push(url.href);
    assert.equal(options.headers.Authorization, "Bearer oauth-token");
    if (url.pathname.endsWith("/accessible-resources")) return [{ id: "cloud-fixture-id", url: "https://team.atlassian.net" }];
    assert.equal(url.hostname, "api.atlassian.com");
    assert(url.pathname.startsWith("/ex/jira/cloud-fixture-id/rest/api/3/"));
    if (url.pathname.endsWith("/search/jql")) return { issues: [{ id: "1", key: "P-1" }], isLast: true };
    if (url.pathname.endsWith("/comment")) return { startAt: 0, total: 0, comments: [] };
    return { key: "P-1", fields: { summary: "OAuth issue" } };
  });
  const source = new JiraSource({ http: remote });
  const result = await source.sync(null, { site: "https://team.atlassian.net", jql: "project=P" }, undefined, { accessToken: "oauth-token" });
  assert.equal(result.records[0].metadata.source_url, "https://team.atlassian.net/browse/P-1");
  assert.equal(routes.filter(route => route.includes("accessible-resources")).length, 1);
  assert(!JSON.stringify(result.checkpoint).includes("oauth-token"));
  const denied = new JiraSource({ http: http(() => []) });
  await assert.rejects(denied.sync(null, { site: "https://team.atlassian.net", jql: "project=P" }, undefined, { accessToken: "oauth-token" }), /cannot access/);
});

test("GitHub distinguishes issue identity from PR data and includes both comment families", async () => {
  const routes = [];
  const remote = http(url => {
    routes.push(url.pathname);
    if (url.pathname.endsWith("/issues")) return [{ id: 11, number: 7, pull_request: {} }];
    if (url.pathname.endsWith("/issues/7/comments")) return [{ user: { login: "author" }, body: "Conversation" }];
    if (url.pathname.endsWith("/pulls/7/comments")) return [{ user: { login: "reviewer" }, body: "Review remark", path: "src/lib.rs", line: 3 }];
    if (url.pathname.endsWith("/pulls/7")) return { id: 999, base: { ref: "main" }, head: { ref: "feature" } };
    return { title: "Change", html_url: "https://github.com/o/r/pull/7", body: "Description", state: "open", user: { login: "author" } };
  });
  const { records } = await inventory(new GitHubSource({ http: remote }), { repositories: ["o/r"] });
  assert.equal(records[0].id, "o/r:7"); assert.equal(records[0].metadata.source_kind, "github_pr");
  assert(records[0].content.includes("Conversation")); assert(records[0].content.includes("Review remark"));
  assert(routes.includes("/repos/o/r/pulls/7/comments"));
});

test("Notion traverses nested blocks and child pages across restart-safe checkpoints", async () => {
  const root = "a".repeat(32), block = "b".repeat(32), child = "c".repeat(32);
  const remote = http(url => {
    if (url.pathname.includes("/pages/")) return { object: "page", id: url.pathname.split("/").at(-1), properties: { Name: { type: "title", title: [{ plain_text: "Page" }] } }, url: "https://notion.so/page" };
    if (url.pathname.includes(`/blocks/${root}/`)) return { results: [{ id: block, type: "toggle", has_children: true, toggle: { rich_text: [{ plain_text: "Parent" }] } }, { id: child, type: "child_page", child_page: { title: "Child" } }], has_more: false };
    if (url.pathname.includes(`/blocks/${block}/`)) return { results: [{ id: "d".repeat(32), type: "paragraph", paragraph: { rich_text: [{ text: { content: "Nested evidence" } }] } }], has_more: false };
    return { results: [{ id: "e".repeat(32), type: "paragraph", paragraph: { rich_text: [{ plain_text: "Child content" }] } }], has_more: false };
  });
  const config = { pages: [root] };
  const { records, output, checkpoints } = await inventory(new NotionSource({ http: remote }), config, { restart: () => new NotionSource({ http: remote }) });
  assert.equal(records.length, 2); assert(records.some(record => record.content.includes("Nested evidence"))); assert(records.some(record => record.content.includes("Child content")));
  assert.deepEqual(output.discoveredIds, [root, child]); assert(checkpoints.length >= 4);
});

test("authentication failures and broken pagination never return a deletion inventory", async () => {
  const source = new GitHubSource({ http: http(() => new Response("denied", { status: 401 })) });
  await assert.rejects(source.sync(null, { repositories: ["o/r"] }, undefined, credentials), /HTTP 401/);
  const jira = new JiraSource({ http: http(() => ({ issues: [], isLast: false })) });
  await assert.rejects(jira.sync(null, { site: "https://team.atlassian.net", jql: "project=P" }, undefined, credentials), /pagination/);
  assert.throws(() => new GitHubSource().configure({ repositories: ["o/r"], token: "must-not-persist" }), /Unsupported configuration/);
});

test("source SDK serializes valid stdio responses and exits when parent closes stdin", async () => {
  const child = spawn(process.execPath, [new URL("../youtube/main.mjs", import.meta.url).pathname], { stdio: ["pipe", "pipe", "pipe"] });
  let out = "", err = "";
  child.stdout.on("data", data => out += data);
  child.stderr.on("data", data => err += data);
  child.stdin.end(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: 1 } }) + "\n");
  const code = await new Promise((resolve, reject) => { child.on("exit", resolve); child.on("error", reject); });
  assert.equal(code, 0, err);
  const response = JSON.parse(out.trim()); assert.equal(response.id, 1); assert(response.result.capabilities.includes("sync"));
});

test("discovery cursor cycles are rejected rather than running an unbounded scan", async () => {
  class CyclicSource extends SnapshotSource {
    configure() { return {}; }
    async discoverPage(cursor) { return { items: [], complete: false, cursor: cursor === "a" ? "b" : "a" }; }
  }
  const source = new CyclicSource();
  const first = await source.sync(null, {});
  const second = await source.sync(first.checkpoint, {});
  await assert.rejects(source.sync(second.checkpoint, {}), /pagination repeated/);
});

test("Jira incremental polls overlap updates without treating an empty delta as deletion", async () => {
  const queries = [];
  const source = new JiraSource({ http: http((_url, options) => { queries.push(JSON.parse(options.body).jql); return { issues: [], isLast: true }; }) });
  const config = { site: "https://team.atlassian.net", jql: 'project = P AND text ~ "order by" ORDER BY created DESC' };
  const initial = await source.sync(null, config, undefined, credentials);
  assert.deepEqual(initial.discoveredIds, []);
  assert.equal(initial.checkpoint.phase, "idle");
  const next = await new JiraSource({ http: source.http }).sync(initial.checkpoint, config, undefined, credentials);
  assert.equal(next.discoveredIds, undefined);
  assert(queries[1].includes('text ~ "order by"'));
  assert(queries[1].includes("AND updated >= -"));
  assert(!queries[1].includes("created DESC"));
});

test("GitHub incremental polls include separate conversation and review-comment update feeds", async () => {
  const requested = [];
  const remote = http(url => { requested.push(url); return []; });
  const config = { repositories: ["o/r"] };
  const source = new GitHubSource({ http: remote });
  const initial = await source.sync(null, config, undefined, credentials);
  let checkpoint = initial.checkpoint, result;
  do { result = await new GitHubSource({ http: remote }).sync(checkpoint, config, undefined, credentials); checkpoint = result.checkpoint; } while (!result.complete);
  assert.equal(result.discoveredIds, undefined);
  assert(requested.some(url => url.pathname === "/repos/o/r/issues/comments" && url.searchParams.has("since")));
  assert(requested.some(url => url.pathname === "/repos/o/r/pulls/comments" && url.searchParams.has("since")));
});

test("daily reconciliation returns to full enumeration after incremental polling", async () => {
  const source = new JiraSource({ http: http(() => ({ issues: [], isLast: true })) });
  const config = { site: "https://team.atlassian.net", jql: "project=P" };
  const initial = await source.sync(null, config, undefined, credentials);
  initial.checkpoint.state.lastFullAt = Date.now() - 25 * 60 * 60 * 1000;
  const next = await source.sync(initial.checkpoint, config, undefined, credentials);
  assert.deepEqual(next.discoveredIds, []);
});

test("all bundled plugin manifests are valid and answer stdio initialize", async () => {
  const pluginsRoot = new URL("..", import.meta.url).pathname;
  const entries = await readdir(pluginsRoot, { withFileTypes: true });
  const pluginDirs = entries.filter(entry => entry.isDirectory() && entry.name !== "sdk").map(entry => entry.name).sort();
  assert.deepEqual(pluginDirs, [
    "aietalks",
    "chrome-bookmarks",
    "claude-code",
    "github",
    "jira",
    "local-folders",
    "notion",
    "youtube",
  ]);
  for (const dir of pluginDirs) {
    const pluginDir = path.join(pluginsRoot, dir);
    const manifest = JSON.parse(await readFile(path.join(pluginDir, "plugin.json"), "utf8"));
    assert.equal(manifest.id, dir);
    assert.equal(typeof manifest.name, "string");
    assert(manifest.name.length > 0);
    assert.equal(manifest.version, "1.0.0");
    assert.equal(manifest.protocolVersion, 1);
    assert.equal(manifest.kind, "ragrep-source");
    assert.equal(manifest.runtime, "node");
    assert(Array.isArray(manifest.args));
    assert(Array.isArray(manifest.credentialNames));
    assert(Array.isArray(manifest.capabilities) && manifest.capabilities.includes("sync"));
    assert.equal(manifest.configSchema?.type, "object");
    assert.equal(manifest.configSchema?.additionalProperties, false);
    const entrypoint = path.join(pluginDir, manifest.entrypoint);
    assert((await stat(entrypoint)).isFile(), `${dir} entrypoint must exist`);
    const child = spawn(process.execPath, [entrypoint], { stdio: ["pipe", "pipe", "pipe"] });
    let out = "", err = "";
    child.stdout.on("data", data => { out += data; });
    child.stderr.on("data", data => { err += data; });
    child.stdin.end(JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: 1 } }) + "\n");
    const code = await new Promise((resolve, reject) => { child.on("exit", resolve); child.on("error", reject); });
    assert.equal(code, 0, `${dir} exited with ${code}: ${err}`);
    const response = JSON.parse(out.trim());
    assert.equal(response.id, 1);
    assert.equal(response.error, undefined);
    assert.equal(response.result.protocolVersion, 1);
    assert(Array.isArray(response.result.capabilities) && response.result.capabilities.includes("sync"));
    for (const cap of response.result.capabilities) assert(manifest.capabilities.includes(cap), `${dir} capability ${cap} missing from manifest`);
  }
});

test("Notion rejects invalid configuration, missing credentials, and upstream errors without deletion", async () => {
  const root = "a".repeat(32), ds = "b".repeat(32), page = "c".repeat(32);
  assert.throws(() => new NotionSource().configure({}), /Select Notion pages or dataSources/);
  assert.throws(() => new NotionSource().configure({ pages: ["not-a-notion-id"] }), /page\/data-source IDs/);
  assert.throws(() => new NotionSource().configure({ pages: [root], token: "must-not-persist" }), /Unsupported configuration/);
  await assert.rejects(new NotionSource({ http: http(() => ({})) }).sync(null, { pages: [root] }, undefined, {}), /Authentication required/);
  const unauthorized = new NotionSource({ http: http(() => new Response("denied", { status: 401 })) });
  await assert.rejects(unauthorized.sync(null, { pages: [root] }, undefined, credentials), /HTTP 401/);
  const brokenCursor = new NotionSource({ http: http(() => ({ results: [], has_more: true })) });
  await assert.rejects(brokenCursor.sync(null, { dataSources: [ds] }, undefined, credentials), /Missing Notion pagination cursor/);
  const dataSourceRemote = http(url => {
    if (url.pathname.endsWith(`/data_sources/${ds}/query`)) return { results: [{ object: "page", id: page }], has_more: false };
    if (url.pathname.endsWith(`/pages/${page}`)) return { object: "page", id: page, properties: { Name: { type: "title", title: [{ plain_text: "DB Row" }] } }, url: "https://notion.so/row" };
    return { results: [{ id: "d".repeat(32), type: "paragraph", paragraph: { rich_text: [{ plain_text: "Row text" }] } }], has_more: false };
  });
  const { records, output } = await inventory(new NotionSource({ http: dataSourceRemote }), { dataSources: [ds] });
  assert.equal(records.length, 1);
  assert(records[0].content.includes("Row text"));
  assert.deepEqual(output.discoveredIds, [page]);
});
