import { SnapshotSource, Http, apiBase, credential, document, options, strings, integer, readText, main } from "../sdk/index.mjs";
import { expandPath } from "../sdk/files.mjs";

export function videoId(value) {
  if (typeof value !== "string") return null;
  if (/^[\w-]{11}$/.test(value)) return value;
  try {
    const url = new URL(value);
    if (url.hostname === "youtu.be") return videoId(url.pathname.slice(1));
    if (["youtube.com", "www.youtube.com", "m.youtube.com"].includes(url.hostname)) return videoId(url.searchParams.get("v") ?? url.pathname.match(/^\/(?:shorts|embed)\/([^/]+)/)?.[1]);
  } catch { /* Bare IDs are handled above. */ }
  return null;
}
function playlistId(value) {
  try { const url = new URL(value); if (!["youtube.com", "www.youtube.com", "m.youtube.com"].includes(url.hostname)) throw new Error(); value = url.searchParams.get("list"); } catch { /* It may already be an ID. */ }
  if (typeof value !== "string" || !/^[\w-]{2,150}$/.test(value)) throw new Error("Invalid YouTube playlist ID");
  if (value === "WL") throw new Error("Watch Later is not exposed by the YouTube API; import video URLs instead");
  return value;
}

export function parseImports(text) {
  const trimmed = text.trim();
  if (!trimmed) return [];
  let rows;
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    const parsed = JSON.parse(trimmed);
    rows = Array.isArray(parsed) ? parsed : parsed.videos;
    if (!Array.isArray(rows)) throw new Error("YouTube JSON import must be an array or contain videos");
  } else {
    // URL-list and Takeout-style CSV inputs: URL fields can be surrounded by quotes.
    rows = trimmed.split(/\r?\n/).map(line => line.match(/https?:\/\/[^\s,\"]+/)?.[0] ?? line.split(",")[0].replace(/^"|"$/g, "").trim()).filter(value => videoId(value));
  }
  return rows.map(row => {
    const value = typeof row === "string" ? { url: row } : row;
    const id = videoId(value?.id ?? value?.videoId ?? value?.url);
    if (!id) throw new Error("YouTube import contains an invalid video ID");
    return { id, title: typeof value.title === "string" ? value.title : id, description: typeof value.description === "string" ? value.description : "", transcript: typeof value.transcript === "string" ? value.transcript : "", imported: "true" };
  });
}

export function transcriptText(text) {
  return text.split(/\r?\n/).filter(line => !/^WEBVTT|^\d+$|^\d\d:\d\d(?::\d\d)?[.,]\d+\s*-->|^NOTE\b/.test(line.trim())).map(line => line.replace(/<[^>]*>/g, "")).join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

export class YouTubeSource extends SnapshotSource {
  constructor({ http = new Http() } = {}) { super(); this.http = http; }
  configure(config = {}) {
    options(config, ["likes", "playlists", "importFiles", "transcripts", "pageSize", "apiBase"]);
    if (config.likes !== undefined && typeof config.likes !== "boolean") throw new Error("likes must be boolean");
    this.likes = config.likes ?? true;
    this.playlists = strings(config.playlists, "playlists").map(playlistId);
    this.imports = strings(config.importFiles, "importFiles");
    this.transcripts = config.transcripts ?? {};
    if (!this.transcripts || typeof this.transcripts !== "object" || Array.isArray(this.transcripts) || Object.entries(this.transcripts).some(([id, file]) => !videoId(id) || typeof file !== "string" || !file)) throw new Error("transcripts must map video IDs to local text/VTT/SRT paths");
    this.pageSize = integer(config.pageSize, 10, 1, 50, "pageSize");
    this.base = apiBase(config.apiBase, "https://www.googleapis.com/youtube/v3");
    if (!this.likes && !this.playlists.length && !this.imports.length) throw new Error("Select likes, playlists, or import files");
    return {};
  }
  mergeItem(previous, item) {
    return { ...previous, ...item, title: item.title === item.id ? previous?.title ?? item.title : item.title, description: item.description || previous?.description || "", transcript: item.transcript || previous?.transcript || "", memberships: [...new Set([...(previous?.memberships ?? []), ...(item.memberships ?? [])])] };
  }
  async discoverPage(cursor, signal, credentials) {
    const collections = [...(this.likes ? [{ kind: "likes" }] : []), ...this.playlists.map(id => ({ kind: "playlist", id })), ...this.imports.map(file => ({ kind: "import", file }))];
    const collection = cursor?.collection ?? 0;
    if (!Number.isInteger(collection) || collection < 0 || collection >= collections.length) throw new Error("Invalid YouTube discovery checkpoint");
    const current = collections[collection];
    let items, nextToken;
    if (current.kind === "import") {
      items = parseImports(await readText(expandPath(current.file))).map(item => ({ ...item, memberships: ["imported"] }));
    } else {
      const url = new URL(`${this.base}/${current.kind === "likes" ? "videos" : "playlistItems"}`);
      const params = current.kind === "likes" ? { part: "snippet", myRating: "like" } : { part: "snippet,contentDetails", playlistId: current.id };
      for (const [key, value] of Object.entries({ ...params, maxResults: 50, ...(cursor?.token ? { pageToken: cursor.token } : {}) })) url.searchParams.set(key, value);
      const { data } = await this.http.json(url, { signal, headers: { Authorization: `Bearer ${credential(credentials)}` } });
      if (!Array.isArray(data.items)) throw new Error("Invalid YouTube inventory response");
      items = data.items.map(entry => {
        const id = current.kind === "likes" ? entry.id : entry.contentDetails?.videoId ?? entry.snippet?.resourceId?.videoId;
        if (!videoId(id)) throw new Error("Invalid YouTube inventory video identity; refusing partial reconciliation");
        return { id, title: entry.snippet?.title || id, description: entry.snippet?.description ?? "", channel: entry.snippet?.channelTitle ?? "", published: entry.snippet?.publishedAt ?? "", memberships: [current.kind === "likes" ? "liked" : current.id] };
      });
      nextToken = data.nextPageToken;
      if (nextToken && (typeof nextToken !== "string" || nextToken === cursor?.token)) throw new Error("Invalid YouTube pagination token");
    }
    const next = nextToken ? { collection, token: nextToken } : { collection: collection + 1 };
    return { items, complete: next.collection === collections.length, cursor: next };
  }
  async fetchRecord(item) {
    let transcript = item.transcript ?? "";
    if (this.transcripts[item.id]) transcript = transcriptText(await readText(expandPath(this.transcripts[item.id])));
    const url = `https://www.youtube.com/watch?v=${item.id}`;
    return document(item.id, item.title, [item.title, item.description, transcript, url].filter(Boolean).join("\n\n"), { source_kind: "youtube", source_url: url, video_id: item.id, channel: item.channel ?? "", published_at: item.published ?? "", memberships: (item.memberships ?? []).join(","), transcript_status: transcript ? "imported" : "unavailable" });
  }
}
main(import.meta.url, new YouTubeSource());
