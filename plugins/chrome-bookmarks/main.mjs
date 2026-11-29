import path from "node:path";
import os from "node:os";
import { SnapshotSource, document, options, strings, integer, readText, hash, main, checkAbort } from "../sdk/index.mjs";
import { expandPath } from "../sdk/files.mjs";
import { fetchPublicPage } from "../sdk/public-page.mjs";

export function bookmarkItems(value, profile) {
  if (!value?.roots || typeof value.roots !== "object" || Array.isArray(value.roots) || !Object.keys(value.roots).length) throw new Error("Invalid Chrome bookmark inventory");
  const result = [];
  const visit = (node, parents) => {
    if (!node || typeof node !== "object") throw new Error("Invalid Chrome bookmark node");
    if (node.type === "url") {
      if (typeof node.url !== "string" || typeof node.name !== "string") throw new Error("Invalid Chrome bookmark record");
      let url; try { url = new URL(node.url); } catch { throw new Error("Invalid Chrome bookmark URL"); }
      if (!["https:", "http:"].includes(url.protocol)) return;
      const id = `${hash(profile).slice(0, 12)}:${node.guid ?? node.id ?? hash(node.url + parents.join("/"))}`;
      result.push({ id, title: node.name, url: url.href, folder: parents.join(" / "), profile, added: node.date_added });
    } else if ((node.type === "folder" || node.type === undefined) && Array.isArray(node.children)) {
      for (const child of node.children) visit(child, [...parents, node.name].filter(Boolean));
    } else throw new Error("Invalid Chrome bookmark folder");
  };
  for (const root of Object.values(value.roots)) visit(root, []);
  return result;
}

export class ChromeBookmarksSource extends SnapshotSource {
  constructor({ pageFetcher = fetchPublicPage } = {}) { super(); this.pageFetcher = pageFetcher; }
  configure(config = {}) {
    options(config, ["profiles", "fetchPages", "pageSize"]);
    this.profiles = config.profiles === undefined ? [path.join(os.homedir(), "Library/Application Support/Google/Chrome/Default")] : strings(config.profiles, "profiles", { required: true });
    if (config.fetchPages !== undefined && typeof config.fetchPages !== "boolean") throw new Error("fetchPages must be boolean");
    this.fetchPages = config.fetchPages ?? true;
    this.pageSize = integer(config.pageSize, 5, 1, 10, "pageSize");
    return {};
  }
  async discover(signal) {
    const result = [];
    for (const configured of this.profiles) {
      checkAbort(signal);
      const profile = expandPath(configured);
      const file = path.basename(profile) === "Bookmarks" ? profile : path.join(profile, "Bookmarks");
      result.push(...bookmarkItems(JSON.parse(await readText(file)), profile));
    }
    return result;
  }
  async fetchRecord(item, signal) {
    let page = "", extraction = this.fetchPages ? "unavailable" : "disabled";
    if (this.fetchPages) {
      try { page = await this.pageFetcher(item.url, { signal }); extraction = page ? "complete" : "empty"; }
      catch { checkAbort(signal); }
    }
    return document(item.id, item.title || item.url, [item.title, item.url, item.folder, page].filter(Boolean).join("\n\n"), { source_kind: "chrome_bookmark", source_url: item.url, bookmark_folder: item.folder, chrome_profile: item.profile, extraction });
  }
}
main(import.meta.url, new ChromeBookmarksSource());
