import { readFile, lstat } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { getPreferenceValues, showToast, Toast } from "@raycast/api";
import { KnowledgeClient, ServiceError } from "@ragrep/client";

export async function connect(): Promise<KnowledgeClient> {
  const preferences = getPreferenceValues<{ connectionFile?: string; serviceUrl?: string; token?: string }>();
  if (preferences.serviceUrl) {
    if (!preferences.token) throw new Error("Set the service bearer token in extension preferences");
    return new KnowledgeClient({ baseUrl: preferences.serviceUrl, token: preferences.token });
  }
  const file = preferences.connectionFile?.replace(/^~(?=\/)/, homedir()) || join(homedir(), "Library/Application Support/Ragrep/connection.json");
  const stat = await lstat(file).catch(() => { throw new Error("Start Ragrep, or choose its connection.json in extension preferences"); });
  if (!stat.isFile() || stat.isSymbolicLink() || (stat.mode & 0o077) !== 0 || (process.getuid && stat.uid !== process.getuid())) {
    throw new Error("The service connection file must be owned by you with mode 0600");
  }
  const discovery = JSON.parse(await readFile(file, "utf8")) as { address: string; token: string; protocolVersion: number };
  if (discovery.protocolVersion !== 1) throw new Error("This service version is unsupported; update Ragrep");
  return new KnowledgeClient({ baseUrl: discovery.address, token: discovery.token });
}

export async function report(error: unknown): Promise<void> {
  if (error instanceof Error && error.name === "AbortError") return;
  await showToast({ style: Toast.Style.Failure,
    title: error instanceof ServiceError ? error.code : "Ragrep unavailable",
    message: error instanceof Error ? error.message : String(error) });
}

export function sourceUrl(url?: string | null): string | undefined {
  if (!url) return;
  try { if (["https:", "http:", "file:"].includes(new URL(url).protocol)) return url; } catch { /* invalid source URL */ }
}
