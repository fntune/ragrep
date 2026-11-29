import path from "node:path";
import os from "node:os";
import { readdir, lstat, realpath } from "node:fs/promises";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { checkAbort, MAX_ITEMS } from "./index.mjs";

const exec = promisify(execFile);
const EXCLUDED_DIRS = new Set([".git", ".hg", ".svn", "node_modules", "target", "dist", "build", ".next", ".cache", "__pycache__", ".venv", "venv", "state", "logs"]);
const SECRET_NAME = /^(?:\.env(?:\..*)?|credentials(?:\..*)?|secrets?(?:\..*)?|id_(?:rsa|ed25519|dsa)|.*\.(?:pem|key|p12|pfx|sqlite|sqlite3|db))$/i;

const VANISHED = new Set(["ENOENT", "ENOTDIR"]);

/** Use as `.catch(vanished)` when a file from discovery is read: a deleted file keeps its old record until the next inventory. */
export function vanished(error) {
  if (VANISHED.has(error?.code)) return null;
  throw error;
}

export const expandPath = value => path.resolve(value.startsWith("~/") ? path.join(os.homedir(), value.slice(2)) : value);
export function permitted(relative, extensions) {
  const parts = relative.split(/[\\/]/);
  if (parts.some(part => EXCLUDED_DIRS.has(part)) || SECRET_NAME.test(parts.at(-1))) return false;
  return !extensions?.length || extensions.includes(path.extname(relative).toLowerCase());
}
export async function safeFile(root, file) {
  const resolved = await realpath(file);
  const relative = path.relative(root, resolved);
  if (relative.startsWith(`..${path.sep}`) || relative === ".." || path.isAbsolute(relative)) throw new Error("Source file escaped its configured root");
  return resolved;
}
export async function filesInRoot(value, { extensions, git = false, signal } = {}) {
  const root = await realpath(expandPath(value));
  if (!(await lstat(root)).isDirectory()) throw new Error("Source root must be a directory");
  let names;
  if (git) {
    try {
      const { stdout } = await exec("git", ["-C", root, "ls-files", "--cached", "--others", "--exclude-standard", "-z"], { maxBuffer: 16 * 1024 * 1024, timeout: 20_000, signal });
      names = [...new Set(stdout.split("\0").filter(Boolean))];
    } catch (error) {
      if (error.code !== 128 && error.code !== "ENOENT") throw error;
      throw new Error("Code source must be a readable Git working tree");
    }
  } else {
    names = [];
    const visit = async directory => {
      checkAbort(signal);
      for (const entry of await readdir(directory, { withFileTypes: true })) {
        if (entry.isSymbolicLink()) continue;
        const name = path.join(directory, entry.name);
        const relative = path.relative(root, name);
        if (entry.isDirectory()) { if (!EXCLUDED_DIRS.has(entry.name) && !entry.name.startsWith(".")) await visit(name); }
        else if (entry.isFile() && permitted(relative, extensions)) names.push(relative);
        if (names.length > MAX_ITEMS) throw new Error("Source inventory exceeds file limit");
      }
    };
    await visit(root);
  }
  const result = [];
  for (const relative of names.sort()) {
    checkAbort(signal);
    if (!permitted(relative, extensions)) continue;
    const file = path.join(root, relative);
    let stat;
    try { stat = await lstat(file); } catch (error) {
      // Git intentionally lists deleted tracked paths. A filesystem walk only
      // lists files it actually saw, so a later disappearance invalidates that
      // inventory instead of authorizing reconciliation from a partial view.
      if (git && error.code === "ENOENT") continue;
      throw error;
    }
    if (stat.isSymbolicLink() || !stat.isFile()) continue;
    await safeFile(root, file);
    result.push({ root, file, relative, size: stat.size, modified: stat.mtime.toISOString() });
  }
  return result;
}
