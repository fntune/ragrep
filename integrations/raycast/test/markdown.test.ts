import assert from "node:assert/strict";
import { test } from "node:test";
import { inert, inline, literal } from "../src/markdown.ts";

const REMOTE = ["    ![x](https://t.example/p.png)", "![x](https://t.example/p.png)", "![x][r]\n\n[r]: https://t.example/p.png", "<img src=\"https://t.example/p.png\">"];

test("record text renders as literal text", () => {
  for (const text of REMOTE) {
    const markdown = literal(text);
    assert.doesNotMatch(markdown, /(^|[^\\])(!\[|<)/);
    assert.equal(markdown.replace(/\\(.)/g, "$1").replace(/\u00A0/g, " ").replace(/ {2}\n/g, "\n"), text);
  }
  assert.equal(literal("# a\n- b"), "\\# a  \n\\- b");
  const indented = literal("    ![x](https://t.example/p.png)\n\tfn main() {}");
  assert.doesNotMatch(indented, /^( {4}|\t)/m);
  assert.equal(indented.replace(/\\(.)/g, "$1").replace(/\u00A0/g, " "), "    ![x](https://t.example/p.png)  \n    fn main() {}");
  assert.equal(inline("line\n![x](u)"), "line \\!\\[x\\]\\(u\\)");
});

test("model output cannot load images or render HTML", () => {
  for (const text of REMOTE) assert.doesNotMatch(inert(text), /!\[|<[a-z]/i);
  assert.equal(inert("**bold** and `code`"), "**bold** and `code`");
});
