const PUNCTUATION = /[!-/:-@[-`{-~]/g;
const NBSP = "\u00A0";
const BREAK = "​";

/** Markdown that shows record text exactly, with no links, images, HTML or block structure. */
export function literal(text: string): string {
  return text.split(/\r\n?|\n/).map(line => indent(line).replace(PUNCTUATION, "\\$&")).join("  \n");
}

// Markdown counts only spaces and tabs as indentation, so non-breaking spaces keep the indentation visible without starting a code block.
function indent(line: string): string {
  return line.replace(/^[ \t]+/, space => space.replace(/\t/g, "    ").replace(/ /g, NBSP));
}

/** One-line literal text for headings and quotes. */
export function inline(text: string): string {
  return literal(text.replace(/\s+/g, " ").trim());
}

/** Model Markdown that keeps its formatting but cannot load an image or render HTML. */
export function inert(markdown: string): string {
  // A zero-width space is invisible inside code, where a backslash escape would show.
  return markdown.replace(/!\[/g, `!${BREAK}[`).replace(/</g, `<${BREAK}`);
}
