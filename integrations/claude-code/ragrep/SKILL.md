---
name: ragrep
description: Search indexed docs, notes, tickets and other knowledge with ragrep instead of grep when the wording of the answer is unknown. Use when a question is about what something means, how something works, or where a topic is discussed, and a ragrep index exists for it.
---

# ragrep

`ragrep` answers a query with hybrid retrieval: dense vectors and BM25, fused
with Reciprocal Rank Fusion. It finds passages that say the same thing in other
words, and still ranks exact identifiers such as error codes first.

Always ask for JSON, so results are easy to read and cite:

```bash
ragrep "<question in plain words>" --json -n 8
```

Useful flags:

- `-m hybrid` (default), `-m semantic` for meaning only, `-m grep` for an exact
  substring.
- `-i <index>` scopes the search to one named index.
- `-f key=value` filters on metadata. Repeat it to AND filters.
- `--after 2w` or `--before 2026-01-01` bounds by date.
- `--full` returns whole chunks instead of snippets.
- `--server http://host:8080` queries a running `ragrep serve` instead of the
  local index. `RAGREP_SERVER` sets the same thing.

How to use the results:

- Read the top results before answering, and cite each by `title` and `id`.
- If the top results do not answer the question, rephrase once in different
  words, then try `-m grep` with the most specific term from the question.
- Say plainly when nothing relevant comes back rather than guessing.

`ragrep stats` shows which indexes exist and how many chunks each holds.
