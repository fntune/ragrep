export function loadQueries(options = {}) {
  const inlineEnv = options.inlineEnv || 'LOAD_QUERIES';
  const fileEnv = options.fileEnv || 'LOAD_QUERY_FILE';
  const fallbackFile = options.fallbackFile || '../queries.txt';
  const inline = __ENV[inlineEnv] || __ENV.LOAD_QUERIES || '';
  const queryFile = __ENV[fileEnv] || __ENV.LOAD_QUERY_FILE || fallbackFile;
  const raw = inline ? inline.split('|').join('\n') : open(queryFile);
  const queries = raw
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);
  if (queries.length === 0) {
    throw new Error('load query set is empty');
  }
  return queries;
}
