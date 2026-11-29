// k6 load script: grep /search at a fixed arrival rate.
import http from 'k6/http';
import { check } from 'k6';
import { loadQueries } from './queries.js';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const TOKEN = __ENV.RAGREP_AUTH_TOKEN || '';
const QUERIES = loadQueries({
  inlineEnv: 'LOAD_GREP_QUERIES',
  fileEnv: 'LOAD_GREP_QUERY_FILE',
  fallbackFile: '../queries_grep_literal.txt',
});
const TOTAL_MATCHES = String(__ENV.LOAD_GREP_TOTAL_MATCHES || 'true').toLowerCase();
const FILTER = __ENV.LOAD_GREP_FILTER || '';

export const options = {
  scenarios: {
    grep: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 50),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: 50,
      maxVUs: 300,
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.005'],
    http_req_duration: ['p(99)<200'],
  },
};

const params = TOKEN ? { headers: { Authorization: `Bearer ${TOKEN}` } } : {};

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const totalMatches =
    TOTAL_MATCHES === 'false' || TOTAL_MATCHES === '0' || TOTAL_MATCHES === 'no'
      ? '&total_matches=false'
      : '';
  const filter = FILTER ? `&filter=${encodeURIComponent(FILTER)}` : '';
  const res = http.get(
    `${BASE}/search?q=${encodeURIComponent(q)}&mode=grep&n=5${totalMatches}${filter}`,
    params,
  );
  check(res, { 'status is 200': (r) => r.status === 200 });
}
