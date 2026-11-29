// k6 load script: semantic /search at a fixed arrival rate.
// Tunables (env): BASE_URL, RAGREP_AUTH_TOKEN, RPS, DURATION, LOAD_P99_MS.
// See tests/perf/load/README.md. Thresholds are calibration targets — tune to the
// real corpus + in-cluster path before treating them as a release gate.
// LOAD_P99_MS widens the latency threshold for inherently slow exact-scan
// lanes (uncached flat search is bandwidth-bound, tens of ms per query).
import http from 'k6/http';
import { check } from 'k6';
import { loadQueries } from './queries.js';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const TOKEN = __ENV.RAGREP_AUTH_TOKEN || '';
const QUERIES = loadQueries();

export const options = {
  scenarios: {
    semantic: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 200),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: 50,
      maxVUs: 300,
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.005'],
    http_req_duration: [`p(99)<${Number(__ENV.LOAD_P99_MS || 50)}`],
  },
};

const params = TOKEN ? { headers: { Authorization: `Bearer ${TOKEN}` } } : {};

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const res = http.get(`${BASE}/search?q=${encodeURIComponent(q)}&mode=semantic&n=5`, params);
  check(res, { 'status is 200': (r) => r.status === 200 });
}
