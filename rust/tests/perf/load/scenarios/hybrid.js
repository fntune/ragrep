// k6 load script: hybrid /search at a fixed arrival rate.
// Tunables (env): BASE_URL, RAGREP_AUTH_TOKEN, RPS, DURATION.
// See tests/perf/load/README.md. Thresholds are calibration targets — tune to the
// real corpus + in-cluster path before treating them as a release gate.
import http from 'k6/http';
import { check } from 'k6';
import { loadQueries } from './queries.js';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const TOKEN = __ENV.RAGREP_AUTH_TOKEN || '';
const QUERIES = loadQueries();

export const options = {
  scenarios: {
    hybrid: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 50),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: 50,
      maxVUs: 200,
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
  const res = http.get(`${BASE}/search?q=${encodeURIComponent(q)}&mode=hybrid&n=5`, params);
  check(res, { 'status is 200': (r) => r.status === 200 });
}
