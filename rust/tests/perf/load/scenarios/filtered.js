// k6 load script: filtered hybrid /search at a fixed arrival rate.
import http from 'k6/http';
import { check } from 'k6';
import { loadQueries } from './queries.js';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const TOKEN = __ENV.RAGREP_AUTH_TOKEN || '';
const QUERIES = loadQueries();

export const options = {
  scenarios: {
    filtered: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 25),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: 50,
      maxVUs: 200,
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.005'],
    http_req_duration: ['p(99)<250'],
  },
};

const params = TOKEN ? { headers: { Authorization: `Bearer ${TOKEN}` } } : {};

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const url = `${BASE}/search?q=${encodeURIComponent(q)}&mode=hybrid&n=5&filter=portal_id%3D800`;
  const res = http.get(url, params);
  check(res, { 'status is 200': (r) => r.status === 200 });
}
