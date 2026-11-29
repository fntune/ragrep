// k6 script for standard-dataset /search/batch benchmark queries.
import http from 'k6/http';
import { check } from 'k6';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const INDEX = __ENV.INDEX || '';
const N = Number(__ENV.N || 10);
const BATCH_LEGS = Math.max(1, Math.min(10, Number(__ENV.BATCH_LEGS || 2)));
const QUERY_FILE = __ENV.QUERY_FILE || './queries.txt';
const QUERIES = open(QUERY_FILE)
  .split('\n')
  .map((s) => s.trim())
  .filter(Boolean);

export const options = {
  scenarios: {
    batch: {
      executor: 'constant-arrival-rate',
      rate: Number(__ENV.RPS || 25),
      timeUnit: '1s',
      duration: __ENV.DURATION || '30s',
      preAllocatedVUs: Number(__ENV.PREALLOCATED_VUS || 50),
      maxVUs: Number(__ENV.MAX_VUS || 300),
    },
  },
  summaryTrendStats: ['min', 'avg', 'med', 'p(50)', 'p(90)', 'p(95)', 'p(99)', 'max'],
};

const headers = { 'Content-Type': 'application/json' };

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const legs = [];
  for (let i = 1; i <= BATCH_LEGS; i += 1) {
    const leg = { id: `leg_${i}`, mode: 'hybrid', n: N };
    if (INDEX) {
      leg.index = INDEX;
    }
    legs.push(leg);
  }
  const body = JSON.stringify({
    q,
    defaults: {
      mode: 'hybrid',
      n: N,
      context: 0,
      full: false,
      scores: false,
      metadata: false,
      total_matches: false,
    },
    legs,
  });
  const res = http.post(`${BASE}/search/batch`, body, { headers });
  check(res, {
    'status is 200': (r) => r.status === 200,
    'sections present': (r) => {
      const payload = r.json();
      return payload && payload.sections && Object.keys(payload.sections).length === BATCH_LEGS;
    },
  });
}
