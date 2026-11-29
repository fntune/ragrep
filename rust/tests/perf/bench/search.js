// k6 script for standard-dataset benchmark queries.
import http from 'k6/http';
import { check } from 'k6';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const MODE = __ENV.MODE || 'hybrid';
const API_MODE = MODE === 'filtered' ? 'hybrid' : MODE;
const FILTER = __ENV.FILTER || '';
const INDEX = __ENV.INDEX || '';
const N = Number(__ENV.N || 10);
const QUERY_FILE = __ENV.QUERY_FILE || './queries.txt';
const QUERIES = open(QUERY_FILE)
  .split('\n')
  .map((s) => s.trim())
  .filter(Boolean);

export const options = {
  scenarios: {
    search: {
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

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const params = [
    `q=${encodeURIComponent(q)}`,
    `mode=${encodeURIComponent(API_MODE)}`,
    `n=${N}`,
    'context=0',
    'scores=false',
  ];
  if (INDEX) {
    params.push(`index=${encodeURIComponent(INDEX)}`);
  }
  if (MODE === 'filtered' && FILTER) {
    params.push(`filter=${encodeURIComponent(FILTER)}`);
  }
  const res = http.get(`${BASE}/search?${params.join('&')}`);
  check(res, { 'status is 200': (r) => r.status === 200 });
}
