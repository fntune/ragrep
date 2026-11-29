// k6 load script: generic multi-leg /search/batch at a fixed arrival rate.
import http from 'k6/http';
import { check } from 'k6';
import { loadQueries } from './queries.js';

const BASE = __ENV.BASE_URL || 'http://127.0.0.1:8080';
const TOKEN = __ENV.RAGREP_AUTH_TOKEN || '';
const REQUESTED_LEGS = Math.max(1, Math.min(10, Number(__ENV.LOAD_BATCH_LEGS || 2)));
const QUERIES = loadQueries();

export const options = {
  scenarios: {
    batch: {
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
    http_req_duration: ['p(99)<300'],
  },
};

const headers = { 'Content-Type': 'application/json' };
if (TOKEN) {
  headers.Authorization = `Bearer ${TOKEN}`;
}
const params = { headers };

const LEG_TEMPLATES = [
  { id: 'articles', index: 'help-articles', n: 5, filter: 'portal_id=800' },
  { id: 'offers', index: 'help-offers', n: 3, filter: 'portal_id=800' },
  { id: 'videos', index: 'help-videos', n: 3, filter: 'playlist_id=playlist-support' },
  { id: 'articles_all', index: 'help-articles', n: 5 },
  { id: 'offers_all', index: 'help-offers', n: 3 },
  { id: 'videos_all', index: 'help-videos', n: 3 },
  { id: 'articles_published', index: 'help-articles', n: 5, filter: 'status=2' },
  { id: 'offers_published', index: 'help-offers', n: 3, filter: 'status=2' },
  { id: 'videos_playlist', index: 'help-videos', n: 3, filter: 'playlist_id=playlist-support' },
  { id: 'all_allowed', n: 5, filter: 'portal_id=800' },
];

export default function () {
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  const body = JSON.stringify({
    q,
    defaults: {
      mode: 'hybrid',
      n: 5,
      context: 0,
      full: true,
      scores: true,
      metadata: true,
      total_matches: false,
    },
    legs: LEG_TEMPLATES.slice(0, REQUESTED_LEGS),
  });
  const res = http.post(`${BASE}/search/batch`, body, params);
  check(res, {
    'status is 200': (r) => r.status === 200,
    'sections present': (r) => {
      const payload = r.json();
      return payload && payload.sections && Object.keys(payload.sections).length === REQUESTED_LEGS;
    },
  });
}
