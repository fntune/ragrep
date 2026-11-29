import test from 'node:test';
import assert from 'node:assert/strict';
import { AieTalksSource, itemsFromLocations, sitemapLocations } from './main.mjs';

function fixture({ failure } = {}) {
  const calls = [];
  const fetcher = async (url, options) => {
    calls.push({ url, method: options.method, body: options.body });
    if (url.endsWith('sitemap-index.xml')) return new Response('<sitemapindex><sitemap><loc>https://aietalks.com/sitemap-0.xml</loc></sitemap></sitemapindex>');
    if (url.endsWith('sitemap-0.xml')) return new Response('<urlset><url><loc>https://aietalks.com/talks/alpha</loc></url><url><loc>https://aietalks.com/talks/beta</loc></url><url><loc>https://aietalks.com/packs/context</loc></url></urlset>');
    const request = JSON.parse(options.body);
    if (request.method === 'notifications/initialized') return new Response(null, { status: 202 });
    if (request.method === 'initialize') return new Response(JSON.stringify({ jsonrpc: '2.0', id: request.id, result: { protocolVersion: '2025-03-26' } }), { headers: { 'Content-Type': 'application/json' } });
    const slug = request.params.arguments.id;
    if (failure === slug) return new Response('server error', { status: 500 });
    const result = { structuredContent: { id: slug, title: slug, url: `https://aietalks.com/talks/${slug}`, text: `# ${slug}\nPublished: 2026-10-31\n\n[01:20](https://www.youtube.com/watch?v=abc&t=80s)\nUseful summary.`, metadata: { youtube_url: 'https://www.youtube.com/watch?v=abc', speakers: 'Test speaker', tags: ['retrieval'] } } };
    return new Response(`event: message\ndata: ${JSON.stringify({jsonrpc:'2.0',id:request.id,result})}\n\n`, {headers:{'Content-Type':'text/event-stream'}});
  };
  return {source:new AieTalksSource({fetcher}),calls};
}

test('discovers only canonical talk and pack records, preserving escaped URLs', () => {
  assert.deepEqual(sitemapLocations('<loc>https://a.test/?x=1&amp;y=2</loc>'), ['https://a.test/?x=1&y=2']);
  const items = itemsFromLocations(['https://aietalks.com/talks/alpha','https://aietalks.com/talks/alpha','https://aietalks.com/talks/2026','https://aietalks.com/packs/context','https://evil.test/talks/secret']);
  assert.deepEqual(items.map(item=>item.id),['pack:context','talk:alpha']);
});

test('pages a full scan, checkpoints, and emits complete deletion inventory only at the end', async () => {
  const {source,calls}=fixture();
  const first=await source.sync(null,{pageSize:2});
  assert.equal(first.complete,false);
  assert.deepEqual(first.progress,{completed:2,total:3});
  assert.equal(first.discoveredIds,undefined);
  assert.equal(first.records.length,2);
  assert.equal(first.checkpoint.offset,2);
  assert.equal(first.records[1].metadata.content_kind,'talk_summary');
  assert.equal(first.records[1].metadata.youtube_url,'https://www.youtube.com/watch?v=abc');
  assert.match(first.records[1].content,/t=80s/);
  const second=await source.sync(first.checkpoint,{pageSize:2});
  assert.equal(second.complete,true);
  assert.deepEqual(second.progress,{completed:3,total:3});
  assert.equal(second.checkpoint,null);
  assert.deepEqual(second.discoveredIds,['pack:context','talk:alpha','talk:beta']);
  assert.equal(calls.filter(call=>call.url.endsWith('sitemap-index.xml')).length,1);
  assert.ok(calls.every(call=>!call.body || !JSON.parse(call.body).params?.name?.includes('search')));
});

test('a failed fetch cannot advance the input checkpoint or trigger deletion', async () => {
  const {source}=fixture({failure:'beta'});
  const first=await source.sync(null,{pageSize:2});
  const snapshot=structuredClone(first.checkpoint);
  await assert.rejects(source.sync(first.checkpoint,{pageSize:2}),/HTTP 500/);
  assert.deepEqual(first.checkpoint,snapshot);
});

test('rejects malformed checkpoints and invalid configuration', async () => {
  const {source}=fixture();
  await assert.rejects(source.sync({version:1,items:[],offset:-1},{}),/checkpoint/);
  assert.throws(()=>source.configure({pageSize:100}),/pageSize/);
  assert.throws(()=>source.configure({endpoint:'https://example.com'}),/Unsupported/);
});

test('empty or invalid enumeration never implies all records were deleted', async () => {
  const source=new AieTalksSource({fetcher:async()=>new Response('<urlset></urlset>')});
  await assert.rejects(source.sync(null,{}),/Empty sitemap/);
});
