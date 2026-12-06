// Run against tests/fake_runtime.py; this is NOT an inference quality test.
import assert from 'node:assert/strict';

const root = process.argv[2] || 'http://127.0.0.1:7860';
const pngBase64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAADklEQVR4nGP4z8BQDwAEgAF/QualIQAAAABJRU5ErkJggg==';
const bytes = Buffer.from(pngBase64, 'base64');

const form = new FormData();
form.append('file', new Blob([bytes], { type: 'image/png' }), 'tiny.png');
const uploadResp = await fetch(`${root}/api/upload`, { method: 'POST', body: form });
assert.equal(uploadResp.status, 200);
const upload = await uploadResp.json();
assert.ok(upload.path);

const streamResp = await fetch(`${root}/api/enhance_stream`, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ source: upload.path, scale: 2, creativity: 4 }),
});
assert.equal(streamResp.status, 200);
const text = await streamResp.text();
const events = text
  .split('\n')
  .filter(line => line.startsWith('data:'))
  .map(line => JSON.parse(line.slice(5).trim()));

const phases = events.map(e => e.phase);
const ready = events.find(e => e.phase === 'ready');
assert.ok(ready);
assert.deepEqual(ready.output_size, [16, 16]);

const fileResp = await fetch(`${root}${ready.image_url}`);
assert.equal(fileResp.status, 200);
assert.equal(fileResp.headers.get('content-type'), 'image/png');
console.log('JS fetch upload, SSE stream and PNG download verified.', phases);
