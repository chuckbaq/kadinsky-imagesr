import test from 'node:test';
import assert from 'node:assert/strict';
import { fittedSize, messageText, viewerSize, comparisonGeometry } from '../static/image-utils.mjs';
test('Preview dimensions respect server limits and rounding', () => {
  assert.deepEqual(fittedSize(4000, 3000, 4), [2048, 1536]);
  assert.deepEqual(fittedSize(3000, 4000, 4), [1536, 2048]);
  assert.deepEqual(fittedSize(768, 576, 4), [768, 576]);
  assert.deepEqual(fittedSize(4096, 3, 4), [2048, 2]);
  assert.deepEqual(fittedSize(4096, 5, 4), [2048, 2]);
});
test('Square, portrait and landscape fill the viewer without stretching', () => {
  for (const image of [[512,512], [640,840], [1536,864]]) {
    const fill = viewerSize(image, [1363,756], 'fill');
    assert.ok(fill[0] >= 1363 && fill[1] >= 756);
    assert.ok(Math.abs(fill[0] / fill[1] - image[0] / image[1]) < 1e-10);
    const fit = viewerSize(image, [390,580], 'fit');
    assert.ok(fit[0] <= 390 && fit[1] <= 580);
    assert.deepEqual(viewerSize(image, [390,580], 'actual'), image);
  }
});
test('Comparison stays in view and shares the same image pixel after panning', () => {
  const view = { left:0, top:64, width:1000, height:600 };
  const frame = { left:-300, top:-200, width:1600, height:1200 };
  assert.deepEqual(comparisonGeometry(frame,view,50), {left:0,top:0,width:1000,height:600,clip:50});
  const panned = comparisonGeometry({...frame,left:-600}, view, 25);
  assert.equal(panned.left,0); assert.equal(panned.width,1000);
  assert.equal(-600 + 1600 * panned.clip / 100, 250);
  assert.deepEqual(comparisonGeometry({left:300,top:64,width:400,height:600},view,50),
    {left:300,top:0,width:400,height:600,clip:50});
});
test('Gradio errors remain readable across supported message shapes', () => {
  assert.equal(messageText({message:[{message:'Choose an image.'}]}), 'Choose an image.');
  assert.equal(messageText(new Error('Quota exceeded')), 'Quota exceeded');
});
