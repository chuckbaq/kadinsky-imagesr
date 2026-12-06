export const MAX_OUTPUT_SIDE = 8192;
// Match Python round(), including half-to-even, for the server's resizing rule.
export function roundEven(n) { const i = Math.floor(n); return n - i === .5 ? i + (i % 2) : Math.round(n); }
export function fittedSize(width, height, scale) {
  const limit = MAX_OUTPUT_SIDE / scale;
  const ratio = Math.min(1, limit / Math.max(width, height));
  return [Math.max(1, roundEven(width * ratio)), Math.max(1, roundEven(height * ratio))];
}
export function sizeText(size) { return `${size[0]} × ${size[1]}`; }
export function viewerSize(image, viewport, mode) {
  const ratios = [viewport[0] / image[0], viewport[1] / image[1]];
  const ratio = mode === 'actual' ? 1 : mode === 'fill' ? Math.max(...ratios) : Math.min(...ratios);
  return image.map(side => Math.max(1, side * ratio));
}
// Anchor the handle to the visible image; clip both views at the same image pixel.
export function comparisonGeometry(frame, view, split) {
  const left = Math.max(frame.left, view.left), top = Math.max(frame.top, view.top);
  const width = Math.max(0, Math.min(frame.left + frame.width, view.left + view.width) - left);
  const height = Math.max(0, Math.min(frame.top + frame.height, view.top + view.height) - top);
  const cut = left + width * split / 100;
  return { left: left - view.left, top: top - view.top, width, height,
    clip: Math.max(0, Math.min(100, (cut - frame.left) / frame.width * 100)) };
}
export function messageText(error) {
  const value = error?.message ?? error;
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.map(item => item?.message || '').filter(Boolean).join(' ');
  return 'The request could not finish. Please try again.';
}

