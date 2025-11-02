// All processing is client-side using OpenCV.js (WASM).
// Pipeline: auto contrast (CLAHE), gray-world WB, denoise (bilateral), unsharp mask, saturation boost, and upscale.
let cvReady = false;
let srcImg = null;

const fileInput = document.getElementById('fileInput');
const canvasIn = document.getElementById('canvasIn');
const canvasOut = document.getElementById('canvasOut');
const statusEl = document.getElementById('status');
const downloadBtn = document.getElementById('downloadBtn');
const autoBtn = document.getElementById('autoBtn');
const scaleSel = document.getElementById('scale');
const strengthRange = document.getElementById('strength');
const satRange = document.getElementById('sat');
const denoiseRange = document.getElementById('denoise');

// Wait for OpenCV
window.Module = {
  onRuntimeInitialized() {
    cvReady = true;
    status('OpenCV.js loaded. Select an image.');
  }
};

function status(msg){ statusEl.textContent = msg; }

fileInput.addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    // Draw original
    const ctx = canvasIn.getContext('2d');
    const maxDim = 1600;
    const {w, h} = fitWithin(img.width, img.height, maxDim, maxDim);
    canvasIn.width = w; canvasIn.height = h;
    ctx.drawImage(img, 0, 0, w, h);
    srcImg = canvasToMat(canvasIn);
    status('Image loaded. Click Auto Fix or adjust sliders.');
    process();
    downloadBtn.disabled = false;
  };
  img.onerror = () => status('Could not load image.');
  img.src = URL.createObjectURL(file);
});

autoBtn.addEventListener('click', () => {
  // Sensible defaults
  scaleSel.value = '2';
  strengthRange.value = 65;
  satRange.value = 20;
  denoiseRange.value = 25;
  process();
});

[scaleSel, strengthRange, satRange, denoiseRange].forEach(el => {
  el.addEventListener('input', () => process());
});

downloadBtn.addEventListener('click', () => {
  const link = document.createElement('a');
  link.download = 'enhanced.jpg';
  canvasOut.toBlob(b => {
    link.href = URL.createObjectURL(b);
    link.click();
  }, 'image/jpeg', 0.95);
});

function fitWithin(w, h, maxW, maxH){
  const r = Math.min(maxW/w, maxH/h, 1);
  return {w: Math.round(w*r), h: Math.round(h*r)};
}

function canvasToMat(c){
  const ctx = c.getContext('2d');
  const imgData = ctx.getImageData(0,0,c.width,c.height);
  const mat = cv.matFromImageData(imgData);
  return mat;
}

function matToCanvas(mat, canvas){
  const img = new ImageData(new Uint8ClampedArray(mat.data), mat.cols, mat.rows);
  canvas.width = mat.cols; canvas.height = mat.rows;
  const ctx = canvas.getContext('2d');
  ctx.putImageData(img, 0, 0);
}

function isGrayscale(mat){
  // Heuristic: low chroma in HSV
  let hsv = new cv.Mat();
  cv.cvtColor(mat, hsv, cv.COLOR_RGBA2RGB);
  cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);
  const channels = new cv.MatVector();
  cv.split(hsv, channels);
  const S = channels.get(1);
  const mean = cv.mean(S)[0];
  S.delete(); channels.delete(); hsv.delete();
  return mean < 10; // low saturation
}

function grayWorldWhiteBalance(src){
  // Simple gray-world WB in RGB
  const rgb = new cv.Mat();
  cv.cvtColor(src, rgb, cv.COLOR_RGBA2RGB);
  const channels = new cv.MatVector();
  cv.split(rgb, channels);
  const r = channels.get(2), g = channels.get(1), b = channels.get(0);
  const rMean = cv.mean(r)[0], gMean = cv.mean(g)[0], bMean = cv.mean(b)[0];
  const gray = (rMean + gMean + bMean) / 3;
  const rGain = gray / (rMean + 1e-6), gGain = gray / (gMean + 1e-6), bGain = gray / (bMean + 1e-6);
  // scale
  cv.multiply(r, new cv.Mat(r.rows, r.cols, r.type(), rGain), r);
  cv.multiply(g, new cv.Mat(g.rows, g.cols, g.type(), gGain), g);
  cv.multiply(b, new cv.Mat(b.rows, b.cols, b.type(), bGain), b);
  channels.set(0, b); channels.set(1, g); channels.set(2, r);
  cv.merge(channels, rgb);
  const out = new cv.Mat();
  cv.cvtColor(rgb, out, cv.COLOR_RGB2RGBA);
  r.delete(); g.delete(); b.delete();
  channels.delete(); rgb.delete();
  return out;
}

function claheLuminance(src){
  // CLAHE on L channel in LAB for contrast
  const lab = new cv.Mat();
  cv.cvtColor(src, lab, cv.COLOR_RGBA2LAB);
  const chans = new cv.MatVector();
  cv.split(lab, chans);
  const L = chans.get(0);
  const clahe = new cv.CLAHE(3.0, new cv.Size(8,8)); // clipLimit, tileGrid
  clahe.apply(L, L);
  chans.set(0, L);
  cv.merge(chans, lab);
  const out = new cv.Mat();
  cv.cvtColor(lab, out, cv.COLOR_LAB2RGBA);
  L.delete(); clahe.delete(); chans.delete(); lab.delete();
  return out;
}

function boostSaturation(src, amount){
  // amount range [-50..100], convert to scale
  const scale = 1 + (Number(amount) / 100);
  const hsv = new cv.Mat();
  cv.cvtColor(src, hsv, cv.COLOR_RGBA2RGB);
  cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);
  const chans = new cv.MatVector();
  cv.split(hsv, chans);
  const S = chans.get(1);
  cv.multiply(S, new cv.Mat(S.rows, S.cols, S.type(), scale), S);
  cv.min(S, new cv.Mat(S.rows, S.cols, S.type(), 255), S);
  chans.set(1, S);
  cv.merge(chans, hsv);
  const out = new cv.Mat();
  cv.cvtColor(hsv, out, cv.COLOR_HSV2RGB);
  cv.cvtColor(out, out, cv.COLOR_RGB2RGBA);
  S.delete(); chans.delete(); hsv.delete();
  return out;
}

function bilateralDenoise(src, denoise){
  const strength = Number(denoise);
  if (strength <= 0) return src.clone();
  const d = 7;
  const sigmaColor = 25 + strength*2;
  const sigmaSpace = 5 + strength*0.6;
  const rgb = new cv.Mat();
  cv.cvtColor(src, rgb, cv.COLOR_RGBA2RGB);
  const out = new cv.Mat();
  cv.bilateralFilter(rgb, out, d, sigmaColor, sigmaSpace, cv.BORDER_DEFAULT);
  const dst = new cv.Mat();
  cv.cvtColor(out, dst, cv.COLOR_RGB2RGBA);
  rgb.delete(); out.delete();
  return dst;
}

function unsharpMask(src, strength){
  // strength: 0..100
  const sigma = 0.8 + (Number(strength)/100)*2.2; // 0.8..3.0
  const amount = 0.6 + (Number(strength)/100)*1.2; // 0.6..1.8
  const blurred = new cv.Mat();
  cv.GaussianBlur(src, blurred, new cv.Size(0,0), sigma, sigma, cv.BORDER_DEFAULT);
  const dst = new cv.Mat();
  // dst = src*(1+amount) + blurred*(-amount)
  cv.addWeighted(src, 1+amount, blurred, -amount, 0, dst);
  blurred.delete();
  return dst;
}

function upscale(src, factor){
  const f = Number(factor||1);
  if (f===1) return src.clone();
  const dst = new cv.Mat();
  const dsize = new cv.Size(Math.round(src.cols*f), Math.round(src.rows*f));
  cv.resize(src, dst, dsize, 0, 0, cv.INTER_CUBIC);
  return dst;
}

function recolourIfGrayscale(src){
  // Heuristic recolour: if grayscale, add gentle colorization via mapped warm/cool tones
  if (!isGrayscale(src)) return src.clone();
  // Map luminance to a subtle color gradient
  const lab = new cv.Mat();
  cv.cvtColor(src, lab, cv.COLOR_RGBA2LAB);
  const chans = new cv.MatVector();
  cv.split(lab, chans);
  const L = chans.get(0), A = chans.get(1), B = chans.get(2);
  // push A slightly towards warm skin tones, B towards gentle yellows
  const aBias = new cv.Mat(A.rows, A.cols, A.type(), 3); // +3
  const bBias = new cv.Mat(B.rows, B.cols, B.type(), 8); // +8
  cv.add(A, aBias, A);
  cv.add(B, bBias, B);
  chans.set(1, A); chans.set(2, B);
  cv.merge(chans, lab);
  const out = new cv.Mat();
  cv.cvtColor(lab, out, cv.COLOR_LAB2RGBA);
  aBias.delete(); bBias.delete(); L.delete(); A.delete(); B.delete(); chans.delete(); lab.delete();
  return out;
}

function process(){
  if (!cvReady){ status('Loading OpenCV…'); return; }
  if (!srcImg){ status('Select an image.'); return; }
  status('Processing…');

  // 1) Contrast/CLAHE
  let step1 = claheLuminance(srcImg);
  // 2) White balance (gray-world)
  let step2 = grayWorldWhiteBalance(step1); step1.delete();
  // 3) Optional recolour for grayscale
  let step3 = recolourIfGrayscale(step2); step2.delete();
  // 4) Denoise
  let step4 = bilateralDenoise(step3, denoiseRange.value); step3.delete();
  // 5) Unsharp mask
  let step5 = unsharpMask(step4, strengthRange.value); step4.delete();
  // 6) Saturation boost
  let step6 = boostSaturation(step5, satRange.value); step5.delete();
  // 7) Upscale
  let step7 = upscale(step6, scaleSel.value); step6.delete();

  // Render
  matToCanvas(step7, canvasOut);
  step7.delete();

  // Also show the (maybe resized) original for fair side-by-side
  matToCanvas(srcImg, canvasIn);

  status('Done. Adjust sliders for fine-tune, then Download.');
}
