# Super HD Image Fix & Recolour (Client‑side)

A **static** web app you can host on **GitHub Pages**. Users upload a photo and the browser performs:
- Auto contrast (CLAHE)
- Gray‑world white balance
- Denoise (bilateral)
- Unsharp mask (sharpen)
- Optional recolour for grayscale photos (gentle LAB bias)
- 1×/2×/4× upscale (bicubic)

All processing is **on-device** via **OpenCV.js (WASM)**. No server, no uploads elsewhere.

## Quick start
1. Put these files in a GitHub repo.
2. In **Settings → Pages**, choose *Deploy from a branch* (root or `/docs`).
3. Open your GitHub Pages URL, upload an image, tweak sliders, click **Download**.

## Notes
- This is a best‑effort classic pipeline. For true ML super‑resolution or photo‑real colorization, see **Advanced** below.
- Mobile Safari/Chrome are supported; large images may be downscaled for preview memory safety.

## Advanced (optional)
You can plug in ONNX Runtime Web models for **ESRGAN** super‑resolution or a real colorization model. Host the `.onnx` files in your repo and load them via `ort.InferenceSession` in `script.js`. Keep models small to preserve load time (GitHub Pages is static hosting).

## Credits
- OpenCV.js via CDN: `@techstark/opencv-js`
