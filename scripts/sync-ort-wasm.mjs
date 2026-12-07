import fs from 'node:fs';
import path from 'node:path';

const srcDir = path.resolve('node_modules/onnxruntime-web/dist');
const dstDir = path.resolve('public/ort');

fs.rmSync(dstDir, { recursive: true, force: true });
fs.mkdirSync(dstDir, { recursive: true });

// Keep only lean single-threaded/SIMD WASM runtime (<15MB) for offline PWA + Cloudflare 25 MiB per-asset limit
const REQUIRED_FILES = [
  'ort-wasm-simd-threaded.wasm',
  'ort-wasm-simd-threaded.mjs',
];

if (fs.existsSync(srcDir)) {
  for (const file of REQUIRED_FILES) {
    const src = path.join(srcDir, file);
    if (fs.existsSync(src)) {
      fs.copyFileSync(src, path.join(dstDir, file));
    }
  }
  console.log('Synced lean onnxruntime-web WASM artifacts to public/ort/');
} else {
  console.warn('onnxruntime-web/dist not found yet; skipping sync.');
}
