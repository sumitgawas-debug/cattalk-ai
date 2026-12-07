/**
 * Fast, deterministic radix-2 Cooley-Tukey FFT for real-valued frames.
 * Zero external dependencies; matches NumPy rfft / TensorFlow stft magnitudes.
 */

const BIT_REVERSAL_CACHE = new Map<number, Uint16Array>();
const TWIDDLE_CACHE = new Map<number, { cos: Float32Array; sin: Float32Array }>();

function getBitReversal(n: number): Uint16Array {
  const cached = BIT_REVERSAL_CACHE.get(n);
  if (cached) return cached;
  const bits = Math.round(Math.log2(n));
  const rev = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    let x = i;
    for (let b = 0; b < bits; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    rev[i] = r;
  }
  BIT_REVERSAL_CACHE.set(n, rev);
  return rev;
}

function getTwiddles(n: number): { cos: Float32Array; sin: Float32Array } {
  let cached = TWIDDLE_CACHE.get(n);
  if (cached) return cached;
  const half = n >> 1;
  const cos = new Float32Array(half);
  const sin = new Float32Array(half);
  for (let i = 0; i < half; i++) {
    const angle = (-2 * Math.PI * i) / n;
    cos[i] = Math.cos(angle);
    sin[i] = Math.sin(angle);
  }
  cached = { cos, sin };
  TWIDDLE_CACHE.set(n, cached);
  return cached;
}

/**
 * Compute magnitude spectrum [0..n/2] of a real input frame of length <= n (zero-padded to n).
 */
export function rfftMagnitude(frame: Float32Array, n = 512): Float32Array {
  const rev = getBitReversal(n);
  const { cos, sin } = getTwiddles(n);
  const re = new Float32Array(n);
  const im = new Float32Array(n);

  const copyLen = Math.min(frame.length, n);
  for (let i = 0; i < copyLen; i++) {
    re[rev[i]!] = frame[i]!;
  }

  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j++) {
        const k = j * step;
        const wr = cos[k]!;
        const wi = sin[k]!;
        const idx1 = i + j;
        const idx2 = idx1 + half;
        const tRe = wr * re[idx2]! - wi * im[idx2]!;
        const tIm = wr * im[idx2]! + wi * re[idx2]!;
        re[idx2] = re[idx1]! - tRe;
        im[idx2] = im[idx1]! - tIm;
        re[idx1] = re[idx1]! + tRe;
        im[idx1] = im[idx1]! + tIm;
      }
    }
  }

  const bins = (n >> 1) + 1;
  const mag = new Float32Array(bins);
  for (let k = 0; k < bins; k++) {
    mag[k] = Math.hypot(re[k]!, im[k]!);
  }
  return mag;
}

/**
 * Compute full real-FFT complex output (re, im) for length n (power of 2) for fast autocorrelation.
 */
export function fftRealComplex(input: Float32Array, n: number): { re: Float32Array; im: Float32Array } {
  const rev = getBitReversal(n);
  const { cos, sin } = getTwiddles(n);
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  const len = Math.min(input.length, n);
  for (let i = 0; i < len; i++) {
    re[rev[i]!] = input[i]!;
  }
  for (let size = 2; size <= n; size <<= 1) {
    const half = size >> 1;
    const step = n / size;
    for (let i = 0; i < n; i += size) {
      for (let j = 0; j < half; j++) {
        const k = j * step;
        const wr = cos[k]!;
        const wi = sin[k]!;
        const idx1 = i + j;
        const idx2 = idx1 + half;
        const tRe = wr * re[idx2]! - wi * im[idx2]!;
        const tIm = wr * im[idx2]! + wi * re[idx2]!;
        re[idx2] = re[idx1]! - tRe;
        im[idx2] = im[idx1]! - tIm;
        re[idx1] = re[idx1]! + tRe;
        im[idx1] = im[idx1]! + tIm;
      }
    }
  }
  return { re, im };
}
