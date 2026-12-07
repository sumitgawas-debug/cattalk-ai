import type { AcousticFeatures, SignalQuality } from '../types/domain';
import { fftRealComplex, rfftMagnitude } from './fft';

export const TARGET_SAMPLE_RATE = 16000;
const FRAME_LEN = 400; // 25 ms at 16 kHz
const HOP_LEN = 160;   // 10 ms at 16 kHz
const FFT_LEN = 512;
const NUM_BINS = FFT_LEN / 2 + 1; // 257
const MEL_BANDS = 64;
const LOG_OFFSET = 0.001;
const PATCH_FRAMES = 96;
const PATCH_HOP = 48;

const PERIODIC_HANN_400 = (() => {
  const w = new Float32Array(FRAME_LEN);
  for (let i = 0; i < FRAME_LEN; i++) {
    w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FRAME_LEN);
  }
  return w;
})();

const FREQ_AXIS_257 = (() => {
  const f = new Float32Array(NUM_BINS);
  for (let i = 0; i < NUM_BINS; i++) {
    f[i] = (i * TARGET_SAMPLE_RATE) / FFT_LEN;
  }
  return f;
})();

/**
 * Downmix multi-channel AudioBuffer or raw arrays to mono and linearly resample to 16 kHz.
 * Preserves feline fundamental and harmonic energy up to 8 kHz Nyquist.
 */
export function normalizeToMono16k(
  channels: Float32Array[],
  sourceSampleRate: number
): Float32Array {
  if (channels.length === 0 || channels[0]!.length === 0) {
    return new Float32Array(0);
  }
  const len = channels[0]!.length;
  const mono = new Float32Array(len);
  const invC = 1 / channels.length;
  for (let i = 0; i < len; i++) {
    let sum = 0;
    for (let c = 0; c < channels.length; c++) {
      sum += channels[c]![i] ?? 0;
    }
    mono[i] = sum * invC;
  }

  // Remove DC bias
  let dc = 0;
  for (let i = 0; i < len; i++) dc += mono[i]!;
  dc /= len;
  for (let i = 0; i < len; i++) mono[i] = mono[i]! - dc;

  if (sourceSampleRate === TARGET_SAMPLE_RATE) {
    return mono;
  }

  const ratio = sourceSampleRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.floor(len / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const srcIdx = i * ratio;
    const lo = Math.floor(srcIdx);
    const hi = Math.min(len - 1, lo + 1);
    const frac = srcIdx - lo;
    out[i] = mono[lo]! * (1 - frac) + mono[hi]! * frac;
  }
  return out;
}

/**
 * Build YAMNet-compatible HTK-Mel filterbank matrix [257, 64] if external matrix JSON isn't supplied.
 * Matches tf.signal.linear_to_mel_weight_matrix(64, 257, 16000, 125, 7500).
 */
export function buildDefaultMelMatrix(): Float32Array {
  const hzToMel = (hz: number) => 1127.0 * Math.log(1.0 + hz / 700.0);
  const lowMel = hzToMel(125.0);
  const highMel = hzToMel(7500.0);
  const bandEdgesMel = new Float32Array(MEL_BANDS + 2);
  for (let i = 0; i < MEL_BANDS + 2; i++) {
    bandEdgesMel[i] = lowMel + ((highMel - lowMel) * i) / (MEL_BANDS + 1);
  }
  const mat = new Float32Array(NUM_BINS * MEL_BANDS);
  for (let k = 1; k < NUM_BINS; k++) {
    const binMel = hzToMel(FREQ_AXIS_257[k]!);
    for (let b = 0; b < MEL_BANDS; b++) {
      const lo = bandEdgesMel[b]!;
      const center = bandEdgesMel[b + 1]!;
      const hi = bandEdgesMel[b + 2]!;
      const up = (binMel - lo) / (center - lo);
      const down = (hi - binMel) / (hi - center);
      mat[k * MEL_BANDS + b] = Math.max(0, Math.min(up, down));
    }
  }
  return mat;
}

export interface SegmentedEvent {
  startSec: number;
  endSec: number;
  startSample: number;
  endSample: number;
  peakRms: number;
}

/**
 * Segment individual acoustic vocalization events using adaptive noise-floor hysteresis.
 */
export function segmentVocalEvents(
  y16k: Float32Array,
  sr = TARGET_SAMPLE_RATE
): {
  events: SegmentedEvent[];
  noiseFloorRms: number;
  snrDb: number;
  interVocalIntervalSec: number | null;
  repetitionRateHz: number;
} {
  const hop = 320; // 20 ms
  const win = 640; // 40 ms
  if (y16k.length < win) {
    const rms = computeRms(y16k);
    return {
      events: rms > 0.004 ? [{ startSec: 0, endSec: y16k.length / sr, startSample: 0, endSample: y16k.length, peakRms: rms }] : [],
      noiseFloorRms: Math.max(1e-5, rms * 0.5),
      snrDb: rms > 0.004 ? 12 : 0,
      interVocalIntervalSec: null,
      repetitionRateHz: 0,
    };
  }

  const frameRms: number[] = [];
  for (let s = 0; s + win <= y16k.length; s += hop) {
    let ss = 0;
    for (let i = 0; i < win; i++) {
      const v = y16k[s + i]!;
      ss += v * v;
    }
    frameRms.push(Math.sqrt(ss / win));
  }

  const sorted = [...frameRms].sort((a, b) => a - b);
  const p10 = sorted[Math.floor(sorted.length * 0.1)] ?? 1e-5;
  const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? p10;
  // For continuous steady vocalizations (e.g., continuous purring) where p10 ~= p95 above room floor,
  // avoid treating steady vocal signal itself as noise floor.
  const isSteadySignal = p95 > 0.02 && p95 / Math.max(p10, 1e-6) < 2.0;
  const noiseFloor = isSteadySignal ? Math.min(p10 * 0.12, 0.006) : Math.max(1e-5, p10);
  const snrDb = 20 * Math.log10(Math.max(p95, 1e-6) / noiseFloor);

  const highThresh = Math.max(noiseFloor * 2.6, 0.0045);
  const lowThresh = Math.max(noiseFloor * 1.6, 0.0028);

  const rawEvents: SegmentedEvent[] = [];
  let inEvent = false;
  let startFrame = 0;
  let peakRms = 0;
  let silenceCount = 0;
  const maxHangoverFrames = 8; // 160 ms merge bridge

  for (let f = 0; f < frameRms.length; f++) {
    const val = frameRms[f]!;
    if (!inEvent) {
      if (val >= highThresh) {
        inEvent = true;
        startFrame = Math.max(0, f - 2);
        peakRms = val;
        silenceCount = 0;
      }
    } else {
      peakRms = Math.max(peakRms, val);
      if (val < lowThresh) {
        silenceCount++;
        if (silenceCount >= maxHangoverFrames) {
          const endFrame = f - silenceCount + 2;
          const startSample = Math.max(0, startFrame * hop);
          const endSample = Math.min(y16k.length, endFrame * hop + win);
          if (endSample - startSample >= sr * 0.14) {
            rawEvents.push({
              startSec: startSample / sr,
              endSec: endSample / sr,
              startSample,
              endSample,
              peakRms,
            });
          }
          inEvent = false;
          silenceCount = 0;
        }
      } else {
        silenceCount = 0;
      }
    }
  }
  if (inEvent) {
    const startSample = Math.max(0, startFrame * hop);
    const endSample = y16k.length;
    if (endSample - startSample >= sr * 0.14) {
      rawEvents.push({
        startSec: startSample / sr,
        endSec: endSample / sr,
        startSample,
        endSample,
        peakRms,
      });
    }
  }

  let interVocalIntervalSec: number | null = null;
  if (rawEvents.length >= 2) {
    const gaps: number[] = [];
    for (let i = 1; i < rawEvents.length; i++) {
      gaps.push(Math.max(0, rawEvents[i]!.startSec - rawEvents[i - 1]!.endSec));
    }
    interVocalIntervalSec = gaps.reduce((a, b) => a + b, 0) / gaps.length;
  }
  const dur = y16k.length / sr;
  const repetitionRateHz = dur > 0 ? rawEvents.length / dur : 0;

  return {
    events: rawEvents,
    noiseFloorRms: noiseFloor,
    snrDb: Number.isFinite(snrDb) ? snrDb : 0,
    interVocalIntervalSec,
    repetitionRateHz,
  };
}

export function computeRms(y: Float32Array): number {
  if (y.length === 0) return 0;
  let ss = 0;
  for (let i = 0; i < y.length; i++) {
    const v = y[i]!;
    ss += v * v;
  }
  return Math.sqrt(ss / y.length);
}

/**
 * Pad waveform cleanly to match YAMNet pad_waveform() so at least 1 patch [96, 64] is emitted.
 */
export function padWaveformForYamnet(y: Float32Array): Float32Array {
  const minSamples = Math.round((0.96 + 0.025 - 0.01) * TARGET_SAMPLE_RATE); // 15600
  const hopSamples = Math.round(0.48 * TARGET_SAMPLE_RATE); // 7680
  const numSamples = Math.max(y.length, minSamples);
  const afterFirst = numSamples - minSamples;
  const numHops = Math.ceil(afterFirst / hopSamples);
  const paddedLen = minSamples + numHops * hopSamples;
  if (paddedLen === y.length) return y;
  const out = new Float32Array(paddedLen);
  out.set(y);
  return out;
}

/**
 * Compute YAMNet Log-Mel Spectrogram and [numPatches, 96, 64] flattened patch tensor.
 */
export function computeYamnetPatches(
  y16k: Float32Array,
  melMatrix257x64: Float32Array
): {
  patches: Float32Array;
  numPatches: number;
  logMelFrames: number[][];
} {
  const padded = padWaveformForYamnet(y16k);
  const nFrames = 1 + Math.floor((padded.length - FRAME_LEN) / HOP_LEN);
  const logMelFlat = new Float32Array(nFrames * MEL_BANDS);
  const logMelFrames: number[][] = [];
  const winBuf = new Float32Array(FRAME_LEN);

  for (let t = 0; t < nFrames; t++) {
    const s = t * HOP_LEN;
    for (let i = 0; i < FRAME_LEN; i++) {
      winBuf[i] = padded[s + i]! * PERIODIC_HANN_400[i]!;
    }
    const mag = rfftMagnitude(winBuf, FFT_LEN);
    const frameRow: number[] = new Array(MEL_BANDS);
    const rowOff = t * MEL_BANDS;
    for (let b = 0; b < MEL_BANDS; b++) {
      let acc = 0;
      for (let k = 0; k < NUM_BINS; k++) {
        acc += mag[k]! * melMatrix257x64[k * MEL_BANDS + b]!;
      }
      const lm = Math.log(acc + LOG_OFFSET);
      logMelFlat[rowOff + b] = lm;
      frameRow[b] = lm;
    }
    logMelFrames.push(frameRow);
  }

  const numPatches = Math.max(1, 1 + Math.floor((nFrames - PATCH_FRAMES) / PATCH_HOP));
  const patches = new Float32Array(numPatches * PATCH_FRAMES * MEL_BANDS);
  for (let p = 0; p < numPatches; p++) {
    const startFrame = p * PATCH_HOP;
    const srcOff = startFrame * MEL_BANDS;
    const dstOff = p * PATCH_FRAMES * MEL_BANDS;
    patches.set(logMelFlat.subarray(srcOff, srcOff + PATCH_FRAMES * MEL_BANDS), dstOff);
  }

  return { patches, numPatches, logMelFrames };
}

/**
 * Compute exact 46-dim Canonical Shared DSP vector matching ml/scripts/shared_dsp.py
 * plus UI visualization metrics (pitch contour, waveform, spectrogram).
 */
export function analyzeAcoustics(
  y16k: Float32Array,
  melMatrix257x64?: Float32Array
): {
  dspVector46: Float32Array;
  features: AcousticFeatures;
  signalQuality: SignalQuality;
  patches: Float32Array;
  numPatches: number;
} {
  let y = y16k;
  if (y.length < FRAME_LEN) {
    const padded = new Float32Array(FRAME_LEN);
    padded.set(y);
    y = padded;
  }

  // Zero-mean copy
  let mean = 0;
  for (let i = 0; i < y.length; i++) mean += y[i]!;
  mean /= y.length;
  const yc = new Float32Array(y.length);
  let clipCount = 0;
  let peakAbs = 0;
  for (let i = 0; i < y.length; i++) {
    const v = y[i]! - mean;
    yc[i] = v;
    const av = Math.abs(v);
    if (av > 0.98) clipCount++;
    if (av > peakAbs) peakAbs = av;
  }

  const dur = yc.length / TARGET_SAMPLE_RATE;
  const nFrames = 1 + Math.max(0, Math.floor((yc.length - FRAME_LEN) / HOP_LEN));
  const rmsArr = new Float32Array(nFrames);
  const zcrArr = new Float32Array(nFrames);
  const centArr = new Float32Array(nFrames);
  const bwArr = new Float32Array(nFrames);
  const rollArr = new Float32Array(nFrames);
  const flatArr = new Float32Array(nFrames);

  const nBands = 32;
  const bandEdges = new Int32Array(nBands + 1);
  for (let b = 0; b <= nBands; b++) {
    bandEdges[b] = Math.floor((b * (NUM_BINS - 1)) / nBands);
  }
  const mfccSum = new Float32Array(12);
  const mfccSqSum = new Float32Array(12);
  const winBuf = new Float32Array(FRAME_LEN);

  for (let i = 0; i < nFrames; i++) {
    const s = i * HOP_LEN;
    let ss = 0;
    let zc = 0;
    for (let j = 0; j < FRAME_LEN; j++) {
      const sample = yc[s + j]!;
      ss += sample * sample;
      if (j > 0 && yc[s + j - 1]! * sample < 0) zc++;
      winBuf[j] = sample * PERIODIC_HANN_400[j]!;
    }
    rmsArr[i] = Math.sqrt(ss / FRAME_LEN + 1e-12);
    zcrArr[i] = zc / (FRAME_LEN - 1);

    const mag = rfftMagnitude(winBuf, FFT_LEN);
    let magSum = 1e-8;
    let weightedFreq = 0;
    let logPowerSum = 0;
    let powerSum = 0;

    for (let k = 0; k < NUM_BINS; k++) {
      const m = mag[k]!;
      const f = FREQ_AXIS_257[k]!;
      magSum += m;
      weightedFreq += f * m;
      const p = m * m + 1e-12;
      logPowerSum += Math.log(p);
      powerSum += p;
    }

    const cent = weightedFreq / magSum;
    centArr[i] = cent;

    let varSum = 0;
    let cum = 0;
    const target85 = 0.85 * magSum;
    let rollFreq = FREQ_AXIS_257[NUM_BINS - 1]!;
    let found85 = false;
    for (let k = 0; k < NUM_BINS; k++) {
      const m = mag[k]!;
      const f = FREQ_AXIS_257[k]!;
      const diff = f - cent;
      varSum += diff * diff * m;
      cum += m;
      if (!found85 && cum >= target85) {
        rollFreq = f;
        found85 = true;
      }
    }
    bwArr[i] = Math.sqrt(varSum / magSum);
    rollArr[i] = rollFreq;
    flatArr[i] = Math.exp(logPowerSum / NUM_BINS) / (powerSum / NUM_BINS);

    const bandLog = new Float32Array(nBands);
    for (let b = 0; b < nBands; b++) {
      const a = bandEdges[b]!;
      const c = Math.max(a + 1, bandEdges[b + 1]!);
      let e = 0;
      for (let k = a; k < c; k++) {
        e += mag[k]! * mag[k]!;
      }
      bandLog[b] = Math.log(e / (c - a) + 1e-6);
    }

    for (let mIdx = 0; mIdx < 12; mIdx++) {
      let cVal = 0;
      for (let b = 0; b < nBands; b++) {
        cVal += bandLog[b]! * Math.cos((Math.PI / nBands) * (b + 0.5) * mIdx);
      }
      mfccSum[mIdx]! += cVal;
      mfccSqSum[mIdx]! += cVal * cVal;
    }
  }

  const stat = (arr: Float32Array): [number, number] => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i]!;
    const mu = s / Math.max(1, arr.length);
    let vs = 0;
    for (let i = 0; i < arr.length; i++) {
      const d = arr[i]! - mu;
      vs += d * d;
    }
    return [mu, Math.sqrt(vs / Math.max(1, arr.length))];
  };

  const [rmsMean, rmsStd] = stat(rmsArr);
  let rmsMax = 0;
  for (let i = 0; i < rmsArr.length; i++) if (rmsArr[i]! > rmsMax) rmsMax = rmsArr[i]!;
  const [zcrMean, zcrStd] = stat(zcrArr);
  const [centMean, centStd] = stat(centArr);
  const [bwMean, bwStd] = stat(bwArr);
  const [rollMean, rollStd] = stat(rollArr);
  const [flatMean, flatStd] = stat(flatArr);

  // YIN-style autocorrelation F0 estimation matching shared_dsp.py
  const f0Vals: number[] = [];
  const harmRatios: number[] = [];
  const f0FrameLen = 1024;
  const f0Hop = 320;
  const minLag = Math.floor(TARGET_SAMPLE_RATE / 1400);
  const maxLag = Math.floor(TARGET_SAMPLE_RATE / 85);
  const rmsThresh = Math.max(rmsMean * 0.35, 0.003);
  const totalF0Frames = Math.max(1, Math.floor((yc.length - f0FrameLen) / f0Hop) + 1);

  for (let s = 0; s + f0FrameLen <= yc.length; s += f0Hop) {
    let segSs = 0;
    let segSum = 0;
    for (let i = 0; i < f0FrameLen; i++) {
      const v = yc[s + i]!;
      segSum += v;
      segSs += v * v;
    }
    const segRms = Math.sqrt(segSs / f0FrameLen);
    if (segRms < rmsThresh) continue;
    const segMean = segSum / f0FrameLen;

    let energy0 = 0;
    for (let i = 0; i < f0FrameLen; i++) {
      const v = yc[s + i]! - segMean;
      energy0 += v * v;
    }
    if (energy0 <= 1e-9) continue;

    let bestLag = -1;
    let bestVal = -Infinity;
    for (let lag = minLag; lag < maxLag; lag++) {
      let ac = 0;
      for (let i = 0; i < f0FrameLen - lag; i++) {
        ac += (yc[s + i]! - segMean) * (yc[s + i + lag]! - segMean);
      }
      const norm = ac / energy0;
      if (norm > bestVal) {
        bestVal = norm;
        bestLag = lag;
      }
    }
    if (bestLag > 0) {
      harmRatios.push(Math.max(0, bestVal));
      if (bestVal > 0.35) {
        f0Vals.push(TARGET_SAMPLE_RATE / bestLag);
      }
    }
  }

  let f0Mean = 0,
    f0Std = 0,
    f0Min = 0,
    f0Max = 0,
    f0Slope = 0,
    voicedFrac = 0;
  if (f0Vals.length >= 2) {
    f0Mean = f0Vals.reduce((a, b) => a + b, 0) / f0Vals.length;
    f0Min = Math.min(...f0Vals);
    f0Max = Math.max(...f0Vals);
    let vs = 0;
    let num = 0;
    let den = 0;
    const xm = (f0Vals.length - 1) / 2;
    for (let i = 0; i < f0Vals.length; i++) {
      const df = f0Vals[i]! - f0Mean;
      vs += df * df;
      num += (i - xm) * df;
      den += (i - xm) * (i - xm);
    }
    f0Std = Math.sqrt(vs / f0Vals.length);
    f0Slope = num / (den + 1e-8);
    voicedFrac = f0Vals.length / totalF0Frames;
  }

  const hnrMean = harmRatios.length ? harmRatios.reduce((a, b) => a + b, 0) / harmRatios.length : 0;

  // 20-55 Hz Purr envelope modulation ratio
  const step = 16;
  const nDs = Math.floor(yc.length / step);
  let purrRatio = 0;
  if (nDs >= 64) {
    const envDs = new Float32Array(nDs);
    let envMean = 0;
    for (let i = 0; i < nDs; i++) {
      let acc = 0;
      for (let j = 0; j < step; j++) acc += Math.abs(yc[i * step + j]!);
      const val = acc / step;
      envDs[i] = val;
      envMean += val;
    }
    envMean /= nDs;
    for (let i = 0; i < nDs; i++) envDs[i] = envDs[i]! - envMean;

    let fftN = 64;
    while (fftN < nDs) fftN <<= 1;
    const { re, im } = fftRealComplex(envDs, fftN);
    const fsEnv = TARGET_SAMPLE_RATE / step; // 1000 Hz
    let purrE = 0;
    let totE = 1e-8;
    for (let k = 0; k <= fftN >> 1; k++) {
      const f = (k * fsEnv) / fftN;
      const e = re[k]! * re[k]! + im[k]! * im[k]!;
      if (f >= 20 && f <= 55) purrE += e;
      if (f >= 5 && f <= 120) totE += e;
    }
    purrRatio = purrE / totE;
  }

  const mfccMean = new Array<number>(12);
  const mfccStd = new Array<number>(12);
  for (let mIdx = 0; mIdx < 12; mIdx++) {
    const mu = mfccSum[mIdx]! / Math.max(1, nFrames);
    const vr = Math.max(0, mfccSqSum[mIdx]! / Math.max(1, nFrames) - mu * mu);
    mfccMean[mIdx] = mu;
    mfccStd[mIdx] = Math.sqrt(vr);
  }

  const dspVector46 = new Float32Array(46);
  const head = [
    dur,
    rmsMean,
    rmsStd,
    rmsMax,
    zcrMean,
    zcrStd,
    centMean,
    centStd,
    bwMean,
    bwStd,
    rollMean,
    rollStd,
    flatMean,
    flatStd,
    f0Mean,
    f0Std,
    f0Min,
    f0Max,
    f0Slope,
    voicedFrac,
    hnrMean,
    purrRatio,
  ];
  for (let i = 0; i < 22; i++) dspVector46[i] = head[i]!;
  for (let i = 0; i < 12; i++) {
    dspVector46[22 + i] = mfccMean[i]!;
    dspVector46[34 + i] = mfccStd[i]!;
  }

  const seg = segmentVocalEvents(yc, TARGET_SAMPLE_RATE);
  const melMat = melMatrix257x64 ?? buildDefaultMelMatrix();
  const { patches, numPatches, logMelFrames } = computeYamnetPatches(yc, melMat);

  // Downsampled waveform & spectrogram previews for UI inspection
  const waveBars = 64;
  const waveformPreview: number[] = [];
  const barSize = Math.max(1, Math.floor(yc.length / waveBars));
  for (let b = 0; b < waveBars; b++) {
    let peak = 0;
    const s = b * barSize;
    for (let j = 0; j < barSize && s + j < yc.length; j++) {
      peak = Math.max(peak, Math.abs(yc[s + j]!));
    }
    waveformPreview.push(Number(peak.toFixed(4)));
  }

  const specCols = Math.min(48, logMelFrames.length);
  const specStep = Math.max(1, Math.floor(logMelFrames.length / specCols));
  const spectrogramPreview: number[][] = [];
  for (let c = 0; c < specCols; c++) {
    const frame = logMelFrames[c * specStep]!;
    // Compress 64 bands -> 32 visual bands
    const col: number[] = [];
    for (let b = 0; b < 64; b += 2) {
      col.push(Number((((frame[b]! + frame[b + 1]!) * 0.5 + 7) / 9).toFixed(3)));
    }
    spectrogramPreview.push(col);
  }

  // Prosodic contour summary
  let prosodicContourLabel: AcousticFeatures['prosodicContourLabel'] = 'unvoiced';
  if (f0Vals.length >= 2) {
    if (f0Slope > 4.0) prosodicContourLabel = 'rising';
    else if (f0Slope < -4.0) prosodicContourLabel = 'falling';
    else if (f0Std > 35) prosodicContourLabel = 'modulated';
    else prosodicContourLabel = 'flat';
  }

  const clippingRatio = clipCount / yc.length;
  const issues: string[] = [];
  if (dur < 0.35) issues.push('Very short recording (<0.35 s)');
  if (rmsMean < 0.0025) issues.push('Extremely quiet signal near noise floor');
  if (seg.snrDb < 6) issues.push('High background noise relative to signal (low SNR)');
  if (clippingRatio > 0.01) issues.push('Microphone clipping detected');

  const qualityTier: SignalQuality['qualityTier'] =
    clippingRatio > 0.05 || dur < 0.25 || rmsMean < 0.002 || seg.snrDb < 5
      ? 'poor'
      : issues.length === 0 && seg.snrDb >= 12
        ? 'good'
        : 'fair';

  return {
    dspVector46,
    patches,
    numPatches,
    features: {
      durationSec: Number(dur.toFixed(3)),
      rmsMean: Number(rmsMean.toFixed(5)),
      rmsPeak: Number(peakAbs.toFixed(4)),
      noiseFloorRms: Number(seg.noiseFloorRms.toFixed(5)),
      snrDb: Number(seg.snrDb.toFixed(1)),
      clippingRatio: Number(clippingRatio.toFixed(4)),
      f0MinHz: Number(f0Min.toFixed(1)),
      f0MeanHz: Number(f0Mean.toFixed(1)),
      f0MaxHz: Number(f0Max.toFixed(1)),
      f0SlopeHzPerSec: Number((f0Slope * 50).toFixed(1)),
      pitchContour: f0Vals.slice(0, 32).map((v) => Number(v.toFixed(1))),
      voicedFraction: Number(voicedFrac.toFixed(3)),
      spectralCentroidHz: Number(centMean.toFixed(1)),
      spectralBandwidthHz: Number(bwMean.toFixed(1)),
      spectralRolloffHz: Number(rollMean.toFixed(1)),
      spectralFlatness: Number(flatMean.toFixed(4)),
      zeroCrossingRate: Number(zcrMean.toFixed(4)),
      harmonicRatio: Number(hnrMean.toFixed(3)),
      purrModulationRatio: Number(purrRatio.toFixed(3)),
      mfccMean: mfccMean.map((v) => Number(v.toFixed(3))),
      eventCount: seg.events.length,
      interVocalIntervalSec: seg.interVocalIntervalSec !== null ? Number(seg.interVocalIntervalSec.toFixed(3)) : null,
      repetitionRateHz: Number(seg.repetitionRateHz.toFixed(2)),
      prosodicContourLabel,
      waveformPreview,
      spectrogramPreview,
    },
    signalQuality: {
      snrDb: Number(seg.snrDb.toFixed(1)),
      rms: Number(rmsMean.toFixed(5)),
      clippingRatio: Number(clippingRatio.toFixed(4)),
      qualityTier,
      issues,
    },
  };
}

/**
 * Encode 16 kHz mono float32 samples into a standard 16-bit PCM WAV Blob (universally supported on iOS Safari).
 */
export function encodeWavBlob(samples: Float32Array, sampleRate = TARGET_SAMPLE_RATE): Blob {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]!));
    view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Pure-JS RIFF/WAVE PCM decoder (supports 16-bit PCM & 32-bit IEEE float, mono/stereo)
 * so WAV files decode reliably even when AudioContext is restricted (e.g. headless WebKit).
 */
export function parseWavBuffer(
  buffer: ArrayBuffer
): { channels: Float32Array[]; sampleRate: number } | null {
  if (buffer.byteLength < 44) return null;
  const view = new DataView(buffer);
  const str4 = (off: number) =>
    String.fromCharCode(
      view.getUint8(off),
      view.getUint8(off + 1),
      view.getUint8(off + 2),
      view.getUint8(off + 3)
    );
  if (str4(0) !== 'RIFF' || str4(8) !== 'WAVE') return null;

  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = 16000;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.byteLength) {
    const id = str4(offset);
    const size = view.getUint32(offset + 4, true);
    const body = offset + 8;
    if (id === 'fmt ' && size >= 16 && body + 16 <= buffer.byteLength) {
      audioFormat = view.getUint16(body, true);
      numChannels = view.getUint16(body + 2, true);
      sampleRate = view.getUint32(body + 4, true);
      bitsPerSample = view.getUint16(body + 14, true);
    } else if (id === 'data') {
      dataOffset = body;
      dataSize = Math.min(size, buffer.byteLength - body);
      break;
    }
    offset = body + size + (size % 2);
  }

  if (dataOffset < 0 || numChannels < 1) return null;
  const bytesPerSample = bitsPerSample / 8;
  const frameSize = bytesPerSample * numChannels;
  const totalFrames = Math.floor(dataSize / frameSize);
  const channels = Array.from({ length: numChannels }, () => new Float32Array(totalFrames));

  for (let i = 0; i < totalFrames; i++) {
    for (let c = 0; c < numChannels; c++) {
      const pos = dataOffset + i * frameSize + c * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        channels[c]![i] = view.getFloat32(pos, true);
      } else if (audioFormat === 1 && bitsPerSample === 16) {
        channels[c]![i] = view.getInt16(pos, true) / 32768;
      } else {
        return null;
      }
    }
  }
  return { channels, sampleRate };
}

export function detectBestMimeType(): string {
  if (typeof MediaRecorder === 'undefined') return 'audio/wav';
  const candidates = ['audio/mp4', 'audio/aac', 'audio/webm;codecs=opus', 'audio/webm'];
  for (const mime of candidates) {
    if (typeof MediaRecorder.isTypeSupported === 'function' && MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return 'audio/wav';
}
