import { describe, expect, it } from 'vitest';
import {
  analyzeAcoustics,
  buildDefaultMelMatrix,
  computeYamnetPatches,
  encodeWavBlob,
  normalizeToMono16k,
  segmentVocalEvents,
} from './dsp';

function makeSine(freqHz: number, durSec: number, sr = 16000, amp = 0.25): Float32Array {
  const n = Math.floor(durSec * sr);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = amp * Math.sin((2 * Math.PI * freqHz * i) / sr);
  }
  return out;
}

describe('Bioacoustic DSP Engine', () => {
  it('downmixes stereo 48kHz audio to 16kHz mono without NaNs', () => {
    const sr = 48000;
    const n = sr * 1;
    const ch0 = new Float32Array(n).fill(0.2);
    const ch1 = new Float32Array(n).fill(-0.1);
    const mono = normalizeToMono16k([ch0, ch1], sr);
    expect(mono.length).toBe(16000);
    expect(mono.every((v) => Number.isFinite(v))).toBe(true);
  });

  it('segments multiple consecutive vocalizations and computes inter-vocalization interval', () => {
    const sr = 16000;
    const signal = new Float32Array(sr * 3); // 3 seconds
    // Burst 1: 0.2s..0.6s (520 Hz)
    for (let i = Math.floor(0.2 * sr); i < Math.floor(0.6 * sr); i++) {
      signal[i] = 0.3 * Math.sin((2 * Math.PI * 520 * i) / sr);
    }
    // Burst 2: 1.2s..1.7s (560 Hz)
    for (let i = Math.floor(1.2 * sr); i < Math.floor(1.7 * sr); i++) {
      signal[i] = 0.3 * Math.sin((2 * Math.PI * 560 * i) / sr);
    }
    // Burst 3: 2.3s..2.8s (580 Hz)
    for (let i = Math.floor(2.3 * sr); i < Math.floor(2.8 * sr); i++) {
      signal[i] = 0.3 * Math.sin((2 * Math.PI * 580 * i) / sr);
    }

    const seg = segmentVocalEvents(signal, sr);
    expect(seg.events.length).toBe(3);
    expect(seg.interVocalIntervalSec).not.toBeNull();
    expect(seg.interVocalIntervalSec!).toBeGreaterThan(0.3);
    expect(seg.repetitionRateHz).toBeCloseTo(1.0, 1);
  });

  it('estimates F0 near target pitch and detects poor clipped/noisy recordings', () => {
    const cleanTone = makeSine(440, 1.2, 16000, 0.25);
    const melMat = buildDefaultMelMatrix();
    const res = analyzeAcoustics(cleanTone, melMat);

    expect(res.dspVector46.length).toBe(46);
    expect(res.features.f0MeanHz).toBeGreaterThan(410);
    expect(res.features.f0MeanHz).toBeLessThan(470);
    expect(res.signalQuality.qualityTier).toBe('good');

    // Heavy clipping + ultra-low SNR noise
    const clipped = makeSine(440, 0.2, 16000, 1.5);
    const poorRes = analyzeAcoustics(clipped, melMat);
    expect(poorRes.signalQuality.qualityTier).toBe('poor');
    expect(poorRes.signalQuality.issues.length).toBeGreaterThan(0);
  });

  it('emits valid [N, 96, 64] YAMNet patches and valid WAV header', async () => {
    const melMat = buildDefaultMelMatrix();
    const sig = makeSine(500, 1.5, 16000, 0.2);
    const { patches, numPatches } = computeYamnetPatches(sig, melMat);
    expect(numPatches).toBeGreaterThanOrEqual(2);
    expect(patches.length).toBe(numPatches * 96 * 64);

    const wav = encodeWavBlob(sig, 16000);
    expect(wav.type).toBe('audio/wav');
    expect(wav.size).toBe(44 + sig.length * 2);
  });
});
