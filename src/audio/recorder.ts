import { computeRms, detectBestMimeType, encodeWavBlob, normalizeToMono16k, TARGET_SAMPLE_RATE } from './dsp';

export interface RecordedClip {
  samples: Float32Array;
  sampleRate: number;
  blob: Blob;
  mimeType: string;
  durationSec: number;
}

export class MicrophoneRecorder {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private processorNode: ScriptProcessorNode | null = null;
  private mediaRecorder: MediaRecorder | null = null;
  private encodedChunks: Blob[] = [];
  private pcmChunks: Float32Array[] = [];
  private nativeSampleRate = 48000;
  private mimeType = 'audio/wav';
  private isRecording = false;
  private onLevelCb?: (rms: number, waveformBars: number[]) => void;

  async start(onLevel?: (rms: number, waveformBars: number[]) => void): Promise<void> {
    if (this.isRecording) return;
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      throw new Error('Microphone capture is not supported in this browser context.');
    }

    this.onLevelCb = onLevel;
    this.pcmChunks = [];
    this.encodedChunks = [];

    // Preserve feline high-frequency vocal harmonics; avoid aggressive browser filters where possible
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.audioCtx = new AudioCtx();
    if (this.audioCtx.state === 'suspended') {
      await this.audioCtx.resume();
    }
    this.nativeSampleRate = this.audioCtx.sampleRate;
    this.sourceNode = this.audioCtx.createMediaStreamSource(this.stream);

    // Universal PCM tap (works reliably across iOS Safari, Chrome, Desktop, and PWAs)
    this.processorNode = this.audioCtx.createScriptProcessor(4096, 1, 1);
    this.processorNode.onaudioprocess = (ev) => {
      if (!this.isRecording) return;
      const ch = ev.inputBuffer.getChannelData(0);
      const copy = new Float32Array(ch.length);
      copy.set(ch);
      this.pcmChunks.push(copy);

      if (this.onLevelCb) {
        const rms = computeRms(copy);
        const bars = 24;
        const step = Math.max(1, Math.floor(copy.length / bars));
        const preview: number[] = [];
        for (let b = 0; b < bars; b++) {
          let peak = 0;
          for (let j = 0; j < step && b * step + j < copy.length; j++) {
            peak = Math.max(peak, Math.abs(copy[b * step + j]!));
          }
          preview.push(peak);
        }
        this.onLevelCb(rms, preview);
      }
    };

    // Route through zero-gain sink to keep ScriptProcessor active without speaker feedback
    const silentGain = this.audioCtx.createGain();
    silentGain.gain.value = 0;
    this.sourceNode.connect(this.processorNode);
    this.processorNode.connect(silentGain);
    silentGain.connect(this.audioCtx.destination);

    // Also attach native MediaRecorder when supported (e.g., audio/mp4 on iOS 14.3+)
    this.mimeType = detectBestMimeType();
    if (typeof MediaRecorder !== 'undefined' && this.mimeType !== 'audio/wav') {
      try {
        this.mediaRecorder = new MediaRecorder(this.stream, { mimeType: this.mimeType });
        this.mediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) this.encodedChunks.push(e.data);
        };
        this.mediaRecorder.start(250);
      } catch {
        this.mediaRecorder = null;
        this.mimeType = 'audio/wav';
      }
    }

    this.isRecording = true;
  }

  /**
   * Snapshot accumulated audio so far (used for foreground Live Listening windows) without stopping stream.
   */
  drainLatestWindow(maxSeconds = 2.4): { samples16k: Float32Array; rms: number } | null {
    if (!this.isRecording || this.pcmChunks.length === 0) return null;
    const neededSamples = Math.floor(this.nativeSampleRate * maxSeconds);
    const total = this.pcmChunks.reduce((a, c) => a + c.length, 0);
    if (total < this.nativeSampleRate * 0.9) return null;

    const merged = new Float32Array(total);
    let off = 0;
    for (const c of this.pcmChunks) {
      merged.set(c, off);
      off += c.length;
    }
    const tail = total > neededSamples ? merged.subarray(total - neededSamples) : merged;
    const samples16k = normalizeToMono16k([tail], this.nativeSampleRate);
    // Trim buffer to rolling window so memory never grows unbounded during long live listening
    const keepCount = Math.ceil((this.nativeSampleRate * 1.2) / 4096);
    if (this.pcmChunks.length > keepCount) {
      this.pcmChunks = this.pcmChunks.slice(-keepCount);
    }
    return { samples16k, rms: computeRms(samples16k) };
  }

  async stop(): Promise<RecordedClip | null> {
    if (!this.isRecording) return null;
    this.isRecording = false;

    if (this.mediaRecorder && this.mediaRecorder.state !== 'inactive') {
      await new Promise<void>((resolve) => {
        const mr = this.mediaRecorder!;
        mr.onstop = () => resolve();
        try {
          mr.stop();
        } catch {
          resolve();
        }
      });
    }

    const totalLen = this.pcmChunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const chunk of this.pcmChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    const nativeRate = this.nativeSampleRate;
    this.cleanupNodes();

    if (merged.length === 0) return null;

    const mono16k = normalizeToMono16k([merged], nativeRate);
    const wavBlob = encodeWavBlob(mono16k, TARGET_SAMPLE_RATE);

    return {
      samples: mono16k,
      sampleRate: TARGET_SAMPLE_RATE,
      blob: wavBlob,
      mimeType: 'audio/wav',
      durationSec: mono16k.length / TARGET_SAMPLE_RATE,
    };
  }

  abort(): void {
    this.isRecording = false;
    this.cleanupNodes();
  }

  private cleanupNodes(): void {
    try {
      this.processorNode?.disconnect();
      this.sourceNode?.disconnect();
      if (this.audioCtx && this.audioCtx.state !== 'closed') {
        void this.audioCtx.close();
      }
      this.stream?.getTracks().forEach((t) => t.stop());
    } catch {
      // ignore cleanup errors
    }
    this.processorNode = null;
    this.sourceNode = null;
    this.audioCtx = null;
    this.stream = null;
    this.mediaRecorder = null;
  }
}
