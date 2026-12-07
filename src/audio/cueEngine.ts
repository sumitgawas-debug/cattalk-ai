import type { HumanIntentCategory } from '../types/domain';

export interface CueRecommendation {
  cueId: string;
  intentCategory: HumanIntentCategory;
  intentLabel: string;
  cueLabel: string;
  mode: 'natural_pd' | 'synthesized_approx';
  cueUrl?: string;
  synthPreset?: 'trill' | 'purr' | 'chirp' | 'greeting';
  bimodalGuidance: string;
  transparencyNote: string;
  recommendVoiceInstead: boolean;
}

const INTENT_RULES: Array<{
  category: HumanIntentCategory;
  label: string;
  keywords: RegExp;
  cueId: string;
  cueLabel: string;
  mode: 'natural_pd' | 'synthesized_approx';
  cueUrl?: string;
  synthPreset?: 'trill' | 'purr' | 'chirp' | 'greeting';
  bimodalGuidance: string;
}> = [
  {
    category: 'friendly_greeting',
    label: 'Friendly greeting',
    keywords: /\b(hello|hi there|hey|good morning|good evening|i'?m home|my baby|sweetheart|miss you)\b/i,
    cueId: 'cue-gentle-trill',
    cueLabel: 'Approximate social greeting trill (gentle rising contour)',
    mode: 'synthesized_approx',
    synthPreset: 'trill',
    bimodalGuidance:
      'Pair with a soft slow-blink sequence and relaxed open hand (de Mouzon & Leboucher, 2023; Humphrey et al., 2020).',
  },
  {
    category: 'reassurance',
    label: 'Reassurance & calm safety',
    keywords: /\b(okay|ok|safe|scared|afraid|calm|i am here|i'?m here|shh|gentle|night|sleep|rest|love you|comfort)\b/i,
    cueId: 'cue-pd-purr',
    cueLabel: 'Gentle purr comfort cue (Public Domain recording)',
    mode: 'natural_pd',
    cueUrl: '/cues/gentle-purr-pd.wav',
    synthPreset: 'purr',
    bimodalGuidance:
      'Keep your posture low, avoid looming or staring, and offer slow eye-narrowing blinks from a calm distance.',
  },
  {
    category: 'gentle_attention',
    label: 'Gentle attention invitation',
    keywords: /\b(come|here|sit|cuddle|lap|psps|look|over here)\b/i,
    cueId: 'cue-soft-greeting-cc0',
    cueLabel: 'Soft greeting call (CC0 natural sample)',
    mode: 'natural_pd',
    cueUrl: '/cues/soft-greeting-cc0.wav',
    synthPreset: 'greeting',
    bimodalGuidance:
      'Pat the cushion softly or extend a lowered finger at nose height while speaking softly in your familiar voice.',
  },
  {
    category: 'play_invitation',
    label: 'Play invitation',
    keywords: /\b(play|toy|wand|feather|chase|game|fun)\b/i,
    cueId: 'cue-play-chirp',
    cueLabel: 'Approximate light play-chirp cue',
    mode: 'synthesized_approx',
    synthPreset: 'chirp',
    bimodalGuidance:
      'Use a gentle floor-level wand toy (keeping movement low-impact for Scottish Fold joints) paired with enthusiastic soft speech.',
  },
  {
    category: 'positive_acknowledgment',
    label: 'Positive acknowledgment / meal check',
    keywords: /\b(good girl|good|yes|food|dinner|breakfast|treat|hungry|eat|snack|water)\b/i,
    cueId: 'cue-acknowledgment-trill',
    cueLabel: 'Approximate warm acknowledgment trill',
    mode: 'synthesized_approx',
    synthPreset: 'trill',
    bimodalGuidance:
      'Use your consistent everyday spoken phrase ("Dinner!" / "Good girl") paired with a gentle head nod or slow blink.',
  },
  {
    category: 'social_interaction',
    label: 'Social interaction',
    keywords: /\b(talk|chat|how are|what|story|friend|pretty|sweet)\b/i,
    cueId: 'cue-social-trill',
    cueLabel: 'Approximate conversational trill cue',
    mode: 'synthesized_approx',
    synthPreset: 'trill',
    bimodalGuidance:
      'Cats respond more calmly to combined visual and vocal cues than audio playback alone.',
  },
];

export function mapMessageToCue(message: string): CueRecommendation {
  const trimmed = message.trim();
  const isAbstractRequest = /\b(calendar|schedule|tax|email|spreadsheet|meeting|password|deadline|code|report|appointment)\b/i.test(
    trimmed
  );
  if (!isAbstractRequest) {
    for (const rule of INTENT_RULES) {
      if (rule.keywords.test(trimmed)) {
        return {
          cueId: rule.cueId,
          intentCategory: rule.category,
          intentLabel: rule.label,
          cueLabel: rule.cueLabel,
          mode: rule.mode,
          cueUrl: rule.cueUrl,
          synthPreset: rule.synthPreset,
          bimodalGuidance: rule.bimodalGuidance,
          transparencyNote:
            'Approximate interaction cue — not a scientifically verified translation of your exact sentence.',
          recommendVoiceInstead: false,
        };
      }
    }
  }

  return {
    cueId: 'cue-voice-recommended',
    intentCategory: 'unsupported_abstract',
    intentLabel: 'Abstract or command message',
    cueLabel: 'Familiar human voice + gesture recommended',
    mode: 'synthesized_approx',
    synthPreset: 'trill',
    bimodalGuidance:
      'No verified feline acoustic equivalent exists for abstract requests or commands. Speak softly in your own familiar voice alongside a consistent hand gesture or slow blink.',
    transparencyNote:
      'Cats recognize their owner’s voice prosody and learned routines better than artificial multi-word translations.',
    recommendVoiceInstead: true,
  };
}

/**
 * Playback Feedback-Loop Guard & Cooldown Manager:
 * Tracks when the app outputs sound so live listening / microphone capture never classifies
 * the app's own cue playback as a new independent cat vocalization.
 */
class PlaybackController {
  private ctx: AudioContext | null = null;
  private activeSource: AudioNode | null = null;
  private activeAudioEl: HTMLAudioElement | null = null;
  private lastPlaybackEndMs = 0;
  private playing = false;
  private cooldownMs = 4000;
  private defaultGain = 0.35; // Conservative initial output level

  isPlaybackActiveOrEchoWindow(now = Date.now()): boolean {
    return this.playing || now - this.lastPlaybackEndMs < 1500;
  }

  getCooldownRemainingMs(now = Date.now()): number {
    return Math.max(0, this.lastPlaybackEndMs + this.cooldownMs - now);
  }

  stop(): void {
    try {
      if (this.activeAudioEl) {
        this.activeAudioEl.pause();
        this.activeAudioEl.currentTime = 0;
        this.activeAudioEl = null;
      }
      if (this.activeSource && 'stop' in this.activeSource && typeof (this.activeSource as OscillatorNode).stop === 'function') {
        (this.activeSource as OscillatorNode).stop();
      }
    } catch {
      // ignore already-stopped nodes
    }
    if (this.playing) {
      this.playing = false;
      this.lastPlaybackEndMs = Date.now();
    }
  }

  async playCue(
    rec: CueRecommendation,
    options: { volume?: number; customBlob?: Blob } = {}
  ): Promise<{ started: boolean; reason?: string }> {
    const cooldown = this.getCooldownRemainingMs();
    if (cooldown > 0) {
      return {
        started: false,
        reason: `Cooling down (${Math.ceil(cooldown / 1000)}s) to avoid startling or over-stimulating her.`,
      };
    }

    this.stop();
    const vol = Math.max(0.05, Math.min(0.65, options.volume ?? this.defaultGain));
    this.playing = true;

    try {
      if (options.customBlob) {
        await this.playBlob(options.customBlob, vol);
        return { started: true };
      }

      if (rec.mode === 'natural_pd' && rec.cueUrl) {
        try {
          await this.playUrl(rec.cueUrl, vol);
          return { started: true };
        } catch {
          // Fallback to clean Web Audio acoustic cue if audio element fails
        }
      }

      await this.playSynthesizedCue(rec.synthPreset ?? 'trill', vol);
      return { started: true };
    } catch (err) {
      this.playing = false;
      this.lastPlaybackEndMs = Date.now();
      return {
        started: false,
        reason: err instanceof Error ? err.message : 'Audio playback unavailable on this device.',
      };
    }
  }

  private async playBlob(blob: Blob, volume: number): Promise<void> {
    const url = URL.createObjectURL(blob);
    try {
      await this.playUrl(url, volume);
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  private playUrl(url: string, volume: number): Promise<void> {
    return new Promise((resolve, reject) => {
      const audio = new Audio(url);
      audio.volume = volume;
      this.activeAudioEl = audio;
      audio.onended = () => {
        this.playing = false;
        this.lastPlaybackEndMs = Date.now();
        this.activeAudioEl = null;
        resolve();
      };
      audio.onerror = () => {
        this.playing = false;
        this.lastPlaybackEndMs = Date.now();
        this.activeAudioEl = null;
        reject(new Error('Failed to decode audio cue.'));
      };
      const p = audio.play();
      if (p && typeof p.catch === 'function') {
        p.catch((e) => {
          this.playing = false;
          this.lastPlaybackEndMs = Date.now();
          reject(e);
        });
      }
    });
  }

  private async playSynthesizedCue(
    preset: 'trill' | 'purr' | 'chirp' | 'greeting',
    volume: number
  ): Promise<void> {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) throw new Error('Web Audio API unavailable');
    if (!this.ctx || this.ctx.state === 'closed') {
      this.ctx = new AudioCtx();
    }
    if (this.ctx.state === 'suspended') {
      await this.ctx.resume();
    }

    const ctx = this.ctx;
    const now = ctx.currentTime;
    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.connect(ctx.destination);

    let duration = 0.65;
    if (preset === 'purr') {
      duration = 1.6;
      const osc = ctx.createOscillator();
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      const filter = ctx.createBiquadFilter();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(110, now);
      lfo.frequency.setValueAtTime(27, now); // ~27 Hz natural feline purr pulse rate
      lfoGain.gain.setValueAtTime(volume * 0.45, now);
      filter.type = 'lowpass';
      filter.frequency.setValueAtTime(360, now);

      lfo.connect(lfoGain);
      lfoGain.connect(master.gain);
      osc.connect(filter);
      filter.connect(master);

      master.gain.setValueAtTime(0.001, now);
      master.gain.linearRampToValueAtTime(volume * 0.55, now + 0.15);
      master.gain.linearRampToValueAtTime(volume * 0.5, now + duration - 0.2);
      master.gain.linearRampToValueAtTime(0.0001, now + duration);

      osc.start(now);
      lfo.start(now);
      osc.stop(now + duration);
      lfo.stop(now + duration);
      this.activeSource = osc;
    } else {
      // Gentle rising feline trill / greeting / chirp formant contour
      duration = preset === 'chirp' ? 0.34 : 0.62;
      const osc = ctx.createOscillator();
      const mod = ctx.createOscillator();
      const modGain = ctx.createGain();
      const filter = ctx.createBiquadFilter();

      osc.type = 'sine';
      const fStart = preset === 'chirp' ? 620 : 340;
      const fEnd = preset === 'chirp' ? 920 : 590;
      osc.frequency.setValueAtTime(fStart, now);
      osc.frequency.exponentialRampToValueAtTime(fEnd, now + duration * 0.8);

      mod.frequency.setValueAtTime(preset === 'trill' ? 28 : 16, now);
      modGain.gain.setValueAtTime(preset === 'trill' ? 28 : 10, now);
      mod.connect(modGain);
      modGain.connect(osc.frequency);

      filter.type = 'bandpass';
      filter.frequency.setValueAtTime(750, now);
      filter.Q.setValueAtTime(1.8, now);

      osc.connect(filter);
      filter.connect(master);

      master.gain.linearRampToValueAtTime(volume * 0.48, now + 0.08);
      master.gain.exponentialRampToValueAtTime(0.001, now + duration);

      osc.start(now);
      mod.start(now);
      osc.stop(now + duration);
      mod.stop(now + duration);
      this.activeSource = osc;
    }

    return new Promise((resolve) => {
      window.setTimeout(() => {
        this.playing = false;
        this.lastPlaybackEndMs = Date.now();
        this.activeSource = null;
        resolve();
      }, Math.ceil(duration * 1000) + 40);
    });
  }
}

export const playbackController = new PlaybackController();
