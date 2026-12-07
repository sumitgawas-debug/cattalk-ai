import React, { useEffect, useRef, useState } from 'react';
import {
  AlertOctagon,
  Eye,
  Mic,
  Pause,
  Play,
  Radio,
  Send,
  ShieldAlert,
  Square,
  Upload,
  VolumeX,
} from 'lucide-react';
import { mapMessageToCue, playbackController, type CueRecommendation } from '../audio/cueEngine';
import { getRecordingBlob } from '../audio/playbackHelpers';
import { normalizeToMono16k, parseWavBuffer } from '../audio/dsp';
import { MicrophoneRecorder } from '../audio/recorder';
import { ResultCard } from '../components/ResultCard';
import type {
  AudioRecordingRecord,
  BehavioralContext,
  CatProfile,
  FeedbackRating,
  FeedbackRecord,
  InterpretationRecord,
  VocalizationCategory,
} from '../types/domain';

interface Props {
  profile: CatProfile;
  latestRecording?: AudioRecordingRecord;
  latestInterpretation?: InterpretationRecord;
  feedbackList: FeedbackRecord[];
  personalClipCount: number;
  urgentSafetyMessages: string[];
  visualContextNote: string | null;
  onAnalyzeAudio: (params: {
    samples: Float32Array;
    sampleRate: number;
    blob?: Blob;
    mimeType: string;
    ownerNote?: string;
    isLiveWindow?: boolean;
  }) => Promise<{ interpretation: InterpretationRecord; latencyMs: number } | null>;
  onFeedback: (params: {
    recordingId: string;
    interpretationId: string;
    rating: FeedbackRating;
    observedBehaviorText?: string;
    observedContext?: BehavioralContext;
    confirmedVocalization?: VocalizationCategory;
  }) => Promise<void>;
  onSendMessageToCat: (message: string, rec: CueRecommendation) => Promise<void>;
  onToggleDistressPause: (paused: boolean) => Promise<void>;
  onNavigateProfile: () => void;
  onNavigateWellbeing: () => void;
  ownerPlaybackClips: AudioRecordingRecord[];
}

const QUICK_MESSAGES = [
  'Hello, my baby',
  'Come here',
  'Do you want food?',
  "Let's play",
  'Everything is okay',
];

export const HomePage: React.FC<Props> = ({
  profile,
  latestRecording,
  latestInterpretation,
  feedbackList,
  personalClipCount,
  urgentSafetyMessages,
  visualContextNote,
  onAnalyzeAudio,
  onFeedback,
  onSendMessageToCat,
  onToggleDistressPause,
  onNavigateProfile,
  onNavigateWellbeing,
  ownerPlaybackClips,
}) => {
  const recorderRef = useRef<MicrophoneRecorder | null>(null);
  const liveTimerRef = useRef<number | null>(null);

  const [recordingMode, setRecordingMode] = useState<'idle' | 'recording' | 'live' | 'analyzing'>('idle');
  const [livePaused, setLivePaused] = useState(false);
  const [waveform, setWaveform] = useState<number[]>(new Array(24).fill(0.06));
  const [statusBanner, setStatusBanner] = useState<string | null>(null);
  const [micError, setMicError] = useState<string | null>(null);
  const [ownerNote, setOwnerNote] = useState('');
  const [lastLatencyMs, setLastLatencyMs] = useState<number | undefined>(undefined);
  const [liveEvents, setLiveEvents] = useState<Array<{ time: string; headline: string; vocalization: string }>>([]);

  // Talk-to-her state
  const [messageText, setMessageText] = useState('');
  const [activeCue, setActiveCue] = useState<CueRecommendation | null>(null);
  const [volume, setVolume] = useState(0.35);
  const [selectedPersonalCueId, setSelectedPersonalCueId] = useState<string>('');
  const [playbackNotice, setPlaybackNotice] = useState<string | null>(null);
  const [cooldownLeft, setCooldownLeft] = useState(0);

  // Foreground-only iOS suspension detector
  useEffect(() => {
    const handleVisibility = () => {
      if (document.visibilityState === 'hidden' && (recordingMode === 'live' || recordingMode === 'recording')) {
        if (liveTimerRef.current) {
          window.clearInterval(liveTimerRef.current);
          liveTimerRef.current = null;
        }
        recorderRef.current?.abort();
        setRecordingMode('idle');
        setLivePaused(false);
        setStatusBanner(
          'Listening stopped because the app left the foreground (iOS Safari suspends background audio capture).'
        );
      }
    };
    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, [recordingMode]);

  useEffect(() => {
    if (cooldownLeft <= 0) return;
    const id = window.setInterval(() => {
      const rem = playbackController.getCooldownRemainingMs();
      setCooldownLeft(Math.ceil(rem / 1000));
    }, 400);
    return () => window.clearInterval(id);
  }, [cooldownLeft]);

  useEffect(() => {
    return () => {
      if (liveTimerRef.current) window.clearInterval(liveTimerRef.current);
      recorderRef.current?.abort();
    };
  }, []);

  const ensureRecorder = () => {
    if (!recorderRef.current) recorderRef.current = new MicrophoneRecorder();
    return recorderRef.current;
  };

  const handleToggleSingleRecording = async () => {
    setMicError(null);
    setStatusBanner(null);

    if (recordingMode === 'recording') {
      setRecordingMode('analyzing');
      try {
        const clip = await ensureRecorder().stop();
        setWaveform(new Array(24).fill(0.06));
        if (!clip) {
          setStatusBanner('No audio was captured. Try tapping the microphone and speaking/recording clearly.');
          setRecordingMode('idle');
          return;
        }
        if (playbackController.isPlaybackActiveOrEchoWindow()) {
          setStatusBanner('Skipped analysis: app cue playback was active (feedback-loop prevention).');
          setRecordingMode('idle');
          return;
        }
        const res = await onAnalyzeAudio({
          samples: clip.samples,
          sampleRate: clip.sampleRate,
          blob: clip.blob,
          mimeType: clip.mimeType,
          ownerNote,
        });
        if (res) setLastLatencyMs(res.latencyMs);
      } catch (err) {
        setMicError(err instanceof Error ? err.message : 'Failed to analyze recording.');
      } finally {
        setRecordingMode('idle');
      }
      return;
    }

    if (playbackController.isPlaybackActiveOrEchoWindow()) {
      playbackController.stop();
    }

    try {
      await ensureRecorder().start((_rms, bars) => setWaveform(bars));
      setRecordingMode('recording');
    } catch (err) {
      setMicError(
        err instanceof Error
          ? `Microphone permission or hardware unavailable: ${err.message}`
          : 'Microphone permission denied.'
      );
      setRecordingMode('idle');
    }
  };

  const handleToggleLiveListening = async () => {
    setMicError(null);
    setStatusBanner(null);

    if (recordingMode === 'live') {
      if (liveTimerRef.current) {
        window.clearInterval(liveTimerRef.current);
        liveTimerRef.current = null;
      }
      ensureRecorder().abort();
      setRecordingMode('idle');
      setLivePaused(false);
      setWaveform(new Array(24).fill(0.06));
      return;
    }

    try {
      await ensureRecorder().start((_rms, bars) => setWaveform(bars));
      setRecordingMode('live');
      setLivePaused(false);

      liveTimerRef.current = window.setInterval(async () => {
        if (livePaused) return;
        if (playbackController.isPlaybackActiveOrEchoWindow()) return;
        const win = recorderRef.current?.drainLatestWindow(2.2);
        if (!win || win.rms < 0.004) return;
        const res = await onAnalyzeAudio({
          samples: win.samples16k,
          sampleRate: 16000,
          mimeType: 'audio/wav',
          ownerNote,
          isLiveWindow: true,
        });
        if (res && res.interpretation.isCatVocalization) {
          setLastLatencyMs(res.latencyMs);
          setLiveEvents((prev) => [
            {
              time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
              vocalization: res.interpretation.detectedVocalization,
              headline: res.interpretation.headline,
            },
            ...prev.slice(0, 5),
          ]);
        }
      }, 2200);
    } catch (err) {
      setMicError(
        err instanceof Error ? `Cannot start live listening: ${err.message}` : 'Microphone permission denied.'
      );
      setRecordingMode('idle');
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setMicError(null);
    setRecordingMode('analyzing');
    try {
      const arrayBuf = await file.arrayBuffer();
      const parsedWav = parseWavBuffer(arrayBuf);
      let mono16k: Float32Array;
      if (parsedWav) {
        mono16k = normalizeToMono16k(parsedWav.channels, parsedWav.sampleRate);
      } else {
        const AudioCtx =
          window.AudioContext ||
          (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
        if (!AudioCtx) {
          throw new Error('Web Audio decoding unavailable for compressed files in this browser.');
        }
        const ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(arrayBuf.slice(0));
        const chs: Float32Array[] = [];
        for (let c = 0; c < decoded.numberOfChannels; c++) chs.push(decoded.getChannelData(c));
        mono16k = normalizeToMono16k(chs, decoded.sampleRate);
        await ctx.close();
      }
      const res = await onAnalyzeAudio({
        samples: mono16k,
        sampleRate: 16000,
        blob: file,
        mimeType: file.type || 'audio/wav',
        ownerNote,
      });
      if (res) setLastLatencyMs(res.latencyMs);
    } catch (err) {
      setMicError(err instanceof Error ? `Could not decode audio file: ${err.message}` : 'Unsupported audio file.');
    } finally {
      setRecordingMode('idle');
    }
  };

  const handleSendText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!messageText.trim()) return;
    const rec = mapMessageToCue(messageText);
    setActiveCue(rec);
    setPlaybackNotice(null);
    await onSendMessageToCat(messageText.trim(), rec);
  };

  const handlePlayCue = async () => {
    if (!activeCue) return;
    if (profile.playbackDistressPaused) {
      setPlaybackNotice('Sound playback is paused because she appeared startled or uncomfortable.');
      return;
    }
    if (recordingMode === 'recording' || recordingMode === 'live') {
      // Prevent simultaneous mic capture of our own speaker output
      setStatusBanner('Live listening paused briefly during cue playback to prevent echo loop.');
    }
    const customClip = ownerPlaybackClips.find((c) => c.id === selectedPersonalCueId);
    const res = await playbackController.playCue(activeCue, {
      volume,
      customBlob: getRecordingBlob(customClip) ?? undefined,
    });
    if (!res.started) {
      setPlaybackNotice(res.reason ?? 'Playback unavailable.');
    } else {
      setPlaybackNotice(null);
      setCooldownLeft(4);
    }
  };

  const catDisplayName = profile.name.trim() || 'Your Scottish Fold';
  const latestFeedback = latestInterpretation
    ? feedbackList.find((f) => f.interpretationId === latestInterpretation.id)?.rating
    : undefined;

  return (
    <div className="space-y-5">
      {/* Urgent Veterinary Safety Override */}
      {urgentSafetyMessages.length > 0 && (
        <div
          role="alert"
          className="rounded-3xl border-2 border-rose-500 bg-rose-600/15 p-4 text-xs text-rose-900 dark:text-rose-100"
        >
          <div className="flex items-center gap-2 text-sm font-bold text-rose-700 dark:text-rose-300">
            <AlertOctagon className="h-5 w-5 shrink-0" />
            Urgent Veterinary Assessment Needed
          </div>
          <ul className="mt-1.5 list-disc space-y-1 pl-5">
            {urgentSafetyMessages.map((msg, i) => (
              <li key={i}>{msg}</li>
            ))}
          </ul>
          <button
            type="button"
            onClick={onNavigateWellbeing}
            className="mt-2.5 min-h-[40px] rounded-xl bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white"
          >
            Open Wellbeing Triage Log
          </button>
        </div>
      )}

      {/* Personal Cat Header Card */}
      <section className="glass-panel rounded-3xl p-4">
        <div className="flex items-center gap-3.5">
          <button
            type="button"
            onClick={onNavigateProfile}
            className="relative shrink-0 rounded-full p-0.5 ring-2 ring-[var(--accent-lavender)]/40"
            aria-label="Edit her profile and photograph"
          >
            <img
              src={profile.photoDataUrl ?? '/assets/sample-scottish-fold.jpg'}
              alt={`${catDisplayName} Scottish Fold portrait`}
              className="h-18 w-18 rounded-full object-cover"
            />
            {!profile.photoDataUrl && (
              <span className="absolute -bottom-1 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-full bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[9px] font-medium text-[var(--text-secondary)] shadow">
                Sample photo
              </span>
            )}
          </button>
          <div className="min-w-0 flex-1">
            <div className="flex items-center justify-between gap-2">
              <h2 className="truncate text-lg font-semibold">{catDisplayName}</h2>
              {!profile.name.trim() && (
                <button
                  type="button"
                  onClick={onNavigateProfile}
                  className="text-xs font-semibold text-[var(--accent-lavender)]"
                >
                  Set name
                </button>
              )}
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              {profile.species} · {profile.breed} · {profile.sex}
              {profile.spayedStatus !== 'unknown' ? ` · ${profile.spayedStatus}` : ''}
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5 text-[11px]">
              <span className="rounded-full bg-[var(--bg-soft)] px-2.5 py-0.5">
                {latestInterpretation
                  ? `Last: ${latestInterpretation.detectedVocalization.replace('_', ' ')}`
                  : 'No recordings yet'}
              </span>
              <span className="rounded-full bg-[var(--accent-lavender-soft)] px-2.5 py-0.5 text-[var(--accent-lavender)]">
                {personalClipCount} personal examples
              </span>
            </div>
          </div>
        </div>
        {profile.vocalCharacteristics.length > 0 && (
          <p className="mt-3 border-t border-[var(--border-subtle)] pt-2 text-xs text-[var(--text-secondary)]">
            <strong>Learned vocal signature:</strong> {profile.vocalCharacteristics.join(' · ')}
          </p>
        )}
      </section>

      {/* Primary Mode 1: LISTEN TO HER */}
      <section className="glass-panel rounded-3xl p-5 text-center space-y-4">
        <div>
          <div className="text-[11px] font-bold tracking-[0.14em] uppercase text-[var(--accent-lavender)]">
            Listen to Her
          </div>
          <p className="mt-1 text-sm text-[var(--text-secondary)]">
            Record her voice to understand what she might need.
          </p>
        </div>

        {/* Central Animated Microphone Button */}
        <div className="flex flex-col items-center justify-center">
          <button
            type="button"
            disabled={recordingMode === 'analyzing' || recordingMode === 'live'}
            onClick={handleToggleSingleRecording}
            aria-label={
              recordingMode === 'recording'
                ? 'Stop recording and analyze'
                : 'Start recording her voice'
            }
            className={`relative flex h-28 w-28 items-center justify-center rounded-full shadow-lg transition-transform active:scale-95 ${
              recordingMode === 'recording'
                ? 'bg-[var(--accent-pink)] text-white ring-8 ring-[var(--accent-pink)]/25'
                : 'bg-gradient-to-br from-[var(--accent-lavender)] to-[var(--accent-pink)] text-white ring-8 ring-[var(--accent-lavender)]/15'
            } disabled:opacity-60`}
          >
            {recordingMode === 'recording' ? (
              <Square className="h-9 w-9 fill-current" />
            ) : (
              <Mic className="h-10 w-10" />
            )}
          </button>

          <div className="mt-2.5 text-xs font-medium text-[var(--text-secondary)]">
            {recordingMode === 'recording'
              ? 'Listening... tap to analyze'
              : recordingMode === 'analyzing'
                ? 'Running local ONNX & DSP acoustic analysis...'
                : recordingMode === 'live'
                  ? 'Foreground Live Listening active'
                  : 'Tap microphone to record'}
          </div>
        </div>

        {/* Responsive Live Waveform */}
        <div
          className="mx-auto flex h-10 max-w-xs items-center justify-center gap-1"
          aria-hidden="true"
        >
          {waveform.map((lvl, idx) => (
            <div
              key={idx}
              className="w-1.5 rounded-full bg-[var(--accent-lavender)] transition-all duration-75"
              style={{
                height: `${Math.max(14, Math.min(100, Math.round(lvl * 320)))}%`,
                opacity: recordingMode === 'idle' ? 0.3 : 0.9,
              }}
            />
          ))}
        </div>

        {/* Foreground Live Listening + Upload Audio Controls */}
        <div className="flex flex-wrap items-center justify-center gap-2">
          <button
            type="button"
            onClick={handleToggleLiveListening}
            className={`inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl px-3.5 py-2 text-xs font-semibold ${
              recordingMode === 'live'
                ? 'bg-rose-500/15 text-rose-600 dark:text-rose-300'
                : 'bg-[var(--bg-soft)] text-[var(--text-primary)]'
            }`}
          >
            <Radio className={`h-4 w-4 ${recordingMode === 'live' ? 'animate-pulse' : ''}`} />
            {recordingMode === 'live' ? 'Stop Live Mode' : 'Live Listening'}
          </button>

          {recordingMode === 'live' && (
            <button
              type="button"
              onClick={() => setLivePaused((p) => !p)}
              className="inline-flex min-h-[44px] items-center gap-1 rounded-2xl bg-[var(--bg-soft)] px-3 py-2 text-xs font-medium"
            >
              {livePaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
              {livePaused ? 'Resume' : 'Pause'}
            </button>
          )}

          <label className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-2xl bg-[var(--bg-soft)] px-3.5 py-2 text-xs font-medium text-[var(--text-primary)]">
            <Upload className="h-4 w-4" />
            Analyze Audio File
            <input
              type="file"
              accept="audio/*"
              onChange={handleFileUpload}
              className="sr-only"
              aria-label="Upload audio clip for analysis"
            />
          </label>
        </div>

        {/* Optional contextual note */}
        <div className="text-left">
          <input
            type="text"
            value={ownerNote}
            onChange={(e) => setOwnerNote(e.target.value)}
            placeholder="Optional context (e.g. waiting by door, near mealtime)"
            className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/70 px-3.5 py-2 text-sm placeholder:text-[var(--text-secondary)]/70"
          />
          {visualContextNote && (
            <div className="mt-1.5 flex items-center gap-1.5 text-[11px] text-[var(--accent-lavender)]">
              <Eye className="h-3.5 w-3.5" />
              <span>Visual context attached: {visualContextNote}</span>
            </div>
          )}
        </div>

        {statusBanner && (
          <div className="rounded-2xl bg-[var(--accent-lavender-soft)] px-3 py-2 text-xs text-[var(--text-primary)]">
            {statusBanner}
          </div>
        )}
        {micError && (
          <div className="rounded-2xl bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
            {micError}
          </div>
        )}

        {liveEvents.length > 0 && (
          <div className="rounded-2xl bg-[var(--bg-soft)] p-3 text-left text-xs">
            <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[var(--text-secondary)]">
              Live Activity Timeline (Foreground Only)
            </div>
            <ul className="space-y-1">
              {liveEvents.map((ev, i) => (
                <li key={i} className="flex justify-between gap-2">
                  <span className="truncate">
                    <strong className="capitalize">{ev.vocalization}</strong> — {ev.headline}
                  </span>
                  <span className="shrink-0 text-[10px] text-[var(--text-secondary)]">{ev.time}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {/* Latest Interpretation Card */}
      {latestInterpretation && (
        <ResultCard
          interpretation={latestInterpretation}
          recording={latestRecording}
          existingFeedbackRating={latestFeedback}
          onSubmitFeedback={onFeedback}
          latencyMs={lastLatencyMs}
        />
      )}

      {/* Primary Mode 2: TALK TO HER */}
      <section className="glass-panel rounded-3xl p-5 space-y-3.5">
        <div>
          <div className="text-[11px] font-bold tracking-[0.14em] uppercase text-[var(--accent-pink)]">
            Talk to Her
          </div>
          <p className="mt-0.5 text-sm text-[var(--text-secondary)]">
            Send her a message using gentle cat-like sounds.
          </p>
        </div>

        <form onSubmit={handleSendText} className="flex gap-2">
          <input
            type="text"
            value={messageText}
            onChange={(e) => setMessageText(e.target.value)}
            placeholder="Type e.g. Hello, my baby or Let's play..."
            aria-label="Message for your cat"
            className="min-h-[46px] flex-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3.5 py-2 text-sm"
          />
          <button
            type="submit"
            className="inline-flex min-h-[46px] min-w-[46px] items-center justify-center rounded-2xl bg-[var(--accent-lavender)] px-4 font-semibold text-white"
            aria-label="Prepare gentle cat cue"
          >
            <Send className="h-4 w-4" />
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5">
          {QUICK_MESSAGES.map((qm) => (
            <button
              key={qm}
              type="button"
              onClick={() => {
                setMessageText(qm);
                const rec = mapMessageToCue(qm);
                setActiveCue(rec);
                void onSendMessageToCat(qm, rec);
              }}
              className="min-h-[36px] rounded-full border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 py-1 text-xs"
            >
              {qm}
            </button>
          ))}
        </div>

        {activeCue && (
          <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/70 p-3.5 text-xs space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-[var(--text-primary)]">{activeCue.intentLabel}</span>
              <span className="rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] font-medium">
                {activeCue.mode === 'natural_pd' ? 'Natural PD Audio' : 'Approximate Cue'}
              </span>
            </div>

            <p className="text-[var(--text-secondary)]">
              <strong>Audio cue:</strong> {activeCue.cueLabel}
            </p>
            <p className="text-[var(--text-secondary)]">
              <strong>Bimodal tip:</strong> {activeCue.bimodalGuidance}
            </p>
            <p className="text-[11px] italic text-[var(--text-secondary)]">{activeCue.transparencyNote}</p>

            {ownerPlaybackClips.length > 0 && !activeCue.recommendVoiceInstead && (
              <label className="block">
                <span className="mb-1 block text-[11px] font-medium text-[var(--text-secondary)]">
                  Playback source (or use her own approved gentle recording):
                </span>
                <select
                  value={selectedPersonalCueId}
                  onChange={(e) => setSelectedPersonalCueId(e.target.value)}
                  className="min-h-[42px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-sm"
                >
                  <option value="">Default gentle cue ({activeCue.cueLabel})</option>
                  {ownerPlaybackClips.map((c) => (
                    <option key={c.id} value={c.id}>
                      Her recording · {c.manualLabel ?? 'gentle'} ({new Date(c.timestamp).toLocaleDateString()})
                    </option>
                  ))}
                </select>
              </label>
            )}

            <div className="flex flex-wrap items-center gap-2 pt-1">
              {!activeCue.recommendVoiceInstead && (
                <button
                  type="button"
                  disabled={profile.playbackDistressPaused || cooldownLeft > 0}
                  onClick={handlePlayCue}
                  className="inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl bg-[var(--accent-pink)] px-4 py-2 text-xs font-semibold text-white disabled:opacity-50"
                >
                  <Play className="h-4 w-4" />
                  {cooldownLeft > 0 ? `Cooldown ${cooldownLeft}s` : 'Play Sound'}
                </button>
              )}
              <button
                type="button"
                onClick={() => playbackController.stop()}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl bg-[var(--bg-elevated)] px-3.5 py-2 text-xs font-medium"
              >
                <Square className="h-3.5 w-3.5" />
                Stop
              </button>
              <label className="ml-auto flex items-center gap-2 text-[11px]">
                <span>Level</span>
                <input
                  type="range"
                  min={0.1}
                  max={0.65}
                  step={0.05}
                  value={volume}
                  onChange={(e) => setVolume(Number(e.target.value))}
                  aria-label="Cue playback level"
                  className="w-20 accent-[var(--accent-lavender)]"
                />
              </label>
            </div>

            {playbackNotice && <p className="text-[11px] text-amber-700 dark:text-amber-300">{playbackNotice}</p>}

            <div className="flex items-center justify-between border-t border-[var(--border-subtle)] pt-2">
              <span className="text-[11px] text-[var(--text-secondary)]">
                Device speaker levels are uncalibrated; start softly.
              </span>
              <button
                type="button"
                onClick={() => onToggleDistressPause(!profile.playbackDistressPaused)}
                className="inline-flex min-h-[36px] items-center gap-1 text-[11px] font-semibold text-rose-600 dark:text-rose-300"
              >
                {profile.playbackDistressPaused ? (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5" />
                    Resume Cue Recommendations
                  </>
                ) : (
                  <>
                    <VolumeX className="h-3.5 w-3.5" />
                    She seemed startled (Pause playback)
                  </>
                )}
              </button>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
