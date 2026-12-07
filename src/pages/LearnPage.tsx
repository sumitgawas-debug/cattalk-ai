import React, { useRef, useState } from 'react';
import {
  CheckCircle2,
  Mic,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Square,
  Trash2,
  Volume2,
} from 'lucide-react';
import { hasStoredAudio, playStoredRecording } from '../audio/playbackHelpers';
import { MicrophoneRecorder } from '../audio/recorder';
import { CameraObserver, type VisualObservationSummary } from '../components/CameraObserver';
import type {
  AudioRecordingRecord,
  BehavioralContext,
  CatProfile,
  FeedbackRecord,
  PersonalModelSnapshot,
  VocalizationCategory,
} from '../types/domain';

interface Props {
  profile: CatProfile;
  recordings: AudioRecordingRecord[];
  feedbackList: FeedbackRecord[];
  snapshots: PersonalModelSnapshot[];
  onRecordSituationClip: (params: {
    samples: Float32Array;
    sampleRate: number;
    blob: Blob;
    mimeType: string;
    situationId: string;
    context: BehavioralContext;
    manualLabel: VocalizationCategory;
  }) => Promise<void>;
  onRetrainPersonalModel: () => Promise<void>;
  onRollbackPersonalModel: (snapshotId: string) => Promise<void>;
  onResetPersonalModels: () => Promise<void>;
  onTogglePlaybackPermitted: (recordingId: string, permitted: boolean) => Promise<void>;
  onDeleteRecording: (recordingId: string) => Promise<void>;
  onApplyVisualObservation: (obs: VisualObservationSummary) => void;
}

const ETHICAL_SITUATIONS: Array<{
  id: string;
  title: string;
  context: BehavioralContext;
  defaultLabel: VocalizationCategory;
  guidance: string;
}> = [
  {
    id: 'before_feeding',
    title: 'Before her normal feeding time',
    context: 'waiting_for_food',
    defaultLabel: 'meow',
    guidance: 'Record naturally right before her regular scheduled meal — never delay food to provoke calling.',
  },
  {
    id: 'greeting_me',
    title: 'When greeting me',
    context: 'social_greeting',
    defaultLabel: 'trill',
    guidance: 'Capture soft greeting trills or gentle meows when you walk into the room.',
  },
  {
    id: 'voluntary_play',
    title: 'During voluntary play',
    context: 'play_solicitation',
    defaultLabel: 'chirp',
    guidance: 'Record spontaneous chirps or happy calls when she initiates floor toy play.',
  },
  {
    id: 'seeking_attention',
    title: 'When naturally seeking attention',
    context: 'seeking_attention',
    defaultLabel: 'meow',
    guidance: 'Log recordings when she approaches your desk or sofa asking for interaction.',
  },
  {
    id: 'relaxed_social',
    title: 'During relaxed social closeness',
    context: 'relaxation',
    defaultLabel: 'purr',
    guidance: 'Record calm close-range purring while she rests comfortably nearby.',
  },
  {
    id: 'approaching_door',
    title: 'When approaching a closed door',
    context: 'door_access_request',
    defaultLabel: 'meow',
    guidance: 'Tag vocalizations emitted while looking at or sitting near a door.',
  },
  {
    id: 'familiar_routine',
    title: 'During comfortable, familiar grooming or routine',
    context: 'brushing_tactile',
    defaultLabel: 'meow',
    guidance: 'Record gentle sounds during brief brushing or routine familiar activities.',
  },
];

export const LearnPage: React.FC<Props> = ({
  profile,
  recordings,
  feedbackList,
  snapshots,
  onRecordSituationClip,
  onRetrainPersonalModel,
  onRollbackPersonalModel,
  onResetPersonalModels,
  onTogglePlaybackPermitted,
  onDeleteRecording,
  onApplyVisualObservation,
}) => {
  const recRef = useRef<MicrophoneRecorder | null>(null);
  const [activeSitId, setActiveSitId] = useState<string | null>(null);
  const [selectedLabel, setSelectedLabel] = useState<VocalizationCategory>('meow');
  const [recError, setRecError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const activeSnap = snapshots.find((s) => s.active);
  const confirmedCount = feedbackList.filter((f) => f.confirmationStatus === 'confirmed_owner_example').length;

  const situationStats = ETHICAL_SITUATIONS.map((sit) => {
    const matching = recordings.filter(
      (r) =>
        r.suggestedTrainingSituation === sit.id ||
        r.ownerContextTag === sit.context ||
        feedbackList.some(
          (f) =>
            f.recordingId === r.id &&
            f.confirmationStatus === 'confirmed_owner_example' &&
            f.observedContext === sit.context
        )
    );
    const goodCount = matching.filter((r) => r.signalQuality.qualityTier === 'good').length;
    const uniqueSessions = new Set(matching.map((r) => r.sessionId)).size;
    return {
      ...sit,
      total: matching.length,
      goodCount,
      uniqueSessions,
    };
  });

  const contextsWith3Plus = situationStats.filter((s) => s.total >= 3).length;

  const handleToggleSituationRecord = async (sit: (typeof ETHICAL_SITUATIONS)[number]) => {
    setRecError(null);
    if (!recRef.current) recRef.current = new MicrophoneRecorder();

    if (activeSitId === sit.id) {
      setBusy(true);
      try {
        const clip = await recRef.current.stop();
        if (clip) {
          await onRecordSituationClip({
            samples: clip.samples,
            sampleRate: clip.sampleRate,
            blob: clip.blob,
            mimeType: clip.mimeType,
            situationId: sit.id,
            context: sit.context,
            manualLabel: selectedLabel,
          });
        }
      } catch (err) {
        setRecError(err instanceof Error ? err.message : 'Failed to process training clip.');
      } finally {
        setActiveSitId(null);
        setBusy(false);
      }
      return;
    }

    try {
      setSelectedLabel(sit.defaultLabel);
      await recRef.current.start();
      setActiveSitId(sit.id);
    } catch (err) {
      setRecError(err instanceof Error ? err.message : 'Microphone access unavailable.');
    }
  };

  const playClip = (rec: AudioRecordingRecord) => playStoredRecording(rec);

  return (
    <div className="space-y-5">
      {/* Section 15: Learn Her Language */}
      <section className="glass-panel rounded-3xl p-4 space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold">Learn Her Language</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Collect natural, calm everyday recordings so CatTalk AI adapts specifically to{' '}
              {profile.name.trim() || 'your Scottish Fold'}.
            </p>
          </div>
          <span className="rounded-full bg-[var(--accent-lavender-soft)] px-2.5 py-1 text-[11px] font-semibold text-[var(--accent-lavender)]">
            {contextsWith3Plus}/{ETHICAL_SITUATIONS.length} ready
          </span>
        </div>

        <div className="flex items-start gap-2 rounded-2xl bg-emerald-500/10 p-2.5 text-xs text-emerald-800 dark:text-emerald-200">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            Animal welfare rule: only record voluntary everyday interactions. Never provoke hunger, fear, isolation, or
            discomfort to gather samples.
          </span>
        </div>

        {/* Real Calculated Personal Model Readiness */}
        <div className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/70 p-3 text-xs space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold">Personal Prototype Model Status</span>
            <span>
              {activeSnap
                ? `Active v${activeSnap.version} (${activeSnap.exampleCount} examples · ${activeSnap.sessionCount} sessions)`
                : 'Baseline only (no personal layer trained yet)'}
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-xl bg-[var(--bg-elevated)] p-2">
              <div className="text-[10px] text-[var(--text-secondary)]">Confirmed Clips</div>
              <div className="text-sm font-bold">{confirmedCount}</div>
            </div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-2">
              <div className="text-[10px] text-[var(--text-secondary)]">Contexts ≥3 Clips</div>
              <div className="text-sm font-bold">{contextsWith3Plus}</div>
            </div>
            <div className="rounded-xl bg-[var(--bg-elevated)] p-2">
              <div className="text-[10px] text-[var(--text-secondary)]">Session-Disjoint Val</div>
              <div className="text-sm font-bold">
                {activeSnap?.leaveOneSessionOutAccuracy !== null && activeSnap?.leaveOneSessionOutAccuracy !== undefined
                  ? `${Math.round(activeSnap.leaveOneSessionOutAccuracy * 100)}%`
                  : 'Needs ≥2 sessions'}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-2 pt-1">
            <button
              type="button"
              disabled={busy || !profile.allowPersonalTraining}
              onClick={async () => {
                setBusy(true);
                try {
                  await onRetrainPersonalModel();
                } finally {
                  setBusy(false);
                }
              }}
              className="inline-flex min-h-[40px] items-center gap-1.5 rounded-xl bg-[var(--accent-lavender)] px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Train / Update Personal Layer
            </button>
            {snapshots.length > 1 && (
              <button
                type="button"
                onClick={() => {
                  const prev = snapshots.find((s) => !s.active);
                  if (prev) void onRollbackPersonalModel(prev.id);
                }}
                className="inline-flex min-h-[40px] items-center gap-1 rounded-xl bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Rollback
              </button>
            )}
            {snapshots.length > 0 && (
              <button
                type="button"
                onClick={onResetPersonalModels}
                className="inline-flex min-h-[40px] items-center gap-1 rounded-xl bg-rose-500/15 px-3 py-1.5 text-xs font-medium text-rose-600 dark:text-rose-300"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Reset Personal Model
              </button>
            )}
          </div>
        </div>

        {recError && <div className="rounded-2xl bg-rose-500/10 p-2.5 text-xs text-rose-700">{recError}</div>}

        {/* Guided Everyday Situations */}
        <div className="space-y-2.5">
          {situationStats.map((sit) => {
            const isRec = activeSitId === sit.id;
            return (
              <div
                key={sit.id}
                className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/50 p-3 text-xs space-y-2"
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="font-semibold text-[var(--text-primary)]">{sit.title}</div>
                    <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">{sit.guidance}</p>
                  </div>
                  <span className="shrink-0 rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px] font-semibold">
                    {sit.total} clips
                  </span>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
                  <span>
                    Good quality: {sit.goodCount} · Distinct sessions: {sit.uniqueSessions}
                  </span>
                  <div className="flex items-center gap-1.5">
                    {isRec && (
                      <select
                        value={selectedLabel}
                        onChange={(e) => setSelectedLabel(e.target.value as VocalizationCategory)}
                        aria-label="Sound type label"
                        className="min-h-[38px] rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-xs"
                      >
                        <option value="meow">Meow</option>
                        <option value="purr">Purr</option>
                        <option value="trill">Trill</option>
                        <option value="chirp">Chirp</option>
                        <option value="mew">Mew</option>
                        <option value="chatter">Chatter</option>
                      </select>
                    )}
                    <button
                      type="button"
                      disabled={busy || (activeSitId !== null && !isRec)}
                      onClick={() => handleToggleSituationRecord(sit)}
                      className={`inline-flex min-h-[38px] items-center gap-1.5 rounded-xl px-3 py-1.5 font-semibold ${
                        isRec
                          ? 'bg-[var(--accent-pink)] text-white'
                          : 'bg-[var(--accent-lavender-soft)] text-[var(--accent-lavender)]'
                      } disabled:opacity-50`}
                    >
                      {isRec ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                      {isRec ? 'Stop & Save' : 'Record Here'}
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Section 16: Optional Camera & Body Language */}
      <CameraObserver onApplyObservation={onApplyVisualObservation} />

      {/* Section 11: Personal Cat Sound Library */}
      <section className="glass-panel rounded-3xl p-4 space-y-3">
        <div>
          <h3 className="text-base font-semibold">Personal Cat Voice Library</h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Gentle owner-approved recordings eligible for Talk-to-Her playback (distress/warning sounds are never
            recommended).
          </p>
        </div>

        {recordings.length === 0 ? (
          <p className="text-xs text-[var(--text-secondary)]">No recorded clips stored yet.</p>
        ) : (
          <ul className="space-y-2">
            {recordings.slice(0, 12).map((r) => {
              const label = r.manualLabel ?? 'unlabeled';
              const isDistress = ['hiss', 'growl', 'yowl'].includes(label);
              return (
                <li
                  key={r.id}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/50 p-2.5 text-xs"
                >
                  <div className="min-w-0 flex-1">
                    <div className="font-semibold capitalize">
                      {label.replace('_', ' ')} · {r.durationSec.toFixed(1)}s
                    </div>
                    <div className="text-[11px] text-[var(--text-secondary)]">
                      {new Date(r.timestamp).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}{' '}
                      · F0 {r.acousticFeatures.f0MeanHz > 0 ? `${r.acousticFeatures.f0MeanHz}Hz` : 'unvoiced'} ·{' '}
                      {r.signalQuality.qualityTier}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {hasStoredAudio(r) && (
                      <button
                        type="button"
                        onClick={() => playClip(r)}
                        className="inline-flex min-h-[36px] items-center gap-1 rounded-xl bg-[var(--bg-elevated)] px-2.5 py-1"
                        aria-label="Play recorded clip"
                      >
                        <Volume2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                    {!isDistress && (
                      <button
                        type="button"
                        onClick={() => onTogglePlaybackPermitted(r.id, !r.playbackPermitted)}
                        className={`inline-flex min-h-[36px] items-center gap-1 rounded-xl px-2.5 py-1 text-[11px] font-medium ${
                          r.playbackPermitted
                            ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                            : 'bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                        }`}
                      >
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        {r.playbackPermitted ? 'Cue OK' : 'Allow cue'}
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => onDeleteRecording(r.id)}
                      className="inline-flex min-h-[36px] items-center rounded-xl bg-rose-500/10 px-2 text-rose-500"
                      aria-label="Delete recording"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
};
