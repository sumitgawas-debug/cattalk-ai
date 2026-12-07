import React, { useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  Sparkles,
  Volume2,
  X,
} from 'lucide-react';
import { hasStoredAudio, playStoredRecording } from '../audio/playbackHelpers';
import { OWNER_OBSERVATION_OPTIONS } from '../data/behavioralVocabulary';
import type {
  AudioRecordingRecord,
  BehavioralContext,
  FeedbackRating,
  InterpretationRecord,
  VocalizationCategory,
} from '../types/domain';
import { AcousticTelemetryPanel } from './AcousticTelemetryPanel';

interface Props {
  interpretation: InterpretationRecord;
  recording?: AudioRecordingRecord;
  existingFeedbackRating?: FeedbackRating;
  onSubmitFeedback: (params: {
    recordingId: string;
    interpretationId: string;
    rating: FeedbackRating;
    observedBehaviorText?: string;
    observedContext?: BehavioralContext;
    confirmedVocalization?: VocalizationCategory;
  }) => Promise<void>;
  latencyMs?: number;
}

const EPISTEMIC_BADGE: Record<InterpretationRecord['epistemicStatus'], { label: string; tone: string }> = {
  owner_confirmed_personalized: {
    label: 'Personal Cat Match',
    tone: 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  },
  experimentally_supported_context: {
    label: 'CatMeows Experimental Context',
    tone: 'bg-[var(--accent-lavender-soft)] text-[var(--accent-lavender)]',
  },
  context_hypothesis: {
    label: 'Context Hypothesis',
    tone: 'bg-[var(--accent-pink-soft)] text-[var(--accent-pink)]',
  },
  acoustically_recognized: {
    label: 'Acoustically Classified',
    tone: 'bg-[var(--bg-soft)] text-[var(--text-secondary)]',
  },
  unverified_or_unclear: {
    label: 'Uncertain / Abstained',
    tone: 'bg-amber-500/15 text-amber-700 dark:text-amber-300',
  },
};

export const ResultCard: React.FC<Props> = ({
  interpretation,
  recording,
  existingFeedbackRating,
  onSubmitFeedback,
  latencyMs,
}) => {
  const [showTelemetry, setShowTelemetry] = useState(false);
  const [showCorrection, setShowCorrection] = useState(false);
  const [selectedObs, setSelectedObs] = useState(OWNER_OBSERVATION_OPTIONS[0]!);
  const [manualVoc, setManualVoc] = useState<VocalizationCategory | ''>('');
  const [submitting, setSubmitting] = useState(false);

  const badge = EPISTEMIC_BADGE[interpretation.epistemicStatus];

  const handleQuickFeedback = async (rating: FeedbackRating) => {
    if (rating === 'incorrect') {
      setShowCorrection(true);
      return;
    }
    setSubmitting(true);
    try {
      const topCtx = interpretation.rankedHypotheses[0]?.context;
      await onSubmitFeedback({
        recordingId: interpretation.recordingId,
        interpretationId: interpretation.id,
        rating,
        observedContext: rating === 'correct' || rating === 'partially_correct' ? topCtx : undefined,
        confirmedVocalization:
          rating === 'correct' && interpretation.isCatVocalization
            ? interpretation.detectedVocalization
            : undefined,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleCorrectionSubmit = async () => {
    setSubmitting(true);
    try {
      await onSubmitFeedback({
        recordingId: interpretation.recordingId,
        interpretationId: interpretation.id,
        rating: 'incorrect',
        observedBehaviorText: selectedObs.label,
        observedContext: selectedObs.context,
        confirmedVocalization: manualVoc || undefined,
      });
      setShowCorrection(false);
    } finally {
      setSubmitting(false);
    }
  };

  const playStoredClip = () => playStoredRecording(recording);

  return (
    <article className="glass-panel rounded-3xl p-4 space-y-3" aria-label="Interpretation result">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${badge.tone}`}>
          {badge.label}
        </span>
        <span className="text-[11px] text-[var(--text-secondary)]">
          Evidence: <strong className="capitalize">{interpretation.evidenceStrength}</strong>
        </span>
      </div>

      <div>
        <h3 className="text-lg font-semibold leading-snug text-[var(--text-primary)]">
          {interpretation.headline}
        </h3>
        <p className="mt-1 text-xs text-[var(--text-secondary)]">
          <strong>Observed sound:</strong> {interpretation.observedSound}
        </p>
      </div>

      {interpretation.safetyFlags.includes('purr_ambiguity_notice') && (
        <div className="flex items-start gap-2 rounded-2xl bg-amber-500/10 p-2.5 text-xs text-amber-800 dark:text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>
            Purring is acoustically detected, but cats also purr when hungry, stressed, or self-soothing pain — never
            treat purring alone as proof of comfort.
          </span>
        </div>
      )}

      {interpretation.rankedHypotheses.length > 0 && (
        <div>
          <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
            Possible Interpretations
          </div>
          <ul className="space-y-1.5">
            {interpretation.rankedHypotheses.map((h, i) => (
              <li
                key={`${h.context}-${i}`}
                className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/60 px-3 py-2 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-[var(--text-primary)]">{h.label}</span>
                  {h.calibratedProbability !== undefined && (
                    <span className="rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent-lavender)]">
                      Calibrated baseline: {Math.round(h.calibratedProbability * 100)}%
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">{h.supportNote}</p>
              </li>
            ))}
          </ul>
        </div>
      )}

      {interpretation.evidenceBullets.length > 0 && (
        <div>
          <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-[var(--text-secondary)]">
            Evidence
          </div>
          <ul className="list-disc space-y-0.5 pl-4 text-xs text-[var(--text-secondary)]">
            {interpretation.evidenceBullets.map((b, idx) => (
              <li key={idx}>{b}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="rounded-2xl bg-[var(--accent-lavender-soft)]/60 p-3 text-xs">
        <div className="font-semibold text-[var(--text-primary)]">Suggested response</div>
        <p className="mt-0.5 text-[var(--text-secondary)]">{interpretation.suggestedResponse}</p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
        <span className="inline-flex items-center gap-1">
          <Sparkles className="h-3.5 w-3.5 text-[var(--accent-lavender)]" />
          {interpretation.learningStatus}
        </span>
        {hasStoredAudio(recording) && (
          <button
            type="button"
            onClick={playStoredClip}
            className="inline-flex min-h-[34px] items-center gap-1 rounded-full bg-[var(--bg-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-primary)]"
          >
            <Volume2 className="h-3.5 w-3.5" />
            Play clip
          </button>
        )}
      </div>

      {/* Owner Feedback Controls (only for feline vocalizations or ambiguous clips) */}
      {interpretation.isCatVocalization && (
        <div className="border-t border-[var(--border-subtle)] pt-3">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-primary)]">
              Was this helpful? Teach CatTalk AI:
            </span>
            {existingFeedbackRating && (
              <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300">
                Saved: {existingFeedbackRating.replace('_', ' ')}
              </span>
            )}
          </div>
          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleQuickFeedback('correct')}
              className="inline-flex min-h-[42px] items-center justify-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2 text-xs font-medium hover:border-[var(--accent-lavender)]"
            >
              <Check className="h-3.5 w-3.5 text-emerald-600" />
              Correct
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleQuickFeedback('partially_correct')}
              className="inline-flex min-h-[42px] items-center justify-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2 text-xs font-medium"
            >
              Partially
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleQuickFeedback('incorrect')}
              className="inline-flex min-h-[42px] items-center justify-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2 text-xs font-medium"
            >
              <X className="h-3.5 w-3.5 text-rose-500" />
              Incorrect
            </button>
            <button
              type="button"
              disabled={submitting}
              onClick={() => handleQuickFeedback('not_sure')}
              className="inline-flex min-h-[42px] items-center justify-center gap-1 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2 text-xs font-medium"
            >
              <HelpCircle className="h-3.5 w-3.5" />
              Not sure
            </button>
          </div>

          {showCorrection && (
            <div className="mt-2.5 space-y-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3 text-xs">
              <div className="font-semibold">What did you observe instead?</div>
              <select
                value={selectedObs.id}
                onChange={(e) => {
                  const found = OWNER_OBSERVATION_OPTIONS.find((o) => o.id === e.target.value);
                  if (found) setSelectedObs(found);
                }}
                className="min-h-[44px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-sm"
              >
                {OWNER_OBSERVATION_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
              <div>
                <label className="mb-1 block text-[11px] text-[var(--text-secondary)]">
                  Optional vocalization tag (helps unlock personal trill/chirp/mew):
                </label>
                <select
                  value={manualVoc}
                  onChange={(e) => setManualVoc(e.target.value as VocalizationCategory | '')}
                  className="min-h-[44px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-sm"
                >
                  <option value="">Keep detected ({interpretation.detectedVocalization})</option>
                  <option value="meow">Meow</option>
                  <option value="mew">Mew (personal training)</option>
                  <option value="purr">Purr</option>
                  <option value="trill">Trill / Chirrup (personal training)</option>
                  <option value="chirp">Chirp (personal training)</option>
                  <option value="chatter">Chatter (personal training)</option>
                  <option value="yowl">Yowl</option>
                </select>
              </div>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={submitting}
                  onClick={handleCorrectionSubmit}
                  className="min-h-[42px] flex-1 rounded-xl bg-[var(--accent-lavender)] px-3 py-2 font-semibold text-white"
                >
                  Save Personal Example
                </button>
                <button
                  type="button"
                  onClick={() => setShowCorrection(false)}
                  className="min-h-[42px] rounded-xl bg-[var(--bg-elevated)] px-3 py-2"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {recording && (
        <div className="pt-1">
          <button
            type="button"
            onClick={() => setShowTelemetry((v) => !v)}
            className="inline-flex min-h-[38px] items-center gap-1 text-xs font-medium text-[var(--accent-lavender)]"
          >
            {showTelemetry ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            {showTelemetry ? 'Hide acoustic telemetry & spectrogram' : 'Inspect acoustic telemetry & spectrogram'}
          </button>
          {showTelemetry && (
            <AcousticTelemetryPanel
              features={recording.acousticFeatures}
              signalQuality={recording.signalQuality}
              yamnetTopClasses={recording.yamnetTopClasses}
              latencyMs={latencyMs}
            />
          )}
        </div>
      )}
    </article>
  );
};
