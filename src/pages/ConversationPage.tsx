import React, { useState } from 'react';
import { Bookmark, Play, Square, Trash2, Volume2 } from 'lucide-react';
import { playbackController } from '../audio/cueEngine';
import { hasStoredAudio, playStoredRecording } from '../audio/playbackHelpers';
import type {
  AudioRecordingRecord,
  BehavioralContext,
  CatProfile,
  ConversationMessage,
  FeedbackRating,
  FeedbackRecord,
  InterpretationRecord,
  VocalizationCategory,
} from '../types/domain';
import { OWNER_OBSERVATION_OPTIONS } from '../data/behavioralVocabulary';

interface Props {
  profile: CatProfile;
  messages: ConversationMessage[];
  recordings: AudioRecordingRecord[];
  interpretations: InterpretationRecord[];
  feedbackList: FeedbackRecord[];
  onToggleSave: (id: string, saved: boolean) => Promise<void>;
  onDeleteMessage: (id: string) => Promise<void>;
  onFeedback: (params: {
    recordingId: string;
    interpretationId: string;
    rating: FeedbackRating;
    observedBehaviorText?: string;
    observedContext?: BehavioralContext;
    confirmedVocalization?: VocalizationCategory;
  }) => Promise<void>;
}

export const ConversationPage: React.FC<Props> = ({
  profile,
  messages,
  recordings,
  interpretations,
  feedbackList,
  onToggleSave,
  onDeleteMessage,
  onFeedback,
}) => {
  const [filterSaved, setFilterSaved] = useState(false);
  const [correctingMsgId, setCorrectingMsgId] = useState<string | null>(null);
  const [obsIndex, setObsIndex] = useState(0);

  const recMap = new Map(recordings.map((r) => [r.id, r]));
  const interpMap = new Map(interpretations.map((i) => [i.id, i]));
  const fbMap = new Map(feedbackList.map((f) => [f.interpretationId, f]));

  const ordered = [...messages]
    .sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime())
    .filter((m) => (!filterSaved ? true : m.saved));

  const playClip = (rec?: AudioRecordingRecord) => playStoredRecording(rec);

  const catName = profile.name.trim() || 'Her';

  return (
    <div className="space-y-4">
      <div className="glass-panel flex items-center justify-between rounded-3xl px-4 py-3">
        <div>
          <h2 className="text-base font-semibold">Two-Way Conversation</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Her vocalizations (left) & your approximate gentle cues (right). Manual playback only.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setFilterSaved((v) => !v)}
          className={`min-h-[38px] rounded-2xl px-3 py-1.5 text-xs font-semibold ${
            filterSaved
              ? 'bg-[var(--accent-lavender)] text-white'
              : 'bg-[var(--bg-soft)] text-[var(--text-primary)]'
          }`}
        >
          {filterSaved ? 'Saved Only' : 'All'}
        </button>
      </div>

      {ordered.length === 0 ? (
        <div className="glass-panel rounded-3xl p-8 text-center text-sm text-[var(--text-secondary)]">
          No conversation entries yet. Record her voice or type a message on the Home tab to begin.
        </div>
      ) : (
        <div className="space-y-3">
          {ordered.map((msg) => {
            const isCat = msg.sender === 'cat';
            const rec = msg.recordingId ? recMap.get(msg.recordingId) : undefined;
            const interp = msg.interpretationId ? interpMap.get(msg.interpretationId) : undefined;
            const fb = interp ? fbMap.get(interp.id) : undefined;

            return (
              <div key={msg.id} className={`flex ${isCat ? 'justify-start' : 'justify-end'}`}>
                <div
                  className={`max-w-[88%] rounded-3xl p-3.5 text-xs shadow-sm space-y-2 ${
                    isCat
                      ? 'rounded-bl-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
                      : 'rounded-br-md bg-[var(--accent-lavender-soft)]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-3 text-[10px] text-[var(--text-secondary)]">
                    <span className="font-bold uppercase tracking-wider">
                      {isCat ? catName : 'Me'}
                    </span>
                    <span>{new Date(msg.timestamp).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</span>
                  </div>

                  {isCat && interp ? (
                    <>
                      <div className="text-[11px] text-[var(--text-secondary)]">
                        {rec ? `Audio recording: ${rec.durationSec.toFixed(1)}s` : 'Audio clip'} ·{' '}
                        <strong className="capitalize">{interp.detectedVocalization.replace('_', ' ')}</strong>
                      </div>
                      <div className="text-sm font-semibold text-[var(--text-primary)]">{interp.headline}</div>
                      {interp.rankedHypotheses[0] && (
                        <div className="text-[11px] text-[var(--text-secondary)]">
                          Context hypothesis: <strong>{interp.rankedHypotheses[0].label}</strong> · Evidence:{' '}
                          {interp.evidenceStrength}
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-1.5 pt-1">
                        {hasStoredAudio(rec) && (
                          <button
                            type="button"
                            onClick={() => playClip(rec)}
                            className="inline-flex min-h-[34px] items-center gap-1 rounded-xl bg-[var(--bg-soft)] px-2.5 py-1 text-[11px] font-medium"
                          >
                            <Volume2 className="h-3.5 w-3.5" />
                            Play
                          </button>
                        )}
                        {interp.isCatVocalization && !fb && (
                          <>
                            <button
                              type="button"
                              onClick={() =>
                                onFeedback({
                                  recordingId: interp.recordingId,
                                  interpretationId: interp.id,
                                  rating: 'correct',
                                  observedContext: interp.rankedHypotheses[0]?.context,
                                })
                              }
                              className="min-h-[34px] rounded-xl bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-300"
                            >
                              Correct
                            </button>
                            <button
                              type="button"
                              onClick={() => setCorrectingMsgId(msg.id)}
                              className="min-h-[34px] rounded-xl bg-rose-500/15 px-2.5 py-1 text-[11px] font-medium text-rose-700 dark:text-rose-300"
                            >
                              Incorrect
                            </button>
                          </>
                        )}
                        {fb && (
                          <span className="rounded-full bg-[var(--bg-soft)] px-2 py-0.5 text-[10px]">
                            Feedback: {fb.rating}
                          </span>
                        )}
                      </div>

                      {correctingMsgId === msg.id && (
                        <div className="space-y-1.5 rounded-2xl bg-[var(--bg-soft)] p-2.5">
                          <select
                            value={obsIndex}
                            onChange={(e) => setObsIndex(Number(e.target.value))}
                            className="min-h-[40px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-xs"
                          >
                            {OWNER_OBSERVATION_OPTIONS.map((o, idx) => (
                              <option key={o.id} value={idx}>
                                {o.label}
                              </option>
                            ))}
                          </select>
                          <button
                            type="button"
                            onClick={async () => {
                              const opt = OWNER_OBSERVATION_OPTIONS[obsIndex]!;
                              await onFeedback({
                                recordingId: interp.recordingId,
                                interpretationId: interp.id,
                                rating: 'incorrect',
                                observedBehaviorText: opt.label,
                                observedContext: opt.context,
                              });
                              setCorrectingMsgId(null);
                            }}
                            className="min-h-[36px] w-full rounded-xl bg-[var(--accent-lavender)] text-xs font-semibold text-white"
                          >
                            Save Observation
                          </button>
                        </div>
                      )}
                    </>
                  ) : (
                    <>
                      <div className="text-sm font-medium text-[var(--text-primary)]">{msg.writtenMessage}</div>
                      {msg.audioCue && (
                        <div className="rounded-2xl bg-[var(--bg-elevated)]/80 p-2.5 space-y-1.5">
                          <div className="text-[11px]">
                            <strong>Suggested cue:</strong> {msg.audioCue.label}
                          </div>
                          <div className="text-[10px] text-[var(--text-secondary)]">{msg.audioCue.bimodalGuidance}</div>
                          <div className="flex gap-1.5">
                            <button
                              type="button"
                              disabled={profile.playbackDistressPaused}
                              onClick={() =>
                                playbackController.playCue({
                                  cueId: msg.audioCue!.cueId,
                                  intentCategory: msg.audioCue!.intentCategory,
                                  intentLabel: msg.audioCue!.label,
                                  cueLabel: msg.audioCue!.label,
                                  mode: msg.audioCue!.mode === 'natural_pd' ? 'natural_pd' : 'synthesized_approx',
                                  cueUrl: msg.audioCue!.cueUrl,
                                  synthPreset: msg.audioCue!.synthPreset,
                                  bimodalGuidance: msg.audioCue!.bimodalGuidance,
                                  transparencyNote: 'Approximate interaction cue.',
                                  recommendVoiceInstead: msg.audioCue!.intentCategory === 'unsupported_abstract',
                                })
                              }
                              className="inline-flex min-h-[34px] items-center gap-1 rounded-xl bg-[var(--accent-pink)] px-3 py-1 text-[11px] font-semibold text-white disabled:opacity-50"
                            >
                              <Play className="h-3 w-3" />
                              Play sound
                            </button>
                            <button
                              type="button"
                              onClick={() => playbackController.stop()}
                              className="inline-flex min-h-[34px] items-center gap-1 rounded-xl bg-[var(--bg-soft)] px-2.5 py-1 text-[11px]"
                            >
                              <Square className="h-3 w-3" />
                              Stop
                            </button>
                          </div>
                        </div>
                      )}
                    </>
                  )}

                  <div className="flex justify-end gap-2 pt-0.5 text-[10px] text-[var(--text-secondary)]">
                    <button
                      type="button"
                      onClick={() => onToggleSave(msg.id, !msg.saved)}
                      className="inline-flex min-h-[30px] items-center gap-1 px-1.5"
                      aria-label="Save message"
                    >
                      <Bookmark className={`h-3.5 w-3.5 ${msg.saved ? 'fill-current text-[var(--accent-lavender)]' : ''}`} />
                      {msg.saved ? 'Saved' : 'Save'}
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteMessage(msg.id)}
                      className="inline-flex min-h-[30px] items-center gap-1 px-1.5 text-rose-500"
                      aria-label="Delete message"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                      Delete
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
