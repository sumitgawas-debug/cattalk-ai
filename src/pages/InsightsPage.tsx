import React, { useMemo, useState } from 'react';
import { AlertOctagon, BarChart3, BookOpen, HeartPulse, ShieldAlert } from 'lucide-react';
import { VOCALIZATION_CAPABILITIES } from '../data/behavioralVocabulary';
import { SOURCE_REGISTRY } from '../data/sourceRegistry';
import {
  evaluateWellbeingStatus,
  FGS_NON_EAR_ITEMS,
  URGENT_SYMPTOMS,
  WELLBEING_SIGNS,
} from '../data/wellbeingKnowledge';
import type { ModelManifest } from '../ml/onnxRuntime';
import type {
  FeedbackRecord,
  InterpretationRecord,
  UrgentSymptomKey,
  WellbeingLog,
  WellbeingSignKey,
} from '../types/domain';

interface Props {
  interpretations: InterpretationRecord[];
  feedbackList: FeedbackRecord[];
  wellbeingLogs: WellbeingLog[];
  manifest: ModelManifest | null;
  onSaveWellbeingLog: (log: Omit<WellbeingLog, 'id' | 'profileId' | 'timestamp'>) => Promise<void>;
}

export const InsightsPage: React.FC<Props> = ({
  interpretations,
  feedbackList,
  wellbeingLogs,
  manifest,
  onSaveWellbeingLog,
}) => {
  const [windowDays, setWindowDays] = useState<1 | 7>(7);
  const [activeSubTab, setActiveSubTab] = useState<'analytics' | 'wellbeing' | 'science'>('analytics');

  // Wellbeing form state
  const [selectedSigns, setSelectedSigns] = useState<WellbeingSignKey[]>([]);
  const [selectedUrgent, setSelectedUrgent] = useState<UrgentSymptomKey[]>([]);
  const [fgs, setFgs] = useState<WellbeingLog['fgsNonEarObservations']>({
    orbitalTightening: 0,
    muzzleTension: 0,
    whiskerPosition: 0,
    headPosition: 0,
  });
  const [wbNotes, setWbNotes] = useState('');
  const [savingLog, setSavingLog] = useState(false);

  const assessment = useMemo(() => evaluateWellbeingStatus(wellbeingLogs), [wellbeingLogs]);

  const filteredInterps = useMemo(() => {
    const cutoff = Date.now() - windowDays * 24 * 60 * 60 * 1000;
    return interpretations.filter((i) => new Date(i.timestamp).getTime() >= cutoff);
  }, [interpretations, windowDays]);

  const catInterps = filteredInterps.filter((i) => i.isCatVocalization);
  const uncertainCount = catInterps.filter((i) => i.abstained).length;

  const soundCounts = useMemo(() => {
    const map: Record<string, number> = {};
    for (const i of catInterps) {
      map[i.detectedVocalization] = (map[i.detectedVocalization] ?? 0) + 1;
    }
    return Object.entries(map).sort((a, b) => b[1] - a[1]);
  }, [catInterps]);

  const hourlyBins = useMemo(() => {
    const bins = new Array<number>(24).fill(0);
    for (const i of catInterps) {
      const hr = new Date(i.timestamp).getHours();
      bins[hr] = (bins[hr] ?? 0) + 1;
    }
    return bins;
  }, [catInterps]);

  const maxBin = Math.max(1, ...hourlyBins);

  const toggleSign = (k: WellbeingSignKey) =>
    setSelectedSigns((prev) => (prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k]));

  const toggleUrgent = (k: UrgentSymptomKey) =>
    setSelectedUrgent((prev) => (prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k]));

  const submitWellbeing = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingLog(true);
    try {
      await onSaveWellbeingLog({
        signs: selectedSigns,
        urgentSymptoms: selectedUrgent,
        fgsNonEarObservations: fgs,
        notes: wbNotes.trim(),
      });
      setSelectedSigns([]);
      setSelectedUrgent([]);
      setWbNotes('');
    } finally {
      setSavingLog(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Sub-navigation pills */}
      <div className="glass-panel grid grid-cols-3 gap-1.5 rounded-3xl p-1.5">
        <button
          type="button"
          onClick={() => setActiveSubTab('analytics')}
          className={`inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-2xl text-xs font-semibold ${
            activeSubTab === 'analytics'
              ? 'bg-[var(--accent-lavender)] text-white'
              : 'text-[var(--text-secondary)]'
          }`}
        >
          <BarChart3 className="h-4 w-4" />
          Insights
        </button>
        <button
          type="button"
          onClick={() => setActiveSubTab('wellbeing')}
          className={`inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-2xl text-xs font-semibold ${
            activeSubTab === 'wellbeing'
              ? 'bg-[var(--accent-pink)] text-white'
              : 'text-[var(--text-secondary)]'
          }`}
        >
          <HeartPulse className="h-4 w-4" />
          Wellbeing
        </button>
        <button
          type="button"
          onClick={() => setActiveSubTab('science')}
          className={`inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-2xl text-xs font-semibold ${
            activeSubTab === 'science'
              ? 'bg-[var(--accent-lavender)] text-white'
              : 'text-[var(--text-secondary)]'
          }`}
        >
          <BookOpen className="h-4 w-4" />
          Models & Data
        </button>
      </div>

      {activeSubTab === 'analytics' && (
        <section className="glass-panel rounded-3xl p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold">Recorded Activity Insights</h2>
              <p className="text-xs text-[var(--text-secondary)]">
                Reflects only periods when you actively recorded or listened (unmonitored time is never counted as silence).
              </p>
            </div>
            <div className="flex gap-1 rounded-2xl bg-[var(--bg-soft)] p-1 text-xs">
              <button
                type="button"
                onClick={() => setWindowDays(1)}
                className={`min-h-[34px] rounded-xl px-2.5 font-semibold ${
                  windowDays === 1 ? 'bg-[var(--bg-elevated)] shadow-xs' : 'text-[var(--text-secondary)]'
                }`}
              >
                24h
              </button>
              <button
                type="button"
                onClick={() => setWindowDays(7)}
                className={`min-h-[34px] rounded-xl px-2.5 font-semibold ${
                  windowDays === 7 ? 'bg-[var(--bg-elevated)] shadow-xs' : 'text-[var(--text-secondary)]'
                }`}
              >
                7d
              </button>
            </div>
          </div>

          {catInterps.length === 0 ? (
            <div className="rounded-2xl bg-[var(--bg-soft)]/70 p-6 text-center text-xs text-[var(--text-secondary)]">
              <strong>Insufficient data for this period.</strong> No feline vocalizations were recorded during active
              listening in the past {windowDays === 1 ? '24 hours' : '7 days'}.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <StatCard label="Vocalizations" value={String(catInterps.length)} />
                <StatCard label="Uncertain / Abstained" value={String(uncertainCount)} />
                <StatCard
                  label="Confirmed Contexts"
                  value={String(feedbackList.filter((f) => f.confirmationStatus === 'confirmed_owner_example').length)}
                />
                <StatCard label="Wellbeing Logs" value={String(wellbeingLogs.length)} />
              </div>

              <div>
                <div className="mb-2 text-xs font-semibold text-[var(--text-secondary)]">
                  Vocalizations by Time of Day (Active Recording Hours)
                </div>
                <svg viewBox="0 0 288 72" className="h-20 w-full" aria-label="Hourly vocalization distribution">
                  {hourlyBins.map((count, hr) => {
                    const barH = Math.round((count / maxBin) * 52);
                    return (
                      <g key={hr} transform={`translate(${hr * 12}, 0)`}>
                        <rect
                          x={1}
                          y={56 - barH}
                          width={9}
                          height={Math.max(2, barH)}
                          rx={3}
                          fill={count > 0 ? 'var(--accent-lavender)' : 'var(--border-subtle)'}
                        />
                        {hr % 6 === 0 && (
                          <text x={2} y={70} fontSize={7} fill="var(--text-secondary)">
                            {hr}h
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              </div>

              <div>
                <div className="mb-1.5 text-xs font-semibold text-[var(--text-secondary)]">
                  Recognized Sound Types
                </div>
                <div className="space-y-1.5">
                  {soundCounts.map(([sound, cnt]) => (
                    <div key={sound} className="flex items-center gap-2 text-xs">
                      <span className="w-28 capitalize">{sound.replace('_', ' ')}</span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-[var(--bg-soft)]">
                        <div
                          className="h-full rounded-full bg-[var(--accent-pink)]"
                          style={{ width: `${Math.round((cnt / catInterps.length) * 100)}%` }}
                        />
                      </div>
                      <span className="w-8 text-right font-semibold">{cnt}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}
        </section>
      )}

      {activeSubTab === 'wellbeing' && (
        <section className="glass-panel rounded-3xl p-4 space-y-4">
          <div>
            <h2 className="text-base font-semibold">Scottish Fold Wellbeing Intelligence</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Tracks observable mobility and comfort changes linked to TRPV4 Scottish Fold osteochondrodysplasia.
              Never diagnoses from audio and never instructs joint manipulation.
            </p>
          </div>

          <div
            className={`rounded-2xl p-3 text-xs ${
              assessment.urgentActive
                ? 'border-2 border-rose-500 bg-rose-500/15 text-rose-900 dark:text-rose-100'
                : assessment.vetAssessmentRecommended
                  ? 'border border-amber-500 bg-amber-500/15 text-amber-900 dark:text-amber-100'
                  : 'bg-[var(--bg-soft)] text-[var(--text-primary)]'
            }`}
          >
            <div className="flex items-center gap-2 font-semibold">
              {assessment.urgentActive ? <AlertOctagon className="h-4 w-4 text-rose-500" /> : <ShieldAlert className="h-4 w-4" />}
              Current Assessment
            </div>
            <p className="mt-1">{assessment.summary}</p>
          </div>

          <form onSubmit={submitWellbeing} className="space-y-4">
            <div className="rounded-2xl border border-rose-500/30 bg-rose-500/5 p-3 space-y-2">
              <div className="text-xs font-bold text-rose-600 dark:text-rose-300">
                Urgent Emergency Red-Flag Check (Override)
              </div>
              {URGENT_SYMPTOMS.map((u) => (
                <label key={u.key} className="flex cursor-pointer items-start gap-2 text-xs">
                  <input
                    type="checkbox"
                    checked={selectedUrgent.includes(u.key)}
                    onChange={() => toggleUrgent(u.key)}
                    className="mt-0.5 h-4 w-4 accent-rose-600"
                  />
                  <span>{u.label}</span>
                </label>
              ))}
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold">Passive Mobility & Behavior Signs Observed</div>
              <div className="grid gap-1.5">
                {WELLBEING_SIGNS.map((s) => (
                  <label
                    key={s.key}
                    className="flex cursor-pointer items-start gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/50 p-2.5 text-xs"
                  >
                    <input
                      type="checkbox"
                      checked={selectedSigns.includes(s.key)}
                      onChange={() => toggleSign(s.key)}
                      className="mt-0.5 h-4 w-4 accent-[var(--accent-lavender)]"
                    />
                    <div>
                      <div className="font-medium">{s.label}</div>
                      <div className="text-[11px] text-[var(--text-secondary)]">{s.sfocdNote}</div>
                    </div>
                  </label>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-semibold">
                Feline Grimace Scale (Scottish Fold Adapted — Ear Position Excluded)
              </div>
              <div className="grid gap-2 sm:grid-cols-2">
                {FGS_NON_EAR_ITEMS.map((item) => (
                  <label key={item.key} className="block rounded-2xl bg-[var(--bg-soft)]/60 p-2.5 text-xs">
                    <span className="mb-1 block font-medium">{item.title}</span>
                    <select
                      value={fgs[item.key]}
                      onChange={(e) => setFgs((prev) => ({ ...prev, [item.key]: Number(e.target.value) as 0 | 1 | 2 }))}
                      className="min-h-[40px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 text-xs"
                    >
                      {item.levels.map((lvl, idx) => (
                        <option key={idx} value={idx}>
                          {lvl}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>
            </div>

            <textarea
              rows={2}
              value={wbNotes}
              onChange={(e) => setWbNotes(e.target.value)}
              placeholder="Optional veterinary or home comfort notes (e.g. added low-entry litter tray, steps to sofa)"
              className="w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3 text-sm"
            />

            <button
              type="submit"
              disabled={savingLog}
              className="min-h-[44px] w-full rounded-2xl bg-[var(--accent-pink)] px-4 py-2.5 text-sm font-semibold text-white"
            >
              {savingLog ? 'Saving Observation...' : 'Log Wellbeing Observation'}
            </button>
          </form>
        </section>
      )}

      {activeSubTab === 'science' && (
        <div className="space-y-4">
          <section className="glass-panel rounded-3xl p-4 space-y-3">
            <h2 className="text-base font-semibold">Validated vs Unavailable Sound Categories</h2>
            <div className="grid gap-2 sm:grid-cols-2">
              {VOCALIZATION_CAPABILITIES.map((cap) => (
                <div
                  key={cap.id}
                  className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/50 p-3 text-xs"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">{cap.label}</span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        cap.status === 'validated'
                          ? 'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300'
                          : cap.status === 'gatekeeper'
                            ? 'bg-[var(--accent-lavender-soft)] text-[var(--accent-lavender)]'
                            : cap.status === 'experimental_probe'
                              ? 'bg-amber-500/15 text-amber-700 dark:text-amber-300'
                              : 'bg-zinc-500/15 text-[var(--text-secondary)]'
                      }`}
                    >
                      {cap.status.replace(/_/g, ' ')}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)]">{cap.evidenceNote}</p>
                </div>
              ))}
            </div>
          </section>

          {manifest && (
            <section className="glass-panel rounded-3xl p-4 space-y-2.5">
              <h3 className="text-base font-semibold">Local ONNX Model Registry & Measured Metrics</h3>
              {manifest.models.map((m) => (
                <div key={m.modelId} className="rounded-2xl bg-[var(--bg-soft)]/60 p-3 text-xs space-y-1">
                  <div className="flex justify-between gap-2 font-semibold">
                    <span>{m.modelId}</span>
                    <span>{(m.sizeBytes / 1024).toFixed(0)} KB</span>
                  </div>
                  <div className="text-[11px] text-[var(--text-secondary)]">
                    {m.role} · License: {m.license}
                  </div>
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {Object.entries(m.validationMetrics).map(([k, v]) => (
                      <span key={k} className="rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px]">
                        {k}: <strong>{String(v)}</strong>
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </section>
          )}

          <section className="glass-panel rounded-3xl p-4 space-y-2.5">
            <h3 className="text-base font-semibold">Verified Scientific & Veterinary Source Registry</h3>
            <div className="space-y-2">
              {SOURCE_REGISTRY.map((s) => (
                <div key={s.id} className="rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/50 p-3 text-xs">
                  <div className="flex items-start justify-between gap-2">
                    <a
                      href={s.url}
                      target="_blank"
                      rel="noreferrer"
                      className="font-semibold text-[var(--accent-lavender)] underline"
                    >
                      {s.title}
                    </a>
                    <span className="shrink-0 rounded-full bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px]">
                      {s.license}
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    Published {s.publicationDate} · Verified {s.lastVerifiedDate} · {s.knownLimitations}
                  </p>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
};

const StatCard: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="rounded-2xl bg-[var(--bg-soft)]/80 p-3 text-center">
    <div className="text-[11px] text-[var(--text-secondary)]">{label}</div>
    <div className="mt-0.5 text-lg font-bold">{value}</div>
  </div>
);
