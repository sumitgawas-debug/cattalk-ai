import { useCallback, useEffect, useMemo, useState } from 'react';
import { BarChart2, BookOpenCheck, Home, MessageCircleHeart, UserRound, WifiOff } from 'lucide-react';
import type { CueRecommendation } from './audio/cueEngine';
import { analyzeAcoustics, normalizeToMono16k } from './audio/dsp';
import { getRecordingBlob, hasStoredAudio } from './audio/playbackHelpers';
import type { VisualObservationSummary } from './components/CameraObserver';
import { evaluateWellbeingStatus } from './data/wellbeingKnowledge';
import { db, deleteAllLocalData, ensureInitialized } from './db/database';
import { loadOnnxModels, type ModelManifest } from './ml/onnxRuntime';
import { buildConfirmedDataset, trainPersonalSnapshot } from './ml/personalization';
import { analyzeRecordingPipeline } from './ml/pipeline';
import { ConversationPage } from './pages/ConversationPage';
import { HomePage } from './pages/HomePage';
import { InsightsPage } from './pages/InsightsPage';
import { LearnPage } from './pages/LearnPage';
import { ProfilePage } from './pages/ProfilePage';
import type {
  AudioRecordingRecord,
  BehavioralContext,
  BehavioralMemory,
  CatProfile,
  ConversationMessage,
  FeedbackRating,
  FeedbackRecord,
  InterpretationRecord,
  PersonalModelSnapshot,
  VocalizationCategory,
  WellbeingLog,
} from './types/domain';

type NavTab = 'home' | 'conversation' | 'learn' | 'insights' | 'profile';

export function App() {
  const [tab, setTab] = useState<NavTab>('home');
  const [themeMode, setThemeMode] = useState<'auto' | 'light' | 'dark'>('auto');
  const [isOnline, setIsOnline] = useState(() => (typeof navigator !== 'undefined' ? navigator.onLine : true));
  const [loadingDb, setLoadingDb] = useState(true);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);

  const [profile, setProfile] = useState<CatProfile | null>(null);
  const [memory, setMemory] = useState<BehavioralMemory | null>(null);
  const [recordings, setRecordings] = useState<AudioRecordingRecord[]>([]);
  const [interpretations, setInterpretations] = useState<InterpretationRecord[]>([]);
  const [feedbackList, setFeedbackList] = useState<FeedbackRecord[]>([]);
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [wellbeingLogs, setWellbeingLogs] = useState<WellbeingLog[]>([]);
  const [snapshots, setSnapshots] = useState<PersonalModelSnapshot[]>([]);
  const [manifest, setManifest] = useState<ModelManifest | null>(null);
  const [offlineModelsReady, setOfflineModelsReady] = useState(false);
  const [visualContextNote, setVisualContextNote] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    const { profile: p, memory: m } = await ensureInitialized();
    const [recs, interps, fbs, convs, wlogs, snaps] = await Promise.all([
      db.recordings.orderBy('timestamp').reverse().toArray(),
      db.interpretations.orderBy('timestamp').reverse().toArray(),
      db.feedback.orderBy('timestamp').reverse().toArray(),
      db.conversations.orderBy('timestamp').toArray(),
      db.wellbeingLogs.orderBy('timestamp').reverse().toArray(),
      db.personalModels.orderBy('version').reverse().toArray(),
    ]);
    setProfile(p);
    setMemory(m);
    setRecordings(recs);
    setInterpretations(interps);
    setFeedbackList(fbs);
    setMessages(convs);
    setWellbeingLogs(wlogs);
    setSnapshots(snaps);
  }, []);

  useEffect(() => {
    void refreshAll().finally(() => setLoadingDb(false));
    fetch('/models/model_manifest.json')
      .then((r) => (r.ok ? r.json() : null))
      .then((m) => {
        if (m) setManifest(m as ModelManifest);
      })
      .catch(() => undefined);

    // Pre-warm ONNX Runtime quietly after initial paint & Service Worker registration
    const warmId = window.setTimeout(() => {
      loadOnnxModels(false)
        .then(() => setOfflineModelsReady(true))
        .catch(() => setOfflineModelsReady(false));
    }, 800);
    return () => window.clearTimeout(warmId);
  }, [refreshAll]);

  useEffect(() => {
    const onOnline = () => setIsOnline(true);
    const onOffline = () => setIsOnline(false);
    window.addEventListener('online', onOnline);
    window.addEventListener('offline', onOffline);
    return () => {
      window.removeEventListener('online', onOnline);
      window.removeEventListener('offline', onOffline);
    };
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (themeMode === 'auto') root.removeAttribute('data-theme');
    else root.setAttribute('data-theme', themeMode);
  }, [themeMode]);

  const personalExamples = useMemo(
    () => buildConfirmedDataset(recordings, feedbackList),
    [recordings, feedbackList]
  );
  const activeSnapshot = useMemo(() => snapshots.find((s) => s.active), [snapshots]);
  const wellbeingAssessment = useMemo(() => evaluateWellbeingStatus(wellbeingLogs), [wellbeingLogs]);

  const safeDbWrite = async (fn: () => Promise<void>) => {
    try {
      setStorageWarning(null);
      await fn();
    } catch (err) {
      if (err instanceof DOMException && err.name === 'QuotaExceededError') {
        setStorageWarning(
          'Device storage quota reached. Switch to features-only mode in Profile or export & delete older recordings.'
        );
      } else {
        setStorageWarning(err instanceof Error ? err.message : 'Local storage error.');
      }
    }
  };

  const handleAnalyzeAudio = async (params: {
    samples: Float32Array;
    sampleRate: number;
    blob?: Blob;
    mimeType: string;
    ownerNote?: string;
    isLiveWindow?: boolean;
  }): Promise<{ interpretation: InterpretationRecord; latencyMs: number } | null> => {
    if (!profile || !memory) return null;

    const nowIso = new Date().toISOString();
    const recId = `rec-${Date.now()}`;
    const sessionId = `sess-${nowIso.slice(0, 13)}`; // hourly session grouping

    const out = await analyzeRecordingPipeline({
      samples: params.samples,
      sampleRate: params.sampleRate,
      profile,
      memory,
      personalSnapshot: activeSnapshot,
      personalExamples,
      ownerObservationNote: params.ownerNote,
      cameraContextNote: visualContextNote ?? undefined,
      timestampIso: nowIso,
      recordingId: recId,
    });

    setOfflineModelsReady(true);

    // During live window scanning, avoid storing non-cat noise/silence clutter
    if (params.isLiveWindow && !out.interpretation.isCatVocalization) {
      return null;
    }

    const audioBytes =
      profile.retainRawAudio && params.blob ? await params.blob.arrayBuffer() : undefined;

    const record: AudioRecordingRecord = {
      id: recId,
      profileId: profile.id,
      timestamp: nowIso,
      sessionId,
      durationSec: out.features.durationSec,
      sampleRate: 16000,
      mimeType: params.mimeType,
      audioBytes,
      signalQuality: out.signalQuality,
      acousticFeatures: out.features,
      yamnetEmbedding: out.yamnetEmbedding1024,
      yamnetTopClasses: out.yamnetTopClasses,
      retentionPreference: profile.retainRawAudio ? 'store' : 'features_only',
      playbackPermitted: false,
      manualLabel: out.interpretation.isCatVocalization ? out.interpretation.detectedVocalization : undefined,
    };

    const convMsg: ConversationMessage = {
      id: `msg-${recId}`,
      profileId: profile.id,
      timestamp: nowIso,
      sender: 'cat',
      recordingId: recId,
      interpretationId: out.interpretation.id,
      saved: false,
    };

    await safeDbWrite(async () => {
      await db.transaction('rw', [db.recordings, db.interpretations, db.conversations], async () => {
        await db.recordings.put(record);
        await db.interpretations.put(out.interpretation);
        await db.conversations.put(convMsg);
      });
    });

    await refreshAll();
    return { interpretation: out.interpretation, latencyMs: out.inferenceLatencyMs };
  };

  const handleFeedback = async (params: {
    recordingId: string;
    interpretationId: string;
    rating: FeedbackRating;
    observedBehaviorText?: string;
    observedContext?: BehavioralContext;
    confirmedVocalization?: VocalizationCategory;
  }) => {
    if (!profile) return;
    const rec = recordings.find((r) => r.id === params.recordingId);
    const interp = interpretations.find((i) => i.id === params.interpretationId);
    if (!rec || !interp) return;

    const confirmed =
      params.rating !== 'not_sure' &&
      params.observedContext !== undefined &&
      params.observedContext !== 'unknown_intention';

    const fb: FeedbackRecord = {
      id: `fb-${params.interpretationId}-${Date.now()}`,
      recordingId: params.recordingId,
      interpretationId: params.interpretationId,
      profileId: profile.id,
      timestamp: new Date().toISOString(),
      sessionId: rec.sessionId,
      originalHypothesis: interp.headline,
      rating: params.rating,
      observedBehaviorText: params.observedBehaviorText,
      observedContext: params.observedContext,
      confirmedVocalization: params.confirmedVocalization,
      confirmationStatus: confirmed ? 'confirmed_owner_example' : 'ambiguous_excluded',
    };

    await safeDbWrite(async () => {
      await db.feedback.put(fb);
      if (params.confirmedVocalization) {
        await db.recordings.update(rec.id, { manualLabel: params.confirmedVocalization });
      }
    });

    // Update personal model automatically when owner consents & confirms an example
    const nextRecs = await db.recordings.toArray();
    const nextFbs = await db.feedback.toArray();
    if (profile.allowPersonalTraining && confirmed) {
      const nextExamples = buildConfirmedDataset(nextRecs, nextFbs);
      if (nextExamples.length > 0) {
        await retrainWithExamples(nextExamples, nextRecs);
      }
    }
    await refreshAll();
  };

  const retrainWithExamples = async (
    examples = personalExamples,
    recsForProfile = recordings
  ) => {
    if (!profile) return;
    const baseF1 = 0.54;
    const snap = trainPersonalSnapshot(profile.id, examples, snapshots, baseF1);
    await safeDbWrite(async () => {
      await db.transaction('rw', [db.personalModels, db.profiles], async () => {
        for (const old of snapshots) {
          if (old.active) await db.personalModels.update(old.id, { active: false });
        }
        await db.personalModels.put(snap);

        // Summarize learned vocal traits honestly from recorded clips
        const catRecs = recsForProfile.filter((r) => r.acousticFeatures.f0MeanHz > 0);
        const traits: string[] = [];
        if (catRecs.length > 0) {
          const avgF0 =
            catRecs.reduce((a, r) => a + r.acousticFeatures.f0MeanHz, 0) / catRecs.length;
          const avgDur =
            catRecs.reduce((a, r) => a + r.acousticFeatures.durationSec, 0) / catRecs.length;
          traits.push(`Mean vocal pitch ${Math.round(avgF0)} Hz`);
          traits.push(`Typical call duration ${avgDur.toFixed(1)}s`);
        }
        const topCtx = Object.entries(snap.classCounts).sort((a, b) => b[1] - a[1])[0];
        const personality = topCtx ? [`Frequent confirmed context: ${topCtx[0].replace(/_/g, ' ')}`] : [];

        await db.profiles.update(profile.id, {
          vocalCharacteristics: traits,
          personalityTraits: personality,
          updatedAt: new Date().toISOString(),
        });
      });
    });
  };

  const handleRecordSituationClip = async (params: {
    samples: Float32Array;
    sampleRate: number;
    blob: Blob;
    mimeType: string;
    situationId: string;
    context: BehavioralContext;
    manualLabel: VocalizationCategory;
  }) => {
    if (!profile) return;
    const nowIso = new Date().toISOString();
    const recId = `train-${Date.now()}`;
    const sessionId = `train-${nowIso.slice(0, 13)}`;
    const y16k = normalizeToMono16k([params.samples], params.sampleRate);

    let embedding: number[] = [];
    let topClasses: Array<{ label: string; score: number }> = [];
    let features = analyzeAcoustics(y16k).features;
    let quality = analyzeAcoustics(y16k).signalQuality;

    try {
      const sessions = await loadOnnxModels(false);
      const analyzed = analyzeAcoustics(y16k, sessions.melMatrix);
      features = analyzed.features;
      quality = analyzed.signalQuality;
      const patchTensor = await import('onnxruntime-web/wasm').then(
        (ort) => new ort.Tensor('float32', analyzed.patches, [analyzed.numPatches, 96, 64])
      );
      const out = await sessions.yamnet.run({ mel_patches: patchTensor });
      const emData = out['embeddings']?.data as Float32Array;
      const emMean = new Array<number>(1024).fill(0);
      for (let p = 0; p < analyzed.numPatches; p++) {
        for (let d = 0; d < 1024; d++) emMean[d]! += emData[p * 1024 + d]!;
      }
      embedding = emMean.map((v) => v / analyzed.numPatches);
      topClasses = [{ label: `Owner tagged: ${params.manualLabel}`, score: 1 }];
    } catch {
      // Allow storing features even if ONNX fails offline
    }

    const isGentle = !['hiss', 'growl', 'yowl'].includes(params.manualLabel);
    const audioBytes = profile.retainRawAudio ? await params.blob.arrayBuffer() : undefined;
    const rec: AudioRecordingRecord = {
      id: recId,
      profileId: profile.id,
      timestamp: nowIso,
      sessionId,
      durationSec: features.durationSec,
      sampleRate: 16000,
      mimeType: params.mimeType,
      audioBytes,
      signalQuality: quality,
      acousticFeatures: features,
      yamnetEmbedding: embedding,
      yamnetTopClasses: topClasses,
      retentionPreference: profile.retainRawAudio ? 'store' : 'features_only',
      playbackPermitted: isGentle,
      suggestedTrainingSituation: params.situationId,
      manualLabel: params.manualLabel,
      ownerContextTag: params.context,
    };

    await safeDbWrite(async () => {
      await db.recordings.put(rec);
    });
    await refreshAll();
  };

  const handleSendMessageToCat = async (message: string, rec: CueRecommendation) => {
    if (!profile) return;
    const msg: ConversationMessage = {
      id: `owner-${Date.now()}`,
      profileId: profile.id,
      timestamp: new Date().toISOString(),
      sender: 'owner',
      writtenMessage: message,
      audioCue: {
        cueId: rec.cueId,
        label: rec.cueLabel,
        intentCategory: rec.intentCategory,
        mode: rec.mode,
        bimodalGuidance: rec.bimodalGuidance,
        cueUrl: rec.cueUrl,
        synthPreset: rec.synthPreset,
      },
      saved: false,
    };
    await safeDbWrite(async () => {
      await db.conversations.put(msg);
    });
    await refreshAll();
  };

  if (loadingDb || !profile || !memory) {
    return (
      <div className="flex min-h-dvh items-center justify-center bg-[var(--bg-primary)] text-sm text-[var(--text-secondary)]">
        Initializing CatTalk AI local workspace...
      </div>
    );
  }

  const ownerPlaybackClips = recordings.filter(
    (r) => r.playbackPermitted && hasStoredAudio(r) && !['hiss', 'growl', 'yowl'].includes(r.manualLabel ?? '')
  );
  void getRecordingBlob;

  return (
    <div className="min-h-dvh bg-[var(--bg-primary)] text-[var(--text-primary)]">
      {/* Subtle Ambient Warm Backdrop */}
      <div className="pointer-events-none fixed inset-x-0 top-0 -z-10 h-80 bg-gradient-to-b from-[var(--accent-lavender-soft)]/55 via-[var(--accent-pink-soft)]/25 to-transparent" />

      {/* Top Mobile Header */}
      <header className="safe-top mx-auto flex max-w-lg items-center justify-between px-4 pb-2">
        <div>
          <h1 className="text-xl font-bold tracking-tight">CatTalk AI</h1>
          <p className="text-xs text-[var(--text-secondary)]">Understand her world. Speak her way.</p>
        </div>
        {!isOnline && (
          <span className="inline-flex items-center gap-1 rounded-full bg-[var(--bg-soft)] px-2.5 py-1 text-[11px] font-medium text-[var(--text-secondary)]">
            <WifiOff className="h-3.5 w-3.5" />
            Offline
          </span>
        )}
      </header>

      {storageWarning && (
        <div className="mx-auto max-w-lg px-4 pb-2">
          <div className="rounded-2xl bg-amber-500/15 p-3 text-xs text-amber-800 dark:text-amber-200">
            {storageWarning}
          </div>
        </div>
      )}

      {/* Main Content Container */}
      <main className="mx-auto max-w-lg px-4 pb-28 pt-2">
        {tab === 'home' && (
          <HomePage
            profile={profile}
            latestRecording={recordings[0]}
            latestInterpretation={interpretations[0]}
            feedbackList={feedbackList}
            personalClipCount={personalExamples.length}
            urgentSafetyMessages={wellbeingAssessment.urgentMessages}
            visualContextNote={visualContextNote}
            onAnalyzeAudio={handleAnalyzeAudio}
            onFeedback={handleFeedback}
            onSendMessageToCat={handleSendMessageToCat}
            onToggleDistressPause={async (paused) => {
              await db.profiles.update(profile.id, {
                playbackDistressPaused: paused,
                updatedAt: new Date().toISOString(),
              });
              await refreshAll();
            }}
            onNavigateProfile={() => setTab('profile')}
            onNavigateWellbeing={() => setTab('insights')}
            ownerPlaybackClips={ownerPlaybackClips}
          />
        )}

        {tab === 'conversation' && (
          <ConversationPage
            profile={profile}
            messages={messages}
            recordings={recordings}
            interpretations={interpretations}
            feedbackList={feedbackList}
            onToggleSave={async (id, saved) => {
              await db.conversations.update(id, { saved });
              await refreshAll();
            }}
            onDeleteMessage={async (id) => {
              await db.conversations.delete(id);
              await refreshAll();
            }}
            onFeedback={handleFeedback}
          />
        )}

        {tab === 'learn' && (
          <LearnPage
            profile={profile}
            recordings={recordings}
            feedbackList={feedbackList}
            snapshots={snapshots}
            onRecordSituationClip={handleRecordSituationClip}
            onRetrainPersonalModel={async () => {
              await retrainWithExamples();
              await refreshAll();
            }}
            onRollbackPersonalModel={async (snapId) => {
              await db.transaction('rw', db.personalModels, async () => {
                for (const s of snapshots) {
                  await db.personalModels.update(s.id, { active: s.id === snapId });
                }
              });
              await refreshAll();
            }}
            onResetPersonalModels={async () => {
              await db.personalModels.clear();
              await db.profiles.update(profile.id, {
                vocalCharacteristics: [],
                personalityTraits: [],
                updatedAt: new Date().toISOString(),
              });
              await refreshAll();
            }}
            onTogglePlaybackPermitted={async (id, permitted) => {
              await db.recordings.update(id, { playbackPermitted: permitted });
              await refreshAll();
            }}
            onDeleteRecording={async (id) => {
              await db.recordings.delete(id);
              await refreshAll();
            }}
            onApplyVisualObservation={(obs: VisualObservationSummary) => {
              setVisualContextNote(obs.summaryText);
              setTab('home');
            }}
          />
        )}

        {tab === 'insights' && (
          <InsightsPage
            interpretations={interpretations}
            feedbackList={feedbackList}
            wellbeingLogs={wellbeingLogs}
            manifest={manifest}
            onSaveWellbeingLog={async (logData) => {
              const log: WellbeingLog = {
                ...logData,
                id: `wb-${Date.now()}`,
                profileId: profile.id,
                timestamp: new Date().toISOString(),
              };
              await safeDbWrite(async () => {
                await db.wellbeingLogs.put(log);
              });
              await refreshAll();
            }}
          />
        )}

        {tab === 'profile' && (
          <ProfilePage
            profile={profile}
            memory={memory}
            themeMode={themeMode}
            offlineModelsReady={offlineModelsReady}
            onChangeTheme={setThemeMode}
            onSaveProfile={async (updated) => {
              await safeDbWrite(async () => {
                await db.profiles.put(updated);
              });
              await refreshAll();
            }}
            onSaveMemory={async (updated) => {
              await safeDbWrite(async () => {
                await db.memories.put(updated);
              });
              await refreshAll();
            }}
            onDeleteAllData={async () => {
              await deleteAllLocalData();
              setVisualContextNote(null);
              await refreshAll();
            }}
          />
        )}
      </main>

      {/* Bottom 5-Tab Mobile Navigation Bar */}
      <nav
        aria-label="Primary navigation"
        className="glass-panel safe-bottom fixed inset-x-0 bottom-0 z-30 mx-auto max-w-lg rounded-t-3xl border-b-0 px-2 pt-1.5"
      >
        <div className="grid grid-cols-5">
          {(
            [
              { id: 'home', label: 'Home', Icon: Home },
              { id: 'conversation', label: 'Conversation', Icon: MessageCircleHeart },
              { id: 'learn', label: 'Learn', Icon: BookOpenCheck },
              { id: 'insights', label: 'Insights', Icon: BarChart2 },
              { id: 'profile', label: 'Profile', Icon: UserRound },
            ] as const
          ).map(({ id, label, Icon }) => {
            const active = tab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                aria-current={active ? 'page' : undefined}
                className={`flex min-h-[52px] flex-col items-center justify-center gap-0.5 rounded-2xl text-[11px] font-medium transition ${
                  active ? 'text-[var(--accent-lavender)]' : 'text-[var(--text-secondary)]'
                }`}
              >
                <Icon className={`h-5 w-5 ${active ? 'stroke-[2.4]' : ''}`} />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </nav>
    </div>
  );
}

export default App;
