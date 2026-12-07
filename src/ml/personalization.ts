import type {
  AudioRecordingRecord,
  BehavioralContext,
  FeedbackRecord,
  PersonalModelSnapshot,
  VocalizationCategory,
} from '../types/domain';

export function l2Normalize(vec: number[]): number[] {
  let norm = 0;
  for (let i = 0; i < vec.length; i++) norm += vec[i]! * vec[i]!;
  const inv = 1 / Math.sqrt(norm + 1e-12);
  return vec.map((v) => v * inv);
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const n = Math.min(a.length, b.length);
  if (n === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < n; i++) {
    const x = a[i]!;
    const y = b[i]!;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / (Math.sqrt(na + 1e-12) * Math.sqrt(nb + 1e-12));
}

export interface ConfirmedPersonalExample {
  recordingId: string;
  sessionId: string;
  embedding: number[];
  context: BehavioralContext;
  vocalization?: VocalizationCategory;
  timestamp: string;
}

/**
 * Extract ONLY genuinely owner-confirmed learning examples.
 * NEVER trains on unconfirmed model guesses or 'not_sure' feedback.
 */
export function buildConfirmedDataset(
  recordings: AudioRecordingRecord[],
  feedback: FeedbackRecord[]
): ConfirmedPersonalExample[] {
  const recMap = new Map(recordings.map((r) => [r.id, r]));
  const latestFeedbackByRec = new Map<string, FeedbackRecord>();

  for (const fb of feedback) {
    const prev = latestFeedbackByRec.get(fb.recordingId);
    if (!prev || fb.timestamp > prev.timestamp) {
      latestFeedbackByRec.set(fb.recordingId, fb);
    }
  }

  const examples: ConfirmedPersonalExample[] = [];
  for (const fb of latestFeedbackByRec.values()) {
    if (fb.confirmationStatus !== 'confirmed_owner_example') continue;
    if (fb.rating === 'not_sure') continue;
    if (!fb.observedContext || fb.observedContext === 'unknown_intention') continue;
    const rec = recMap.get(fb.recordingId);
    if (!rec || rec.yamnetEmbedding.length === 0) continue;

    examples.push({
      recordingId: rec.id,
      sessionId: rec.sessionId,
      embedding: l2Normalize(rec.yamnetEmbedding),
      context: fb.observedContext,
      vocalization: fb.confirmedVocalization ?? rec.manualLabel,
      timestamp: rec.timestamp,
    });
  }

  // Also include explicitly labeled recordings collected inside "Learn Her Language"
  for (const rec of recordings) {
    if (latestFeedbackByRec.has(rec.id)) continue;
    if (!rec.ownerContextTag && !rec.manualLabel) continue;
    if (rec.yamnetEmbedding.length === 0) continue;
    const ctx = rec.ownerContextTag as BehavioralContext | undefined;
    if (ctx && ctx !== 'unknown_intention') {
      examples.push({
        recordingId: rec.id,
        sessionId: rec.sessionId,
        embedding: l2Normalize(rec.yamnetEmbedding),
        context: ctx,
        vocalization: rec.manualLabel,
        timestamp: rec.timestamp,
      });
    }
  }

  return examples;
}

/**
 * Compute regularized prototype centroids & honest leave-one-session-out personal validation.
 * Protects against overfitting to a single recording session.
 */
export function trainPersonalSnapshot(
  profileId: string,
  examples: ConfirmedPersonalExample[],
  previousSnapshots: PersonalModelSnapshot[],
  baselineMacroF1: number
): PersonalModelSnapshot {
  const classCounts: Record<string, number> = {};
  const sums: Record<string, number[]> = {};
  const sessions = new Set<string>();

  for (const ex of examples) {
    sessions.add(ex.sessionId);
    classCounts[ex.context] = (classCounts[ex.context] ?? 0) + 1;
    let acc = sums[ex.context];
    if (!acc) {
      acc = new Array<number>(ex.embedding.length).fill(0);
      sums[ex.context] = acc;
    }
    for (let i = 0; i < ex.embedding.length; i++) {
      acc[i]! += ex.embedding[i]!;
    }
  }

  const centroids: Record<string, number[]> = {};
  for (const [ctx, sumVec] of Object.entries(sums)) {
    centroids[ctx] = l2Normalize(sumVec);
  }

  // Honest Leave-One-Session-Out evaluation (only when >= 2 sessions and >= 2 contexts exist)
  let losoAcc: number | null = null;
  let evaluatedCount = 0;
  if (sessions.size >= 2 && Object.keys(classCounts).length >= 2) {
    let correct = 0;
    for (const heldOutSess of sessions) {
      const testEx = examples.filter((e) => e.sessionId === heldOutSess);
      const trainEx = examples.filter((e) => e.sessionId !== heldOutSess);
      if (trainEx.length === 0) continue;

      const trainSums: Record<string, number[]> = {};
      for (const ex of trainEx) {
        let acc = trainSums[ex.context];
        if (!acc) {
          acc = new Array<number>(ex.embedding.length).fill(0);
          trainSums[ex.context] = acc;
        }
        for (let i = 0; i < ex.embedding.length; i++) acc[i]! += ex.embedding[i]!;
      }
      const trainCentroids: Record<string, number[]> = {};
      for (const [c, v] of Object.entries(trainSums)) trainCentroids[c] = l2Normalize(v);

      for (const ex of testEx) {
        if (!trainCentroids[ex.context]) continue; // cannot evaluate class unseen in remaining sessions
        let bestCtx = '';
        let bestSim = -Infinity;
        for (const [c, cent] of Object.entries(trainCentroids)) {
          const sim = cosineSimilarity(ex.embedding, cent);
          if (sim > bestSim) {
            bestSim = sim;
            bestCtx = c;
          }
        }
        evaluatedCount++;
        if (bestCtx === ex.context) correct++;
      }
    }
    if (evaluatedCount > 0) {
      losoAcc = Number((correct / evaluatedCount).toFixed(4));
    }
  }

  const nextVersion =
    previousSnapshots.length > 0 ? Math.max(...previousSnapshots.map((s) => s.version)) + 1 : 1;

  return {
    id: `pmodel-v${nextVersion}-${Date.now()}`,
    profileId,
    version: nextVersion,
    createdAt: new Date().toISOString(),
    exampleCount: examples.length,
    sessionCount: sessions.size,
    classCounts,
    centroids,
    leaveOneSessionOutAccuracy: losoAcc,
    evaluatedExamples: evaluatedCount,
    baselineMacroF1,
    active: true,
  };
}

/**
 * Score a new recording against the active personal prototype centroids + nearest neighbors.
 */
export function queryPersonalSimilarity(
  embedding: number[],
  snapshot: PersonalModelSnapshot | undefined,
  examples: ConfirmedPersonalExample[]
): {
  matchedExamples: number;
  topContext?: BehavioralContext;
  cosineSimilarity: number;
  rankedPersonalScores: Array<{ context: BehavioralContext; similarity: number }>;
} {
  if (!snapshot || Object.keys(snapshot.centroids).length === 0 || embedding.length === 0) {
    return {
      matchedExamples: 0,
      cosineSimilarity: 0,
      rankedPersonalScores: [],
    };
  }

  const normEmb = l2Normalize(embedding);
  const scores: Array<{ context: BehavioralContext; similarity: number }> = [];

  for (const [ctx, centroid] of Object.entries(snapshot.centroids)) {
    const simCentroid = cosineSimilarity(normEmb, centroid);
    // Also check k=3 nearest confirmed examples in that class for localized nuance
    const classSims = examples
      .filter((e) => e.context === ctx)
      .map((e) => cosineSimilarity(normEmb, e.embedding))
      .sort((a, b) => b - a)
      .slice(0, 3);
    const knnSim = classSims.length ? classSims.reduce((a, b) => a + b, 0) / classSims.length : simCentroid;
    const blended = 0.55 * simCentroid + 0.45 * knnSim;
    scores.push({ context: ctx as BehavioralContext, similarity: Number(blended.toFixed(4)) });
  }

  scores.sort((a, b) => b.similarity - a.similarity);
  const top = scores[0];
  return {
    matchedExamples: examples.length,
    topContext: top && top.similarity >= 0.55 ? top.context : undefined,
    cosineSimilarity: top ? top.similarity : 0,
    rankedPersonalScores: scores,
  };
}
