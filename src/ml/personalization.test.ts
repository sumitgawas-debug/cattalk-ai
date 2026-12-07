import { describe, expect, it } from 'vitest';
import { analyzeAcoustics } from '../audio/dsp';
import { buildConfirmedDataset, queryPersonalSimilarity, trainPersonalSnapshot } from './personalization';
import type { AudioRecordingRecord, FeedbackRecord } from '../types/domain';

function mockEmbedding(seedVal: number, dim = 1024): number[] {
  const v = new Array<number>(dim).fill(0);
  v[seedVal % dim] = 1;
  v[(seedVal + 7) % dim] = 0.6;
  return v;
}

function makeRec(id: string, sessionId: string, embSeed: number): AudioRecordingRecord {
  const { features, signalQuality } = analyzeAcoustics(new Float32Array(16000));
  return {
    id,
    profileId: 'default-scottish-fold',
    timestamp: new Date().toISOString(),
    sessionId,
    durationSec: 1.0,
    sampleRate: 16000,
    mimeType: 'audio/wav',
    signalQuality,
    acousticFeatures: features,
    yamnetEmbedding: mockEmbedding(embSeed),
    yamnetTopClasses: [{ label: 'Meow', score: 0.9 }],
    retentionPreference: 'features_only',
    playbackPermitted: false,
  };
}

describe('Personalized Learning Engine (Stage D)', () => {
  it('excludes unconfirmed / not_sure predictions and never trains on model guesses alone', () => {
    const recs = [makeRec('r1', 's1', 10), makeRec('r2', 's1', 20)];
    const fbs: FeedbackRecord[] = [
      {
        id: 'fb1',
        recordingId: 'r1',
        interpretationId: 'i1',
        profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T01:00:00Z',
        sessionId: 's1',
        originalHypothesis: 'Food',
        rating: 'not_sure',
        observedContext: 'waiting_for_food',
        confirmationStatus: 'ambiguous_excluded',
      },
      {
        id: 'fb2',
        recordingId: 'r2',
        interpretationId: 'i2',
        profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T01:01:00Z',
        sessionId: 's1',
        originalHypothesis: 'Food',
        rating: 'incorrect',
        observedContext: 'play_solicitation',
        confirmationStatus: 'confirmed_owner_example',
      },
    ];

    const dataset = buildConfirmedDataset(recs, fbs);
    expect(dataset.length).toBe(1);
    expect(dataset[0]!.recordingId).toBe('r2');
    expect(dataset[0]!.context).toBe('play_solicitation');
  });

  it('computes Leave-One-Session-Out accuracy cleanly across multiple distinct sessions', () => {
    const recs = [
      makeRec('f1', 'sess-1', 5),
      makeRec('f2', 'sess-2', 5),
      makeRec('p1', 'sess-1', 200),
      makeRec('p2', 'sess-2', 200),
    ];
    const fbs: FeedbackRecord[] = [
      {
        id: 'fb-f1', recordingId: 'f1', interpretationId: 'i-f1', profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T01:00:00Z', sessionId: 'sess-1', originalHypothesis: 'Food',
        rating: 'correct', observedContext: 'waiting_for_food', confirmationStatus: 'confirmed_owner_example',
      },
      {
        id: 'fb-f2', recordingId: 'f2', interpretationId: 'i-f2', profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T02:00:00Z', sessionId: 'sess-2', originalHypothesis: 'Food',
        rating: 'correct', observedContext: 'waiting_for_food', confirmationStatus: 'confirmed_owner_example',
      },
      {
        id: 'fb-p1', recordingId: 'p1', interpretationId: 'i-p1', profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T01:05:00Z', sessionId: 'sess-1', originalHypothesis: 'Play',
        rating: 'incorrect', observedContext: 'play_solicitation', confirmationStatus: 'confirmed_owner_example',
      },
      {
        id: 'fb-p2', recordingId: 'p2', interpretationId: 'i-p2', profileId: 'default-scottish-fold',
        timestamp: '2026-12-08T02:05:00Z', sessionId: 'sess-2', originalHypothesis: 'Play',
        rating: 'correct', observedContext: 'play_solicitation', confirmationStatus: 'confirmed_owner_example',
      },
    ];

    const examples = buildConfirmedDataset(recs, fbs);
    const snap = trainPersonalSnapshot('default-scottish-fold', examples, [], 0.54);
    expect(snap.sessionCount).toBe(2);
    expect(snap.leaveOneSessionOutAccuracy).toBe(1.0);

    const match = queryPersonalSimilarity(mockEmbedding(5), snap, examples);
    expect(match.topContext).toBe('waiting_for_food');
    expect(match.cosineSimilarity).toBeGreaterThan(0.99);
  });
});
