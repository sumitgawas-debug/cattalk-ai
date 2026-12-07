import { analyzeAcoustics, computeYamnetPatches, normalizeToMono16k, padWaveformForYamnet } from '../audio/dsp';
import { BEHAVIORAL_VOCABULARY } from '../data/behavioralVocabulary';
import type {
  AcousticFeatures,
  BehavioralContext,
  BehavioralMemory,
  CatProfile,
  ContextHypothesis,
  EvidenceStrength,
  InterpretationRecord,
  PersonalModelSnapshot,
  SignalQuality,
  VocalizationCategory,
} from '../types/domain';
import { loadOnnxModels, runStageAAndBInference } from './onnxRuntime';
import { queryPersonalSimilarity, type ConfirmedPersonalExample } from './personalization';

export interface PipelineInput {
  samples: Float32Array;
  sampleRate: number;
  profile: CatProfile;
  memory: BehavioralMemory;
  personalSnapshot?: PersonalModelSnapshot;
  personalExamples: ConfirmedPersonalExample[];
  ownerObservationNote?: string;
  cameraContextNote?: string;
  timestampIso?: string;
  recordingId: string;
}

export interface PipelineOutput {
  interpretation: InterpretationRecord;
  features: AcousticFeatures;
  signalQuality: SignalQuality;
  yamnetEmbedding1024: number[];
  yamnetTopClasses: Array<{ label: string; score: number }>;
  inferenceLatencyMs: number;
  executionProvider: 'webgpu' | 'wasm';
}

const STAGE_A_LABELS: VocalizationCategory[] = [
  'meow',
  'purr',
  'human_speech',
  'background_noise',
  'silence',
];

const STAGE_B_CONTEXT_MAP: Array<{ index: number; context: BehavioralContext; label: string }> = [
  { index: 0, context: 'brushing_tactile', label: 'Brushing / close tactile interaction' },
  { index: 1, context: 'isolation_unfamiliar', label: 'Isolation / unfamiliar separation concern' },
  { index: 2, context: 'waiting_for_food', label: 'Food anticipation' },
];

const IDX_SPEECH = 0;
const IDX_CAT = 76;
const IDX_PURR = 77;
const IDX_MEOW = 78;
const IDX_HISS = 79;
const IDX_CATERWAUL = 80;
const IDX_GROWLING = 74;

function parseTimeToMinutes(hhmm: string): number | null {
  const m = /^(\d{1,2}):(\d{2})$/.exec(hhmm.trim());
  if (!m) return null;
  return Number(m[1]) * 60 + Number(m[2]);
}

function isNearRoutineTime(nowIso: string, scheduleTimes: string[], windowMinutes = 45): string | null {
  const d = new Date(nowIso);
  const nowMin = d.getHours() * 60 + d.getMinutes();
  for (const t of scheduleTimes) {
    const mins = parseTimeToMinutes(t);
    if (mins === null) continue;
    const diff = Math.min(Math.abs(nowMin - mins), 1440 - Math.abs(nowMin - mins));
    if (diff <= windowMinutes) return t;
  }
  return null;
}

function buildFixed192LogMel(y16k: Float32Array, melMatrix: Float32Array): Float32Array {
  const padded = padWaveformForYamnet(y16k);
  const { logMelFrames } = computeYamnetPatches(padded, melMatrix);
  const out = new Float32Array(192 * 64);
  if (logMelFrames.length >= 192) {
    let bestStart = 0;
    let bestE = -Infinity;
    const frameE = logMelFrames.map((f) => f.reduce((a, b) => a + b, 0) / 64);
    for (let s = 0; s <= frameE.length - 192; s++) {
      let sum = 0;
      for (let i = 0; i < 192; i++) sum += frameE[s + i]!;
      if (sum > bestE) {
        bestE = sum;
        bestStart = s;
      }
    }
    for (let t = 0; t < 192; t++) {
      out.set(logMelFrames[bestStart + t]!, t * 64);
    }
  } else {
    let minVal = 0;
    for (const row of logMelFrames) {
      for (const v of row) if (v < minVal) minVal = v;
    }
    out.fill(minVal);
    for (let t = 0; t < logMelFrames.length; t++) {
      out.set(logMelFrames[t]!, t * 64);
    }
  }
  return out;
}

/**
 * Full 6-Stage Feline Acoustic & Multimodal Behavioral Interpretation Pipeline.
 * Never fabricates confidence scores or forces literal translations.
 */
export async function analyzeRecordingPipeline(input: PipelineInput): Promise<PipelineOutput> {
  const nowIso = input.timestampIso ?? new Date().toISOString();
  const sessions = await loadOnnxModels(false);
  const y16k = normalizeToMono16k([input.samples], input.sampleRate);
  const { dspVector46, features, signalQuality, patches, numPatches } = analyzeAcoustics(
    y16k,
    sessions.melMatrix
  );

  // Fast Silence Guard before heavy inference if signal is virtually dead
  if (features.rmsMean < 0.0012 || features.durationSec < 0.15) {
    return {
      features,
      signalQuality,
      yamnetEmbedding1024: [],
      yamnetTopClasses: [{ label: 'Silence', score: 1 }],
      inferenceLatencyMs: 2,
      executionProvider: sessions.executionProvider,
      interpretation: {
        id: `interp-${input.recordingId}`,
        recordingId: input.recordingId,
        profileId: input.profile.id,
        timestamp: nowIso,
        detectedVocalization: 'silence',
        epistemicStatus: 'acoustically_recognized',
        headline: 'No vocalization detected (quiet room floor).',
        observedSound: `Silence / minimal energy (${features.durationSec.toFixed(1)}s).`,
        rankedHypotheses: [],
        evidenceBullets: ['Signal RMS was below the acoustic detection floor.'],
        suggestedResponse: 'Move closer or start listening when she begins vocalizing.',
        learningStatus: 'Skipped — silence recordings are not used for personalization.',
        modelVersion: 'cattalk-stage-a-v1',
        evidenceStrength: 'insufficient',
        uncertaintyReasons: ['Acoustic signal below minimum vocalization threshold.'],
        safetyFlags: [],
        abstained: true,
        isCatVocalization: false,
      },
    };
  }

  const logMel192 = buildFixed192LogMel(y16k, sessions.melMatrix);
  const inf = await runStageAAndBInference(sessions, patches, numPatches, dspVector46, logMel192);

  // Extract Top-5 AudioSet tags from YAMNet
  const scoredIndices = Array.from({ length: 521 }, (_, i) => ({
    label: sessions.classMap[i] ?? `Class ${i}`,
    score: Number((inf.yamnetMeanScores521[i] ?? 0).toFixed(3)),
  }))
    .sort((a, b) => b.score - a.score)
    .slice(0, 5);

  // Stage A Decision + OOD / Speech / Noise Gate
  const probsA = Array.from(inf.stageAProbs5);
  let topAIdx = 0;
  for (let i = 1; i < probsA.length; i++) {
    if ((probsA[i] ?? 0) > (probsA[topAIdx] ?? 0)) topAIdx = i;
  }
  const topAProb = probsA[topAIdx] ?? 0;
  let detectedVoc: VocalizationCategory = STAGE_A_LABELS[topAIdx] ?? 'unknown_sound';

  const yamnetCatMax = Math.max(inf.yamnetMaxScores521[IDX_CAT] ?? 0, inf.yamnetMaxScores521[IDX_MEOW] ?? 0, inf.yamnetMaxScores521[IDX_PURR] ?? 0);
  const yamnetSpeech = inf.yamnetMeanScores521[IDX_SPEECH] ?? 0;

  // Experimental AudioSet probe check for rare vocalizations (flagged transparently!)
  const yowlScore = inf.yamnetMaxScores521[IDX_CATERWAUL] ?? 0;
  const growlScore = inf.yamnetMaxScores521[IDX_GROWLING] ?? 0;
  const hissScore = inf.yamnetMaxScores521[IDX_HISS] ?? 0;

  // Out-of-distribution / low-confidence gate
  if (topAProb < 0.45) {
    if (yamnetCatMax >= 0.35) detectedVoc = 'other_vocalization';
    else if (yamnetSpeech >= 0.4) detectedVoc = 'human_speech';
    else detectedVoc = 'unknown_sound';
  }

  // Stage F Early Rejection for non-cat audio (Human Speech / Background Noise / Silence / Unknown)
  if (
    detectedVoc === 'human_speech' ||
    detectedVoc === 'background_noise' ||
    detectedVoc === 'silence' ||
    detectedVoc === 'unknown_sound'
  ) {
    const labelMap: Record<string, string> = {
      human_speech: 'Human speech detected — ignored from feline interpretation.',
      background_noise: 'Household or background noise detected (not classified as your cat).',
      silence: 'Low ambient sound / silence detected.',
      unknown_sound: 'Unrecognized sound (insufficient feline acoustic evidence).',
    };
    return {
      features,
      signalQuality,
      yamnetEmbedding1024: Array.from(inf.yamnetEmbMean1024),
      yamnetTopClasses: scoredIndices,
      inferenceLatencyMs: inf.inferenceLatencyMs,
      executionProvider: sessions.executionProvider,
      interpretation: {
        id: `interp-${input.recordingId}`,
        recordingId: input.recordingId,
        profileId: input.profile.id,
        timestamp: nowIso,
        detectedVocalization: detectedVoc,
        epistemicStatus: 'acoustically_recognized',
        headline: labelMap[detectedVoc] ?? 'Non-feline sound detected.',
        observedSound: `${detectedVoc.replace('_', ' ')} (${features.durationSec.toFixed(1)}s, SNR ${signalQuality.snrDb} dB).`,
        rankedHypotheses: [],
        evidenceBullets: [
          `Stage A acoustic gate classified this clip as "${detectedVoc.replace('_', ' ')}" (calibrated model score ${(topAProb * 100).toFixed(0)}%).`,
          `Top AudioSet acoustic match: ${scoredIndices[0]?.label ?? 'Unknown'} (${((scoredIndices[0]?.score ?? 0) * 100).toFixed(0)}%).`,
        ],
        suggestedResponse:
          detectedVoc === 'human_speech'
            ? 'Human voices are filtered out automatically so they do not pollute her personal profile.'
            : 'If your cat actually vocalized beneath background noise, try recording closer when the room is quieter.',
        learningStatus: 'Excluded from feline profile learning.',
        modelVersion: 'cattalk-stage-a-v1',
        evidenceStrength: topAProb >= 0.7 ? 'strong' : 'moderate',
        uncertaintyReasons:
          detectedVoc === 'unknown_sound'
            ? ['Sound did not match validated feline, speech, or household profiles with sufficient margin.']
            : [],
        safetyFlags: [],
        abstained: true,
        isCatVocalization: false,
      },
    };
  }

  // It passed Stage A as a feline sound (`meow`, `purr`, or `other_vocalization`)!
  const embList = Array.from(inf.yamnetEmbMean1024);
  const personalMatch = queryPersonalSimilarity(embList, input.personalSnapshot, input.personalExamples);

  // Stage B calibrated probabilities (validated ONLY for meow contexts in CatMeows)
  const probsB = Array.from(inf.stageBProbs3);
  const rankedHypotheses: ContextHypothesis[] = [];
  const evidenceBullets: string[] = [];
  const uncertaintyReasons: string[] = [];
  const safetyFlags: string[] = [];

  const eventPhrase =
    features.eventCount > 1
      ? `${features.eventCount} sequential ${detectedVoc} vocalizations`
      : `Single ${detectedVoc} (${features.durationSec.toFixed(1)}s)`;

  const pitchPhrase =
    features.f0MeanHz > 0
      ? `${features.prosodicContourLabel} pitch contour (F0 mean ${features.f0MeanHz.toFixed(0)} Hz)`
      : `mostly unvoiced / low-frequency modulation`;

  evidenceBullets.push(`${eventPhrase} with ${pitchPhrase}.`);

  // Check Purr-specific scientific nuance (Section 08: never infer happiness solely from purring!)
  if (detectedVoc === 'purr') {
    evidenceBullets.push(
      `Strong 20–55 Hz purr modulation (${(features.purrModulationRatio * 100).toFixed(0)}% envelope energy) + AudioSet Purr signal (${((inf.yamnetMaxScores521[IDX_PURR] ?? 0) * 100).toFixed(0)}%).`
    );
    safetyFlags.push('purr_ambiguity_notice');
    rankedHypotheses.push({
      context: 'relaxation',
      label: BEHAVIORAL_VOCABULARY.relaxation.label,
      epistemicLevel: 'context_hypothesis',
      supportNote:
        'Purring commonly occurs during resting/social closeness, but cats also purr when hungry, anxious, or self-soothing discomfort. Check body posture.',
    });
    const nearMeal = isNearRoutineTime(nowIso, input.memory.feedingTimes);
    if (nearMeal) {
      rankedHypotheses.push({
        context: 'waiting_for_food',
        label: 'Solicitation purr near feeding time',
        epistemicLevel: 'context_hypothesis',
        supportNote: `Occurred near configured feeding time (${nearMeal}).`,
      });
    }
  } else {
    // Meow / Other feline vocalization: inspect Stage B CatMeows calibrated probabilities
    const sortedB = STAGE_B_CONTEXT_MAP.map((item) => ({
      ...item,
      prob: probsB[item.index] ?? 0,
    })).sort((a, b) => b.prob - a.prob);

    const bestB = sortedB[0]!;
    const secondB = sortedB[1]!;
    const marginB = bestB.prob - secondB.prob;

    // Only include Stage B probabilities when calibrated & above margin, and mark CatMeows provenance honestly
    for (const item of sortedB) {
      if (item.prob >= 0.28) {
        rankedHypotheses.push({
          context: item.context,
          label: item.label,
          epistemicLevel: 'experimentally_supported_context',
          calibratedProbability: Number(item.prob.toFixed(3)),
          supportNote: `Calibrated Stage B CatMeows model estimate (${(item.prob * 100).toFixed(0)}%; trained on 21 Maine Coon & European Shorthair cats).`,
        });
      }
    }

    if (marginB < 0.14 || bestB.prob < 0.45) {
      uncertaintyReasons.push(
        'Acoustic context separation is modest across baseline contexts; household routine and body posture help narrow intent.'
      );
    }
  }

  // Stage D: Personal Cat Similarity Override / Augmentation
  if (personalMatch.topContext && personalMatch.cosineSimilarity >= 0.68) {
    const pDef = BEHAVIORAL_VOCABULARY[personalMatch.topContext];
    const existingIdx = rankedHypotheses.findIndex((h) => h.context === personalMatch.topContext);
    const personalHyp: ContextHypothesis = {
      context: personalMatch.topContext,
      label: pDef.label,
      epistemicLevel: 'owner_confirmed_personalized',
      supportNote: `Strong acoustic match (cosine similarity ${personalMatch.cosineSimilarity.toFixed(2)}) with your confirmed recordings of her.`,
    };
    if (existingIdx >= 0) {
      rankedHypotheses.splice(existingIdx, 1);
    }
    rankedHypotheses.unshift(personalHyp);
    evidenceBullets.push(
      `Matches previous owner-confirmed "${pDef.label}" recordings (similarity ${personalMatch.cosineSimilarity.toFixed(2)} across ${personalMatch.matchedExamples} personal examples).`
    );
  }

  // Stage E: Behavioral Memory & Routine Context Integration (never sole determinant!)
  const mealHit = isNearRoutineTime(nowIso, input.memory.feedingTimes);
  if (mealHit) {
    evidenceBullets.push(`Recorded near her usual feeding time (${mealHit}).`);
  }
  const playHit = isNearRoutineTime(nowIso, input.memory.playPeriods);
  if (playHit) {
    evidenceBullets.push(`Recorded near her usual play period (${playHit}).`);
  }
  if (input.ownerObservationNote?.trim()) {
    evidenceBullets.push(`Owner observation: ${input.ownerObservationNote.trim()}`);
  }
  if (input.cameraContextNote?.trim()) {
    evidenceBullets.push(`Visual observation note: ${input.cameraContextNote.trim()}`);
  }

  // Experimental probe flags (honest annotation if intense yowl/growl/hiss AudioSet energy appears)
  if (yowlScore > 0.55) {
    evidenceBullets.push(`Note: AudioSet Caterwaul/Yowl probe signal elevated (${(yowlScore * 100).toFixed(0)}%, experimental).`);
    if (input.profile.spayedStatus === 'intact') {
      rankedHypotheses.push({
        context: 'reproductive_calling',
        label: BEHAVIORAL_VOCABULARY.reproductive_calling.label,
        epistemicLevel: 'context_hypothesis',
        supportNote: 'Profile marks her as intact; prolonged yowls can occur during estrus.',
      });
    }
  }
  if (growlScore > 0.55 || hissScore > 0.55) {
    safetyFlags.push('defensive_vocal_probe');
    evidenceBullets.push('Elevated defensive acoustic energy detected (experimental AudioSet probe); give her calm space.');
  }

  // Stage F: Uncertainty & Quality Gate
  if (signalQuality.qualityTier === 'poor') {
    uncertaintyReasons.push(...signalQuality.issues);
  }
  if (detectedVoc === 'other_vocalization') {
    uncertaintyReasons.push('Feline vocalization detected, but subtype does not cleanly match validated Meow or Purr models.');
  }

  const topHyp = rankedHypotheses[0];
  const hasPersonalMatch = topHyp?.epistemicLevel === 'owner_confirmed_personalized';
  const hasConfidentStageB =
    topHyp?.calibratedProbability !== undefined && topHyp.calibratedProbability >= 0.48 && signalQuality.qualityTier !== 'poor';

  const shouldAbstain =
    signalQuality.qualityTier === 'poor' ||
    (!hasPersonalMatch && !hasConfidentStageB && detectedVoc !== 'purr');

  let evidenceStrength: EvidenceStrength = 'moderate';
  if (shouldAbstain) evidenceStrength = signalQuality.qualityTier === 'poor' ? 'insufficient' : 'weak';
  else if (hasPersonalMatch || (topHyp?.calibratedProbability ?? 0) >= 0.65) evidenceStrength = 'strong';

  const headline = shouldAbstain
    ? 'Her meaning is unclear. Observe her behavior or provide more context.'
    : topHyp
      ? BEHAVIORAL_VOCABULARY[topHyp.context].headlineTemplate
      : 'Her meaning is unclear. Observe her behavior or provide more context.';

  const suggestedResponse = shouldAbstain
    ? BEHAVIORAL_VOCABULARY.unknown_intention.suggestedResponse
    : topHyp
      ? BEHAVIORAL_VOCABULARY[topHyp.context].suggestedResponse
      : BEHAVIORAL_VOCABULARY.unknown_intention.suggestedResponse;

  const learningStatus =
    personalMatch.matchedExamples === 0
      ? "Learning your cat's individual sounds — confirm or correct below to personalize."
      : personalMatch.matchedExamples < 8
        ? `Building her personal profile (${personalMatch.matchedExamples} confirmed examples).`
        : `Personalized across ${personalMatch.matchedExamples} confirmed recordings of your Scottish Fold.`;

  const epistemicStatus = shouldAbstain
    ? 'unverified_or_unclear'
    : topHyp?.epistemicLevel ?? 'acoustically_recognized';

  return {
    features,
    signalQuality,
    yamnetEmbedding1024: embList,
    yamnetTopClasses: scoredIndices,
    inferenceLatencyMs: inf.inferenceLatencyMs,
    executionProvider: sessions.executionProvider,
    interpretation: {
      id: `interp-${input.recordingId}`,
      recordingId: input.recordingId,
      profileId: input.profile.id,
      timestamp: nowIso,
      detectedVocalization: detectedVoc,
      epistemicStatus,
      headline,
      observedSound: `${eventPhrase} (${features.durationSec.toFixed(1)}s, SNR ${signalQuality.snrDb} dB).`,
      rankedHypotheses: rankedHypotheses.slice(0, 3),
      evidenceBullets,
      suggestedResponse,
      learningStatus,
      modelVersion: 'yamnet-v1 + cattalk-a-v1 + cattalk-b-v1',
      evidenceStrength,
      uncertaintyReasons,
      safetyFlags,
      abstained: shouldAbstain,
      isCatVocalization: true,
      personalSimilarity:
        personalMatch.matchedExamples > 0
          ? {
              matchedExamples: personalMatch.matchedExamples,
              topContext: personalMatch.topContext,
              cosineSimilarity: personalMatch.cosineSimilarity,
            }
          : undefined,
    },
  };
}
