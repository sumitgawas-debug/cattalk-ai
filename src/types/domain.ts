export type VocalizationCategory =
  | 'meow'
  | 'mew'
  | 'purr'
  | 'trill'
  | 'chirp'
  | 'chatter'
  | 'yowl'
  | 'growl'
  | 'hiss'
  | 'other_vocalization'
  | 'human_speech'
  | 'background_noise'
  | 'silence'
  | 'unknown_sound';

export type BehavioralContext =
  | 'waiting_for_food'
  | 'seeking_attention'
  | 'social_greeting'
  | 'brushing_tactile'
  | 'seeking_companionship'
  | 'door_access_request'
  | 'play_solicitation'
  | 'curiosity'
  | 'environmental_frustration'
  | 'isolation_unfamiliar'
  | 'relaxation'
  | 'possible_discomfort'
  | 'fear_defensive'
  | 'overstimulation'
  | 'separation_related'
  | 'reproductive_calling'
  | 'unknown_intention';

export type EpistemicLevel =
  | 'acoustically_recognized'
  | 'experimentally_supported_context'
  | 'owner_confirmed_personalized'
  | 'context_hypothesis'
  | 'unverified_or_unclear';

export type EvidenceStrength = 'strong' | 'moderate' | 'weak' | 'insufficient';

export type HumanIntentCategory =
  | 'friendly_greeting'
  | 'reassurance'
  | 'gentle_attention'
  | 'social_interaction'
  | 'play_invitation'
  | 'positive_acknowledgment'
  | 'unsupported_abstract';

export interface AcousticFeatures {
  durationSec: number;
  rmsMean: number;
  rmsPeak: number;
  noiseFloorRms: number;
  snrDb: number;
  clippingRatio: number;
  f0MinHz: number;
  f0MeanHz: number;
  f0MaxHz: number;
  f0SlopeHzPerSec: number;
  pitchContour: number[];
  voicedFraction: number;
  spectralCentroidHz: number;
  spectralBandwidthHz: number;
  spectralRolloffHz: number;
  spectralFlatness: number;
  zeroCrossingRate: number;
  harmonicRatio: number;
  purrModulationRatio: number;
  mfccMean: number[];
  eventCount: number;
  interVocalIntervalSec: number | null;
  repetitionRateHz: number;
  prosodicContourLabel: 'rising' | 'falling' | 'flat' | 'modulated' | 'unvoiced';
  waveformPreview: number[];
  spectrogramPreview: number[][];
}

export interface CatProfile {
  id: string;
  name: string;
  species: 'Domestic cat';
  breed: 'Scottish Fold';
  sex: 'Female';
  ageMonths: number | null;
  weightKg: number | null;
  spayedStatus: 'unknown' | 'spayed' | 'intact';
  primaryEnvironment: string;
  photoDataUrl: string | null;
  healthHistory: string;
  personalityTraits: string[];
  vocalCharacteristics: string[];
  retainRawAudio: boolean;
  allowPersonalTraining: boolean;
  playbackDistressPaused: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface SignalQuality {
  snrDb: number;
  rms: number;
  clippingRatio: number;
  qualityTier: 'good' | 'fair' | 'poor';
  issues: string[];
}

export interface AudioRecordingRecord {
  id: string;
  profileId: string;
  timestamp: string;
  sessionId: string;
  durationSec: number;
  sampleRate: number;
  mimeType: string;
  audioBlob?: Blob;
  audioBytes?: ArrayBuffer;
  signalQuality: SignalQuality;
  acousticFeatures: AcousticFeatures;
  yamnetEmbedding: number[];
  yamnetTopClasses: Array<{ label: string; score: number }>;
  retentionPreference: 'store' | 'features_only';
  playbackPermitted: boolean;
  suggestedTrainingSituation?: string;
  manualLabel?: VocalizationCategory;
  ownerContextTag?: BehavioralContext;
}

export interface ContextHypothesis {
  context: BehavioralContext;
  label: string;
  epistemicLevel: EpistemicLevel;
  calibratedProbability?: number;
  supportNote: string;
}

export interface InterpretationRecord {
  id: string;
  recordingId: string;
  profileId: string;
  timestamp: string;
  detectedVocalization: VocalizationCategory;
  epistemicStatus: EpistemicLevel;
  headline: string;
  observedSound: string;
  rankedHypotheses: ContextHypothesis[];
  evidenceBullets: string[];
  suggestedResponse: string;
  learningStatus: string;
  modelVersion: string;
  evidenceStrength: EvidenceStrength;
  uncertaintyReasons: string[];
  safetyFlags: string[];
  abstained: boolean;
  isCatVocalization: boolean;
  personalSimilarity?: {
    matchedExamples: number;
    topContext?: BehavioralContext;
    cosineSimilarity: number;
  };
}

export type FeedbackRating = 'correct' | 'partially_correct' | 'incorrect' | 'not_sure';

export interface FeedbackRecord {
  id: string;
  recordingId: string;
  interpretationId: string;
  profileId: string;
  timestamp: string;
  sessionId: string;
  originalHypothesis: string;
  rating: FeedbackRating;
  observedBehaviorText?: string;
  observedContext?: BehavioralContext;
  confirmedVocalization?: VocalizationCategory;
  confirmationStatus: 'confirmed_owner_example' | 'ambiguous_excluded';
}

export interface ConversationMessage {
  id: string;
  profileId: string;
  timestamp: string;
  sender: 'cat' | 'owner' | 'system';
  writtenMessage?: string;
  recordingId?: string;
  interpretationId?: string;
  audioCue?: {
    cueId: string;
    label: string;
    intentCategory: HumanIntentCategory;
    mode: 'natural_pd' | 'owner_recording' | 'synthesized_approx';
    bimodalGuidance: string;
    cueUrl?: string;
    synthPreset?: 'trill' | 'purr' | 'chirp' | 'greeting';
    playedAt?: string;
  };
  saved: boolean;
}

export interface BehavioralMemory {
  id: string;
  profileId: string;
  feedingTimes: string[];
  sleepingWindows: string[];
  playPeriods: string[];
  commonVocalTimes: string[];
  observedPatterns: string[];
  ownerNotes: string;
  environmentalChanges: Array<{ id: string; date: string; note: string }>;
  updatedAt: string;
}

export type WellbeingSignKey =
  | 'reluctanceToJump'
  | 'walkingChange'
  | 'stiffness'
  | 'reducedActivity'
  | 'unusualHiding'
  | 'groomingChange'
  | 'appetiteChange'
  | 'vocalizingDuringMovement'
  | 'touchSensitivity'
  | 'litterBoxChange'
  | 'persistentUnusualVocalization';

export type UrgentSymptomKey = 'difficultyBreathing' | 'collapse' | 'inabilityToUrinate';

export interface WellbeingLog {
  id: string;
  profileId: string;
  timestamp: string;
  signs: WellbeingSignKey[];
  urgentSymptoms: UrgentSymptomKey[];
  fgsNonEarObservations: {
    orbitalTightening: 0 | 1 | 2;
    muzzleTension: 0 | 1 | 2;
    whiskerPosition: 0 | 1 | 2;
    headPosition: 0 | 1 | 2;
  };
  notes: string;
}

export interface PersonalModelSnapshot {
  id: string;
  profileId: string;
  version: number;
  createdAt: string;
  exampleCount: number;
  sessionCount: number;
  classCounts: Record<string, number>;
  centroids: Record<string, number[]>;
  leaveOneSessionOutAccuracy: number | null;
  evaluatedExamples: number;
  baselineMacroF1: number;
  active: boolean;
}

export interface ModelRegistryEntry {
  modelId: string;
  version: string;
  role: string;
  trainingDataset: string;
  license: string;
  supportedCategories: string[];
  unsupportedCategories: string[];
  validationMetrics: Record<string, number | string>;
  artifactPath: string;
  checksumSha256: string;
  sizeBytes: number;
}
