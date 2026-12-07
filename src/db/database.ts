import Dexie, { type Table } from 'dexie';
import { z } from 'zod';
import type {
  AudioRecordingRecord,
  BehavioralMemory,
  CatProfile,
  ConversationMessage,
  FeedbackRecord,
  InterpretationRecord,
  ModelRegistryEntry,
  PersonalModelSnapshot,
  WellbeingLog,
} from '../types/domain';

export const DEFAULT_PROFILE_ID = 'default-scottish-fold';

export const CatProfileUpdateSchema = z.object({
  name: z.string().trim().max(48),
  ageMonths: z.number().int().min(0).max(360).nullable(),
  weightKg: z.number().min(0.2).max(20).nullable(),
  spayedStatus: z.enum(['unknown', 'spayed', 'intact']),
  primaryEnvironment: z.string().trim().min(1).max(80),
  healthHistory: z.string().trim().max(1000),
  retainRawAudio: z.boolean(),
  allowPersonalTraining: z.boolean(),
  playbackDistressPaused: z.boolean(),
});

export class CatTalkDatabase extends Dexie {
  profiles!: Table<CatProfile, string>;
  recordings!: Table<AudioRecordingRecord, string>;
  interpretations!: Table<InterpretationRecord, string>;
  feedback!: Table<FeedbackRecord, string>;
  conversations!: Table<ConversationMessage, string>;
  memories!: Table<BehavioralMemory, string>;
  wellbeingLogs!: Table<WellbeingLog, string>;
  personalModels!: Table<PersonalModelSnapshot, string>;
  modelRegistry!: Table<ModelRegistryEntry, string>;

  constructor(name = 'CatTalkAI_DB') {
    super(name);
    this.version(1).stores({
      profiles: 'id, updatedAt',
      recordings: 'id, profileId, timestamp, sessionId',
      interpretations: 'id, recordingId, profileId, timestamp, detectedVocalization',
      feedback: 'id, recordingId, interpretationId, profileId, timestamp, sessionId',
      conversations: 'id, profileId, timestamp, sender',
      memories: 'id, profileId',
      wellbeingLogs: 'id, profileId, timestamp',
      personalModels: 'id, profileId, version, active',
      modelRegistry: 'modelId',
    });
  }
}

export const db = new CatTalkDatabase();

export function createDefaultProfile(): CatProfile {
  const now = new Date().toISOString();
  return {
    id: DEFAULT_PROFILE_ID,
    name: '',
    species: 'Domestic cat',
    breed: 'Scottish Fold',
    sex: 'Female',
    ageMonths: null,
    weightKg: null,
    spayedStatus: 'unknown',
    primaryEnvironment: 'Indoor household',
    photoDataUrl: null,
    healthHistory: '',
    personalityTraits: [],
    vocalCharacteristics: [],
    retainRawAudio: true,
    allowPersonalTraining: true,
    playbackDistressPaused: false,
    createdAt: now,
    updatedAt: now,
  };
}

export function createDefaultMemory(profileId = DEFAULT_PROFILE_ID): BehavioralMemory {
  return {
    id: `memory-${profileId}`,
    profileId,
    feedingTimes: ['07:30', '18:30'],
    sleepingWindows: ['13:00–16:30', '23:00–06:00'],
    playPeriods: ['19:30'],
    commonVocalTimes: [],
    observedPatterns: [],
    ownerNotes: '',
    environmentalChanges: [],
    updatedAt: new Date().toISOString(),
  };
}

export async function ensureInitialized(): Promise<{
  profile: CatProfile;
  memory: BehavioralMemory;
}> {
  let profile = await db.profiles.get(DEFAULT_PROFILE_ID);
  if (!profile) {
    profile = createDefaultProfile();
    await db.profiles.put(profile);
  }
  let memory = await db.memories.get(`memory-${profile.id}`);
  if (!memory) {
    memory = createDefaultMemory(profile.id);
    await db.memories.put(memory);
  }
  return { profile, memory };
}

export async function exportAllOwnerData(): Promise<string> {
  const [
    profiles,
    recordings,
    interpretations,
    feedback,
    conversations,
    memories,
    wellbeingLogs,
    personalModels,
  ] = await Promise.all([
    db.profiles.toArray(),
    db.recordings.toArray(),
    db.interpretations.toArray(),
    db.feedback.toArray(),
    db.conversations.toArray(),
    db.memories.toArray(),
    db.wellbeingLogs.toArray(),
    db.personalModels.toArray(),
  ]);

  // Exclude raw binary Blobs/ArrayBuffers during JSON export; preserve acoustic features & metadata cleanly
  const sanitizedRecordings = recordings.map(({ audioBlob, audioBytes, ...rest }) => ({
    ...rest,
    hasAudioBlob: Boolean(audioBlob || audioBytes),
  }));

  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      schemaVersion: 1,
      application: 'CatTalk AI',
      profiles,
      recordings: sanitizedRecordings,
      interpretations,
      feedback,
      conversations,
      memories,
      wellbeingLogs,
      personalModels,
    },
    null,
    2
  );
}

export async function deleteAllLocalData(): Promise<void> {
  await db.transaction(
    'rw',
    [
      db.profiles,
      db.recordings,
      db.interpretations,
      db.feedback,
      db.conversations,
      db.memories,
      db.wellbeingLogs,
      db.personalModels,
    ],
    async () => {
      await Promise.all([
        db.profiles.clear(),
        db.recordings.clear(),
        db.interpretations.clear(),
        db.feedback.clear(),
        db.conversations.clear(),
        db.memories.clear(),
        db.wellbeingLogs.clear(),
        db.personalModels.clear(),
      ]);
    }
  );
  await ensureInitialized();
}
