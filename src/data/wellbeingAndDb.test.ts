import { beforeEach, describe, expect, it } from 'vitest';
import { evaluateWellbeingStatus, FGS_NON_EAR_ITEMS } from './wellbeingKnowledge';
import { db, deleteAllLocalData, ensureInitialized, exportAllOwnerData } from '../db/database';

describe('Scottish Fold Wellbeing & Local Database Safeguards', () => {
  beforeEach(async () => {
    await deleteAllLocalData();
  });

  it('excludes ear position from Scottish Fold FGS pain checklist', () => {
    const keys = FGS_NON_EAR_ITEMS.map((i) => i.key as string);
    expect(keys).not.toContain('earPosition');
    expect(keys).toEqual(['orbitalTightening', 'muzzleTension', 'whiskerPosition', 'headPosition']);
  });

  it('triggers urgent override for respiratory or urinary emergencies and vet alert for repeated mobility signs', () => {
    const urgent = evaluateWellbeingStatus([
      {
        id: 'w1',
        profileId: 'default-scottish-fold',
        timestamp: new Date().toISOString(),
        signs: [],
        urgentSymptoms: ['inabilityToUrinate'],
        fgsNonEarObservations: { orbitalTightening: 0, muzzleTension: 0, whiskerPosition: 0, headPosition: 0 },
        notes: '',
      },
    ]);
    expect(urgent.urgentActive).toBe(true);
    expect(urgent.vetAssessmentRecommended).toBe(true);
    expect(urgent.urgentMessages[0]).toContain('emergency veterinary');

    const repeated = evaluateWellbeingStatus([
      {
        id: 'w2',
        profileId: 'default-scottish-fold',
        timestamp: new Date().toISOString(),
        signs: ['reluctanceToJump', 'stiffness'],
        urgentSymptoms: [],
        fgsNonEarObservations: { orbitalTightening: 0, muzzleTension: 0, whiskerPosition: 0, headPosition: 0 },
        notes: '',
      },
      {
        id: 'w1',
        profileId: 'default-scottish-fold',
        timestamp: new Date(Date.now() - 86400000).toISOString(),
        signs: ['reluctanceToJump'],
        urgentSymptoms: [],
        fgsNonEarObservations: { orbitalTightening: 0, muzzleTension: 0, whiskerPosition: 0, headPosition: 0 },
        notes: '',
      },
    ]);
    expect(repeated.urgentActive).toBe(false);
    expect(repeated.vetAssessmentRecommended).toBe(true);
    expect(repeated.repeatedConcernCount).toBe(2);
  });

  it('preconfigures Scottish Fold Female profile, exports JSON, and wipes all personal data', async () => {
    const { profile } = await ensureInitialized();
    expect(profile.species).toBe('Domestic cat');
    expect(profile.breed).toBe('Scottish Fold');
    expect(profile.sex).toBe('Female');

    await db.profiles.update(profile.id, { name: 'Mochi' });
    const exported = JSON.parse(await exportAllOwnerData());
    expect(exported.profiles[0].name).toBe('Mochi');

    await deleteAllLocalData();
    const afterWipe = await db.profiles.get(profile.id);
    expect(afterWipe?.name).toBe('');
  });
});
