import type { UrgentSymptomKey, WellbeingLog, WellbeingSignKey } from '../types/domain';

export interface WellbeingSignMeta {
  key: WellbeingSignKey;
  label: string;
  sfocdNote: string;
}

export const WELLBEING_SIGNS: WellbeingSignMeta[] = [
  {
    key: 'reluctanceToJump',
    label: 'Reluctance to jump onto furniture',
    sfocdNote: 'Common early mobility sign in Scottish Fold osteochondrodysplasia (SFOCD).',
  },
  {
    key: 'walkingChange',
    label: 'Changes in walking or stilted gait',
    sfocdNote: 'May indicate tarsal/metatarsal joint discomfort or plantigrade posture.',
  },
  {
    key: 'stiffness',
    label: 'Stiffness after resting or inflexible tail',
    sfocdNote: 'TRPV4 cartilage changes often affect tail vertebrae and distal joints.',
  },
  {
    key: 'reducedActivity',
    label: 'Reduced overall activity or play',
    sfocdNote: 'Chronic musculoskeletal discomfort frequently suppresses voluntary movement.',
  },
  {
    key: 'unusualHiding',
    label: 'Unusual hiding or social withdrawal',
    sfocdNote: 'FelineVMA guidelines note hiding is a classic pain or stress indicator.',
  },
  {
    key: 'groomingChange',
    label: 'Reduced grooming or over-grooming joints',
    sfocdNote: 'Difficulty reaching back/hips or localized licking over sore joints.',
  },
  {
    key: 'appetiteChange',
    label: 'Noticeable decrease or change in appetite',
    sfocdNote: 'Systemic discomfort or nausea can alter feeding patterns.',
  },
  {
    key: 'vocalizingDuringMovement',
    label: 'Vocalizing when moving, jumping, or being lifted',
    sfocdNote: 'Pain-associated vocalization warrants veterinary evaluation.',
  },
  {
    key: 'touchSensitivity',
    label: 'Sensitivity during normal petting (especially legs/tail/back)',
    sfocdNote: 'Never force handling or manipulate joints to test pain.',
  },
  {
    key: 'litterBoxChange',
    label: 'Changes in litter-box posture, entry, or avoidance',
    sfocdNote: 'High-sided boxes hurt stiff joints; straining can also indicate FLUTD.',
  },
  {
    key: 'persistentUnusualVocalization',
    label: 'Persistent unusual vocalization without clear trigger',
    sfocdNote: 'A normal audio score never rules out underlying physical discomfort.',
  },
];

export const URGENT_SYMPTOMS: Array<{
  key: UrgentSymptomKey;
  label: string;
  guidance: string;
}> = [
  {
    key: 'difficultyBreathing',
    label: 'Difficulty breathing / open-mouth breathing / stretched neck',
    guidance: 'Seek immediate emergency veterinary care. Keep her calm, cool, and avoid physical restraint.',
  },
  {
    key: 'collapse',
    label: 'Collapse, extreme weakness, or inability to stand',
    guidance: 'Seek immediate emergency veterinary care right away.',
  },
  {
    key: 'inabilityToUrinate',
    label: 'Straining without producing urine / inability to urinate',
    guidance: 'Urinary blockage or severe cystitis requires urgent same-day emergency veterinary attention.',
  },
];

export const FGS_NON_EAR_ITEMS = [
  {
    key: 'orbitalTightening' as const,
    title: 'Orbital Tightening (Eyes)',
    levels: ['0: Eyes open & relaxed (or calm slow-blink)', '1: Partially narrowed / squinting outside calm interaction', '2: Tightly closed / pronounced squint with tension'],
  },
  {
    key: 'muzzleTension' as const,
    title: 'Muzzle Tension',
    levels: ['0: Relaxed, softly rounded muzzle', '1: Mild tension / slight flattening', '2: Tense, flattened, elliptical muzzle shape'],
  },
  {
    key: 'whiskerPosition' as const,
    title: 'Whisker Position',
    levels: ['0: Loose, gently curved whiskers', '1: Slightly curved forward or straightened', '2: Straightened, stiff, and pulled forward/away from face'],
  },
  {
    key: 'headPosition' as const,
    title: 'Head Position',
    levels: ['0: Head comfortably above shoulder line', '1: Head aligned with shoulder line', '2: Head lowered below shoulder line / tilted down'],
  },
];

export interface WellbeingAssessment {
  urgentActive: boolean;
  urgentMessages: string[];
  vetAssessmentRecommended: boolean;
  repeatedConcernCount: number;
  summary: string;
}

export function evaluateWellbeingStatus(logs: WellbeingLog[]): WellbeingAssessment {
  const latest = logs[0];
  const urgentKeys = latest?.urgentSymptoms ?? [];
  const urgentMessages = URGENT_SYMPTOMS.filter((u) => urgentKeys.includes(u.key)).map(
    (u) => `${u.label}: ${u.guidance}`
  );

  // Check repeated concerning behavior across recent logs (last 14 days or last 5 logs)
  const cutoff = Date.now() - 14 * 24 * 60 * 60 * 1000;
  const recent = logs.filter((l) => new Date(l.timestamp).getTime() >= cutoff);
  const logsWithConcerns = recent.filter(
    (l) =>
      l.signs.length > 0 ||
      l.fgsNonEarObservations.orbitalTightening +
        l.fgsNonEarObservations.muzzleTension +
        l.fgsNonEarObservations.whiskerPosition +
        l.fgsNonEarObservations.headPosition >=
        3
  );

  const vetRecommended = urgentMessages.length > 0 || logsWithConcerns.length >= 2 || (latest?.signs.length ?? 0) >= 3;

  let summary = 'No repeated mobility or welfare concerns logged recently.';
  if (urgentMessages.length > 0) {
    summary = 'URGENT VETERINARY CARE ADVISED: Serious red-flag symptom logged. Contact an emergency veterinarian immediately.';
  } else if (vetRecommended) {
    summary =
      'Repeated mobility or comfort changes were logged. Schedule a routine veterinary assessment (especially for Scottish Fold osteochondrodysplasia joint comfort). Never administer medications without veterinary prescription.';
  } else if (logsWithConcerns.length === 1) {
    summary = 'One mild observation logged. Continue gentle passive observation over the coming days.';
  }

  return {
    urgentActive: urgentMessages.length > 0,
    urgentMessages,
    vetAssessmentRecommended: vetRecommended,
    repeatedConcernCount: logsWithConcerns.length,
    summary,
  };
}
