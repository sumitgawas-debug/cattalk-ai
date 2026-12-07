import type { BehavioralContext, EpistemicLevel, VocalizationCategory } from '../types/domain';

export interface VocalizationCapability {
  id: VocalizationCategory;
  label: string;
  description: string;
  status: 'validated' | 'experimental_probe' | 'unavailable_until_validated' | 'gatekeeper';
  evidenceNote: string;
}

export const VOCALIZATION_CAPABILITIES: VocalizationCapability[] = [
  {
    id: 'meow',
    label: 'Meow',
    description: 'Vowel-like opening-closing mouth call primarily directed toward humans.',
    status: 'validated',
    evidenceNote: 'Trained and held-out validated across CatMeows, ESC-50, and Wikimedia recordings.',
  },
  {
    id: 'purr',
    label: 'Purr',
    description: 'Continuous low-frequency (~25–55 Hz pulse) closed-mouth vocalization.',
    status: 'validated',
    evidenceNote:
      'Validated on recording-disjoint Wikimedia & CatSound V2 purr clips + 20–55 Hz envelope modulation DSP. Remember: cats may purr when relaxed, hungry, stressed, or in discomfort.',
  },
  {
    id: 'human_speech',
    label: 'Human Speech',
    description: 'Spoken human conversation rejected from feline interpretation.',
    status: 'gatekeeper',
    evidenceNote: 'Validated on Google Speech Commands v0.02 + AudioSet speech classes.',
  },
  {
    id: 'background_noise',
    label: 'Background Noise',
    description: 'Household appliances, TV, music, footsteps, or outdoor sounds.',
    status: 'gatekeeper',
    evidenceNote: 'Validated across 49 non-cat ESC-50 environmental classes.',
  },
  {
    id: 'silence',
    label: 'Silence / Low Room Tone',
    description: 'Insufficient acoustic signal above the ambient noise floor.',
    status: 'gatekeeper',
    evidenceNote: 'Gated via calibrated RMS/SNR floor check and AudioSet Silence signal.',
  },
  {
    id: 'other_vocalization',
    label: 'Other Feline Vocalization',
    description: 'Probable feline sound without high confidence in a validated subtype.',
    status: 'gatekeeper',
    evidenceNote: 'Abstains from forcing a specific subtype when evidence is ambiguous.',
  },
  {
    id: 'unknown_sound',
    label: 'Unknown Sound',
    description: 'Out-of-distribution sound not matching validated feline, speech, or noise profiles.',
    status: 'gatekeeper',
    evidenceNote: 'Out-of-distribution entropy and confidence gate.',
  },
  {
    id: 'yowl',
    label: 'Yowl / Caterwaul',
    description: 'Prolonged, loud, drawn-out low-to-mid vocalization.',
    status: 'experimental_probe',
    evidenceNote: 'Experimental AudioSet Caterwaul probe only (n=4 local clips; not calibrated for standalone claims).',
  },
  {
    id: 'growl',
    label: 'Growl',
    description: 'Low-pitched guttural warning vocalization.',
    status: 'experimental_probe',
    evidenceNote: 'Experimental AudioSet Growling probe only (n=2 local clips; insufficient held-out validation).',
  },
  {
    id: 'hiss',
    label: 'Hiss',
    description: 'Sharp turbulent exhalation warning signal.',
    status: 'experimental_probe',
    evidenceNote: 'Experimental probe only (n=1 clean local sample; often overlaps breathing/white-noise energy).',
  },
  {
    id: 'mew',
    label: 'Mew',
    description: 'High-pitched thin front-vowel vocalization.',
    status: 'unavailable_until_validated',
    evidenceNote: 'Disabled in baseline model: no sufficiently labeled public dataset verified. Can be learned from your cat via Learn Her Language.',
  },
  {
    id: 'trill',
    label: 'Trill / Chirrup',
    description: 'Short, friendly, rising closed-mouth greeting roll.',
    status: 'unavailable_until_validated',
    evidenceNote: 'Disabled in baseline model: insufficient labeled public recordings. Collect owner-confirmed examples to unlock personally.',
  },
  {
    id: 'chirp',
    label: 'Chirp',
    description: 'Brief high-pitched excitement vocalization.',
    status: 'unavailable_until_validated',
    evidenceNote: 'Disabled in baseline model: AudioSet "Chirp, tweet" reflects birds, not cats. Requires owner-confirmed personal samples.',
  },
  {
    id: 'chatter',
    label: 'Chatter',
    description: 'Rapid teeth/jaw chattering often near windows or birds.',
    status: 'unavailable_until_validated',
    evidenceNote: 'Disabled in baseline model: AudioSet "Chatter" reflects human crowds, not feline prey chatter.',
  },
];

export interface BehavioralContextDef {
  id: BehavioralContext;
  label: string;
  headlineTemplate: string;
  defaultSupportLevel: EpistemicLevel;
  suggestedResponse: string;
  welfareNote?: string;
}

export const BEHAVIORAL_VOCABULARY: Record<BehavioralContext, BehavioralContextDef> = {
  waiting_for_food: {
    id: 'waiting_for_food',
    label: 'Food anticipation',
    headlineTemplate: 'She may be anticipating mealtime or a routine treat.',
    defaultSupportLevel: 'experimentally_supported_context',
    suggestedResponse: 'Check her usual feeding schedule and respond calmly if it is near mealtime.',
  },
  seeking_attention: {
    id: 'seeking_attention',
    label: 'Seeking attention',
    headlineTemplate: 'She might be asking for your attention or interaction.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Speak softly, offer a slow blink, and invite her at her own pace.',
  },
  social_greeting: {
    id: 'social_greeting',
    label: 'Social greeting',
    headlineTemplate: 'She may be greeting you warmly.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Meet her gaze softly, slow-blink, and lower your hand calmly if she approaches.',
  },
  brushing_tactile: {
    id: 'brushing_tactile',
    label: 'Tactile / brushing response',
    headlineTemplate: 'This sounds similar to vocalizations during grooming or close tactile contact.',
    defaultSupportLevel: 'experimentally_supported_context',
    suggestedResponse:
      'Watch her tail and body posture: keep brushing brief and gentle, and stop immediately if she turns away or tenses.',
    welfareNote:
      'Remember that Scottish Folds can have sensitive joints or tails; keep grooming gentle around hips and spine.',
  },
  seeking_companionship: {
    id: 'seeking_companionship',
    label: 'Seeking companionship',
    headlineTemplate: 'She may want quiet company nearby.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Sit comfortably nearby without forcing physical contact.',
  },
  door_access_request: {
    id: 'door_access_request',
    label: 'Requesting access to a room',
    headlineTemplate: 'She might be asking you to open a door or follow her.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Check whether she is waiting near a closed door or hallway.',
  },
  play_solicitation: {
    id: 'play_solicitation',
    label: 'Play solicitation',
    headlineTemplate: 'She may be inviting gentle play or enrichment.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Offer a low-impact floor wand toy so she does not have to make high vertical jumps.',
  },
  curiosity: {
    id: 'curiosity',
    label: 'Curiosity / visual alert',
    headlineTemplate: 'She may be reacting to movement, sounds, or something outside.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Observe what caught her focus near windows or doorways.',
  },
  environmental_frustration: {
    id: 'environmental_frustration',
    label: 'Environmental frustration',
    headlineTemplate: 'She may be feeling mildly frustrated or blocked from something she wants.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Check for closed doors, empty bowls, or unattainable visual targets.',
  },
  isolation_unfamiliar: {
    id: 'isolation_unfamiliar',
    label: 'Seeking familiar surroundings / separation concern',
    headlineTemplate: 'This acoustic pattern aligns with vocalizations recorded during isolation or uncertainty.',
    defaultSupportLevel: 'experimentally_supported_context',
    suggestedResponse: 'Offer calm presence, familiar scent items, and check that she has a cozy low-entry resting spot.',
  },
  relaxation: {
    id: 'relaxation',
    label: 'Resting / calm state (contextual)',
    headlineTemplate: 'She sounds settled, though purring alone never guarantees comfort.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Check that her body posture is loose and breathing is unlabored rather than assuming relaxation from purring alone.',
    welfareNote: 'Scientific reminder: cats also purr when hungry, anxious, or self-soothing during pain.',
  },
  possible_discomfort: {
    id: 'possible_discomfort',
    label: 'Possible discomfort',
    headlineTemplate: 'Check for signs of physical discomfort or stress.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse:
      'Observe her gait, jumping hesitation, litter-box habits, and non-ear facial tension without touching tender joints.',
    welfareNote:
      'Scottish Fold osteochondrodysplasia can cause progressive joint stiffness. Log observations in Wellbeing and consult a veterinarian if repeated.',
  },
  fear_defensive: {
    id: 'fear_defensive',
    label: 'Fear or defensive warning',
    headlineTemplate: 'She may feel startled, threatened, or defensive.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Give her immediate space, remove stressors, and let her retreat to a safe hiding spot.',
  },
  overstimulation: {
    id: 'overstimulation',
    label: 'Overstimulation',
    headlineTemplate: 'She may be signaling that handling or play has become too intense.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Pause petting or play immediately and allow quiet recovery time.',
  },
  separation_related: {
    id: 'separation_related',
    label: 'Separation-related calling',
    headlineTemplate: 'She may be calling out after being left alone.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Reassure her with your calm voice and predictable daily routines.',
  },
  reproductive_calling: {
    id: 'reproductive_calling',
    label: 'Possible reproductive calling (if intact)',
    headlineTemplate: 'Persistent loud calling in an unspayed female can reflect estrus behavior.',
    defaultSupportLevel: 'context_hypothesis',
    suggestedResponse: 'Verify her spayed status in Profile and consult a veterinarian for spay counseling if intact.',
  },
  unknown_intention: {
    id: 'unknown_intention',
    label: 'Unknown intention',
    headlineTemplate: 'Her meaning is unclear. Observe her behavior or provide more context.',
    defaultSupportLevel: 'unverified_or_unclear',
    suggestedResponse: 'Notice her posture, location, feeding schedule, and tag what happened afterward to teach CatTalk AI.',
  },
};

export const OWNER_OBSERVATION_OPTIONS: Array<{
  id: string;
  label: string;
  context: BehavioralContext;
}> = [
  { id: 'food_bowl', label: 'She went to her food bowl', context: 'waiting_for_food' },
  { id: 'wanted_play', label: 'She wanted to play', context: 'play_solicitation' },
  { id: 'follow_her', label: 'She wanted me to follow her', context: 'seeking_attention' },
  { id: 'approached_door', label: 'She approached the door', context: 'door_access_request' },
  { id: 'wanted_attention', label: 'She wanted attention or petting', context: 'seeking_attention' },
  { id: 'wanted_alone', label: 'She wanted to be left alone', context: 'overstimulation' },
  { id: 'discomfort', label: 'She seemed stiff or uncomfortable', context: 'possible_discomfort' },
  { id: 'uncertain', label: 'I could not determine the reason', context: 'unknown_intention' },
];
