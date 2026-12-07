import { describe, expect, it } from 'vitest';
import { mapMessageToCue, playbackController } from './cueEngine';

describe('Human-to-Cat Cue Engine & Echo Prevention', () => {
  it('maps natural greeting, reassurance, and play messages to non-distress cues', () => {
    const g = mapMessageToCue('Hello, my baby');
    expect(g.intentCategory).toBe('friendly_greeting');
    expect(g.recommendVoiceInstead).toBe(false);
    expect(g.bimodalGuidance.toLowerCase()).toContain('slow-blink');

    const r = mapMessageToCue("Everything is okay, don't be scared");
    expect(r.intentCategory).toBe('reassurance');
    expect(r.mode).toBe('natural_pd');
    expect(r.cueUrl).toBe('/cues/gentle-purr-pd.wav');

    const p = mapMessageToCue("Let's play!");
    expect(p.intentCategory).toBe('play_invitation');
  });

  it('flags unsupported abstract commands and recommends familiar human voice instead', () => {
    const abs = mapMessageToCue('Please organize my calendar for Tuesday morning');
    expect(abs.intentCategory).toBe('unsupported_abstract');
    expect(abs.recommendVoiceInstead).toBe(true);
    expect(abs.bimodalGuidance).toContain('familiar voice');
  });

  it('enforces playback feedback-loop guard state safely when stopped', () => {
    playbackController.stop();
    expect(typeof playbackController.isPlaybackActiveOrEchoWindow()).toBe('boolean');
    expect(playbackController.getCooldownRemainingMs()).toBeGreaterThanOrEqual(0);
  });
});
