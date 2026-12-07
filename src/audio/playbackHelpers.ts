import type { AudioRecordingRecord } from '../types/domain';

export function getRecordingBlob(rec?: AudioRecordingRecord): Blob | null {
  if (!rec) return null;
  if (rec.audioBlob) return rec.audioBlob;
  if (rec.audioBytes) return new Blob([rec.audioBytes], { type: rec.mimeType || 'audio/wav' });
  return null;
}

export function hasStoredAudio(rec?: AudioRecordingRecord): boolean {
  return Boolean(rec?.audioBlob || rec?.audioBytes);
}

export function playStoredRecording(rec?: AudioRecordingRecord): void {
  const blob = getRecordingBlob(rec);
  if (!blob) return;
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  audio.onended = () => URL.revokeObjectURL(url);
  void audio.play();
}
