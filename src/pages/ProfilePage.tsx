import React, { useEffect, useState } from 'react';
import {
  Camera,
  Check,
  Download,
  HardDrive,
  Plus,
  Smartphone,
  Trash2,
} from 'lucide-react';
import { CatProfileUpdateSchema, exportAllOwnerData } from '../db/database';
import type { BehavioralMemory, CatProfile } from '../types/domain';

interface Props {
  profile: CatProfile;
  memory: BehavioralMemory;
  themeMode: 'auto' | 'light' | 'dark';
  offlineModelsReady: boolean;
  onChangeTheme: (mode: 'auto' | 'light' | 'dark') => void;
  onSaveProfile: (updated: CatProfile) => Promise<void>;
  onSaveMemory: (updated: BehavioralMemory) => Promise<void>;
  onDeleteAllData: () => Promise<void>;
}

export const ProfilePage: React.FC<Props> = ({
  profile,
  memory,
  themeMode,
  offlineModelsReady,
  onChangeTheme,
  onSaveProfile,
  onSaveMemory,
  onDeleteAllData,
}) => {
  const [name, setName] = useState(profile.name);
  const [ageMonths, setAgeMonths] = useState(profile.ageMonths?.toString() ?? '');
  const [weightKg, setWeightKg] = useState(profile.weightKg?.toString() ?? '');
  const [spayedStatus, setSpayedStatus] = useState(profile.spayedStatus);
  const [primaryEnv, setPrimaryEnv] = useState(profile.primaryEnvironment);
  const [healthHistory, setHealthHistory] = useState(profile.healthHistory);
  const [retainRawAudio, setRetainRawAudio] = useState(profile.retainRawAudio);
  const [allowPersonalTraining, setAllowPersonalTraining] = useState(profile.allowPersonalTraining);
  const [feedingStr, setFeedingStr] = useState(memory.feedingTimes.join(', '));
  const [sleepStr, setSleepStr] = useState(memory.sleepingWindows.join(', '));
  const [playStr, setPlayStr] = useState(memory.playPeriods.join(', '));
  const [ownerNotes, setOwnerNotes] = useState(memory.ownerNotes);
  const [envChangeInput, setEnvChangeInput] = useState('');

  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [storageInfo, setStorageInfo] = useState<{ usageMb: string; quotaMb: string } | null>(null);

  useEffect(() => {
    setName(profile.name);
    setAgeMonths(profile.ageMonths?.toString() ?? '');
    setWeightKg(profile.weightKg?.toString() ?? '');
    setSpayedStatus(profile.spayedStatus);
    setPrimaryEnv(profile.primaryEnvironment);
    setHealthHistory(profile.healthHistory);
    setRetainRawAudio(profile.retainRawAudio);
    setAllowPersonalTraining(profile.allowPersonalTraining);
  }, [profile]);

  useEffect(() => {
    if (navigator.storage && typeof navigator.storage.estimate === 'function') {
      void navigator.storage.estimate().then((est) => {
        if (est.usage !== undefined && est.quota !== undefined) {
          setStorageInfo({
            usageMb: (est.usage / (1024 * 1024)).toFixed(1),
            quotaMb: (est.quota / (1024 * 1024)).toFixed(0),
          });
        }
      });
    }
  }, []);

  const handlePhotoUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = async () => {
        const size = 512;
        const canvas = document.createElement('canvas');
        canvas.width = size;
        canvas.height = size;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        const minSide = Math.min(img.width, img.height);
        const sx = (img.width - minSide) / 2;
        const sy = (img.height - minSide) / 2;
        ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, size, size);
        const dataUrl = canvas.toDataURL('image/jpeg', 0.88);
        await onSaveProfile({ ...profile, photoDataUrl: dataUrl, updatedAt: new Date().toISOString() });
        setSavedNotice('Portrait saved locally.');
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  };

  const handleSaveAll = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setSavedNotice(null);

    const parsed = CatProfileUpdateSchema.safeParse({
      name,
      ageMonths: ageMonths.trim() === '' ? null : Number(ageMonths),
      weightKg: weightKg.trim() === '' ? null : Number(weightKg),
      spayedStatus,
      primaryEnvironment: primaryEnv,
      healthHistory,
      retainRawAudio,
      allowPersonalTraining,
      playbackDistressPaused: profile.playbackDistressPaused,
    });

    if (!parsed.success) {
      setErrorMsg(parsed.error.issues[0]?.message ?? 'Invalid profile values.');
      return;
    }

    await onSaveProfile({
      ...profile,
      ...parsed.data,
      updatedAt: new Date().toISOString(),
    });

    const splitCsv = (s: string) =>
      s
        .split(',')
        .map((x) => x.trim())
        .filter(Boolean);

    await onSaveMemory({
      ...memory,
      feedingTimes: splitCsv(feedingStr),
      sleepingWindows: splitCsv(sleepStr),
      playPeriods: splitCsv(playStr),
      ownerNotes: ownerNotes.trim(),
      updatedAt: new Date().toISOString(),
    });

    setSavedNotice('Profile and behavioral memory saved locally.');
  };

  const handleAddEnvChange = async () => {
    if (!envChangeInput.trim()) return;
    await onSaveMemory({
      ...memory,
      environmentalChanges: [
        { id: `env-${Date.now()}`, date: new Date().toISOString().slice(0, 10), note: envChangeInput.trim() },
        ...memory.environmentalChanges,
      ],
      updatedAt: new Date().toISOString(),
    });
    setEnvChangeInput('');
  };

  const handleExportJson = async () => {
    const json = await exportAllOwnerData();
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `cattalk-ai-backup-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Cat Portrait & Identity */}
      <section className="glass-panel rounded-3xl p-4 space-y-4">
        <div className="flex items-center gap-4">
          <div className="relative shrink-0">
            <img
              src={profile.photoDataUrl ?? '/assets/sample-scottish-fold.jpg'}
              alt="Scottish Fold portrait"
              className="h-20 w-20 rounded-full object-cover ring-2 ring-[var(--accent-lavender)]/40"
            />
            <label className="absolute -bottom-1 -right-1 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-[var(--accent-lavender)] text-white shadow-md">
              <Camera className="h-4 w-4" />
              <input
                type="file"
                accept="image/*"
                onChange={handlePhotoUpload}
                className="sr-only"
                aria-label="Upload cat portrait photograph"
              />
            </label>
          </div>
          <div>
            <h2 className="text-base font-semibold">{profile.name.trim() || 'Your Scottish Fold'}</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Species: {profile.species} · Breed: {profile.breed} · Sex: {profile.sex}
            </p>
            <p className="mt-1 text-[11px] text-[var(--text-secondary)]">
              Individual acoustic and behavioral profile stored privately on this device.
            </p>
          </div>
        </div>

        <form onSubmit={handleSaveAll} className="space-y-3 text-xs">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="block">
              <span className="mb-1 block font-medium text-[var(--text-secondary)]">Name</span>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. Elli"
                className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
              />
            </label>
            <label className="block">
              <span className="mb-1 block font-medium text-[var(--text-secondary)]">Spayed Status</span>
              <select
                value={spayedStatus}
                onChange={(e) => setSpayedStatus(e.target.value as CatProfile['spayedStatus'])}
                className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
              >
                <option value="unknown">Not specified</option>
                <option value="spayed">Spayed</option>
                <option value="intact">Intact</option>
              </select>
            </label>
            <label className="block">
              <span className="mb-1 block font-medium text-[var(--text-secondary)]">Age (months, optional)</span>
              <input
                type="number"
                min={0}
                max={360}
                value={ageMonths}
                onChange={(e) => setAgeMonths(e.target.value)}
                placeholder="e.g. 24"
                className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
              />
            </label>
            <label className="block">
              <span className="mb-1 block font-medium text-[var(--text-secondary)]">Weight (kg, optional)</span>
              <input
                type="number"
                step="0.1"
                min={0.2}
                max={20}
                value={weightKg}
                onChange={(e) => setWeightKg(e.target.value)}
                placeholder="e.g. 3.8"
                className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
              />
            </label>
          </div>

          <label className="block">
            <span className="mb-1 block font-medium text-[var(--text-secondary)]">Primary Environment</span>
            <input
              type="text"
              value={primaryEnv}
              onChange={(e) => setPrimaryEnv(e.target.value)}
              className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
            />
          </label>

          <label className="block">
            <span className="mb-1 block font-medium text-[var(--text-secondary)]">Health History (optional)</span>
            <textarea
              rows={2}
              value={healthHistory}
              onChange={(e) => setHealthHistory(e.target.value)}
              placeholder="Veterinary notes, SFOCD baseline checks, dietary preferences..."
              className="w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-3 text-sm"
            />
          </label>

          {/* Behavioral Memory Section */}
          <div className="border-t border-[var(--border-subtle)] pt-3 space-y-2.5">
            <div className="text-sm font-semibold">Behavioral Routine Memory</div>
            <div className="grid gap-2 sm:grid-cols-3">
              <label className="block">
                <span className="mb-1 block text-[11px] text-[var(--text-secondary)]">Feeding times (HH:MM)</span>
                <input
                  type="text"
                  value={feedingStr}
                  onChange={(e) => setFeedingStr(e.target.value)}
                  className="min-h-[42px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2.5 text-sm"
                />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-[var(--text-secondary)]">Sleep windows</span>
                <input
                  type="text"
                  value={sleepStr}
                  onChange={(e) => setSleepStr(e.target.value)}
                  className="min-h-[42px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2.5 text-sm"
                />
              </label>
              <label className="block">
                <span className="mb-1 block text-[11px] text-[var(--text-secondary)]">Play periods</span>
                <input
                  type="text"
                  value={playStr}
                  onChange={(e) => setPlayStr(e.target.value)}
                  className="min-h-[42px] w-full rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-2.5 text-sm"
                />
              </label>
            </div>
            <label className="block">
              <span className="mb-1 block text-[11px] text-[var(--text-secondary)]">Owner personality & routine notes</span>
              <textarea
                rows={2}
                value={ownerNotes}
                onChange={(e) => setOwnerNotes(e.target.value)}
                placeholder="e.g. Gentle riser, enjoys quiet floor wand play after sunset..."
                className="w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] p-2.5 text-sm"
              />
            </label>
          </div>

          {/* Privacy Consent Toggles */}
          <div className="border-t border-[var(--border-subtle)] pt-3 space-y-2">
            <label className="flex min-h-[40px] cursor-pointer items-center justify-between gap-3 rounded-2xl bg-[var(--bg-soft)]/70 px-3 py-2">
              <span>Store raw audio clips locally in IndexedDB</span>
              <input
                type="checkbox"
                checked={retainRawAudio}
                onChange={(e) => setRetainRawAudio(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent-lavender)]"
              />
            </label>
            <label className="flex min-h-[40px] cursor-pointer items-center justify-between gap-3 rounded-2xl bg-[var(--bg-soft)]/70 px-3 py-2">
              <span>Allow personal embedding learning from confirmed feedback</span>
              <input
                type="checkbox"
                checked={allowPersonalTraining}
                onChange={(e) => setAllowPersonalTraining(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent-lavender)]"
              />
            </label>
          </div>

          {errorMsg && <p className="text-rose-600">{errorMsg}</p>}
          {savedNotice && (
            <p className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-300">
              <Check className="h-4 w-4" />
              {savedNotice}
            </p>
          )}

          <button
            type="submit"
            className="min-h-[46px] w-full rounded-2xl bg-[var(--accent-lavender)] px-4 py-2.5 text-sm font-semibold text-white"
          >
            Save Profile & Routine Memory
          </button>
        </form>

        {/* Environmental Changes Log */}
        <div className="border-t border-[var(--border-subtle)] pt-3 space-y-2 text-xs">
          <div className="font-semibold">Environmental Changes Log</div>
          <div className="flex gap-2">
            <input
              type="text"
              value={envChangeInput}
              onChange={(e) => setEnvChangeInput(e.target.value)}
              placeholder="e.g. Moved litter box to quiet hallway"
              className="min-h-[42px] flex-1 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 text-sm"
            />
            <button
              type="button"
              onClick={handleAddEnvChange}
              className="inline-flex min-h-[42px] items-center gap-1 rounded-xl bg-[var(--bg-soft)] px-3 font-semibold"
            >
              <Plus className="h-4 w-4" />
              Add
            </button>
          </div>
          {memory.environmentalChanges.length > 0 && (
            <ul className="space-y-1 text-[11px] text-[var(--text-secondary)]">
              {memory.environmentalChanges.slice(0, 5).map((c) => (
                <li key={c.id}>
                  <strong>{c.date}:</strong> {c.note}
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      {/* Appearance, Offline PWA & Data Control */}
      <section className="glass-panel rounded-3xl p-4 space-y-3 text-xs">
        <div className="flex items-center justify-between">
          <span className="font-semibold">Appearance</span>
          <div className="flex gap-1 rounded-2xl bg-[var(--bg-soft)] p-1">
            {(['auto', 'light', 'dark'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onChangeTheme(m)}
                className={`min-h-[34px] rounded-xl px-2.5 capitalize font-medium ${
                  themeMode === m ? 'bg-[var(--bg-elevated)] shadow-xs' : 'text-[var(--text-secondary)]'
                }`}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-2xl bg-[var(--bg-soft)]/70 p-3 space-y-1">
          <div className="flex items-center justify-between font-semibold">
            <span className="inline-flex items-center gap-1.5">
              <HardDrive className="h-4 w-4 text-[var(--accent-lavender)]" />
              Offline & Local Storage
            </span>
            <span>{offlineModelsReady ? 'ONNX Models Ready' : 'Models load on first scan'}</span>
          </div>
          <p className="text-[11px] text-[var(--text-secondary)]">
            {storageInfo
              ? `IndexedDB / Cache usage: ${storageInfo.usageMb} MB of ${storageInfo.quotaMb} MB available.`
              : 'All recordings, profiles, and ONNX acoustic models run locally with zero paid API calls.'}
          </p>
          <p className="text-[11px] text-[var(--text-secondary)]">
            Internet required only for initial model download or optional Camera COCO-SSD weight fetch.
          </p>
        </div>

        <div className="rounded-2xl bg-[var(--bg-soft)]/70 p-3 space-y-1">
          <div className="inline-flex items-center gap-1.5 font-semibold">
            <Smartphone className="h-4 w-4 text-[var(--accent-pink)]" />
            Install on iPhone (Safari PWA)
          </div>
          <p className="text-[11px] text-[var(--text-secondary)]">
            Tap the Safari <strong>Share</strong> icon, select <strong>Add to Home Screen</strong>, and open CatTalk AI
            from your home screen for standalone full-screen safe-area mode.
          </p>
        </div>

        <div className="flex flex-wrap gap-2 pt-1">
          <button
            type="button"
            onClick={handleExportJson}
            className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded-2xl bg-[var(--bg-soft)] px-4 py-2 font-semibold"
          >
            <Download className="h-4 w-4" />
            Export All Data (JSON)
          </button>

          {!confirmDelete ? (
            <button
              type="button"
              onClick={() => setConfirmDelete(true)}
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-2xl bg-rose-500/15 px-4 py-2 font-semibold text-rose-600 dark:text-rose-300"
            >
              <Trash2 className="h-4 w-4" />
              Delete All Data
            </button>
          ) : (
            <button
              type="button"
              onClick={async () => {
                await onDeleteAllData();
                setConfirmDelete(false);
                setSavedNotice('All personal data deleted permanently.');
              }}
              className="inline-flex min-h-[44px] items-center justify-center gap-1.5 rounded-2xl bg-rose-600 px-4 py-2 font-semibold text-white"
            >
              Confirm Permanent Wipe
            </button>
          )}
        </div>
      </section>
    </div>
  );
};
