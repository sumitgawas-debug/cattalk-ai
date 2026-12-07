import React, { useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, CheckCircle2, AlertCircle, ShieldAlert } from 'lucide-react';

export interface VisualObservationSummary {
  catDetectedByLocalCv: boolean;
  cvConfidence: number;
  lightingStatus: 'good' | 'dim' | 'bright';
  selectedPostures: string[];
  eyeSlowBlinkObserved: boolean;
  tailObservation: string;
  summaryText: string;
}

interface Props {
  onApplyObservation: (obs: VisualObservationSummary) => void;
}

const POSTURE_CHIPS = [
  'Relaxed / curled',
  'Approaching calmly',
  'Sitting attentively by bowl/door',
  'Playful crouch',
  'Tense crouch / tucked',
  'Hiding / retreating',
];

const TAIL_OPTIONS = [
  'Upright friendly question-mark',
  'Calmly resting / gentle sweep',
  'Puffed / piloerection',
  'Rapid lashing / swishing',
  'Tucked tightly under body',
  'Not visible / obscured',
];

export const CameraObserver: React.FC<Props> = ({ onApplyObservation }) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [cvStatus, setCvStatus] = useState<string>('Camera idle — local framing detector loads only if enabled.');
  const [catDetected, setCatDetected] = useState(false);
  const [cvScore, setCvScore] = useState(0);
  const [lighting, setLighting] = useState<'good' | 'dim' | 'bright'>('good');
  const [selectedPostures, setSelectedPostures] = useState<string[]>([]);
  const [slowBlink, setSlowBlink] = useState(false);
  const [tailObs, setTailObs] = useState<string>('Calmly resting / gentle sweep');

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  const stopCamera = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    setCameraActive(false);
    setCvStatus('Camera stopped. No video frames were saved.');
  };

  const startCameraAndScan = async () => {
    setCameraError(null);
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      setCameraError('Camera access is unavailable in this browser. Use the manual behavioral checklist below.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      streamRef.current = stream;
      setCameraActive(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCvStatus('Loading Apache-2.0 local COCO-SSD cat detector (nothing uploaded)...');

      // Lazy load TFJS + COCO-SSD strictly for cat bounding box detection (never emotion!)
      const tf = await import('@tensorflow/tfjs');
      await tf.ready();
      const cocoSsd = await import('@tensorflow-models/coco-ssd');
      const model = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
      setCvStatus('Local detector active — checking cat framing & lighting...');

      // Sample single local frame analysis (does not record/store images)
      window.setTimeout(async () => {
        const video = videoRef.current;
        if (!video || !streamRef.current) return;
        const canvas = document.createElement('canvas');
        canvas.width = 320;
        canvas.height = 240;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(video, 0, 0, 320, 240);
          const pixels = ctx.getImageData(0, 0, 320, 240).data;
          let lum = 0;
          for (let i = 0; i < pixels.length; i += 16) {
            lum += (pixels[i]! * 0.299 + pixels[i + 1]! * 0.587 + pixels[i + 2]! * 0.114);
          }
          const avgLum = lum / (pixels.length / 16);
          const lightState: 'good' | 'dim' | 'bright' = avgLum < 45 ? 'dim' : avgLum > 225 ? 'bright' : 'good';
          setLighting(lightState);

          const preds = await model.detect(canvas);
          const catHit = preds.find((p) => p.class === 'cat' && p.score >= 0.45);
          if (catHit) {
            setCatDetected(true);
            setCvScore(Number(catHit.score.toFixed(2)));
            setCvStatus(
              lightState === 'dim'
                ? `Cat framed (${Math.round(catHit.score * 100)}%), though room lighting is dim.`
                : `Cat framed locally (${Math.round(catHit.score * 100)}% COCO box). Complete body-language checkboxes below.`
            );
          } else {
            setCatDetected(false);
            setCvScore(0);
            setCvStatus(
              lightState === 'dim'
                ? 'Lighting too dim or cat occluded/out of frame. Adjust angle or observe manually.'
                : 'No clear full-cat bounding box in frame — rely on manual posture observation.'
            );
          }
        }
      }, 600);
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? `Camera unavailable (${err.message}). Use the manual observation interface below.`
          : 'Camera permission denied. Use the manual observation interface below.'
      );
      stopCamera();
    }
  };

  const togglePosture = (p: string) => {
    setSelectedPostures((prev) => (prev.includes(p) ? prev.filter((x) => x !== p) : [...prev, p]));
  };

  const handleSaveObservation = () => {
    const parts = [
      selectedPostures.length > 0 ? `Posture: ${selectedPostures.join(', ')}` : 'Posture: unspecified',
      `Tail: ${tailObs}`,
      slowBlink ? 'Slow-blink / soft eye narrowing observed' : null,
      catDetected ? `Local camera framing confirmed (${Math.round(cvScore * 100)}%)` : null,
    ].filter(Boolean);

    onApplyObservation({
      catDetectedByLocalCv: catDetected,
      cvConfidence: cvScore,
      lightingStatus: lighting,
      selectedPostures,
      eyeSlowBlinkObserved: slowBlink,
      tailObservation: tailObs,
      summaryText: parts.join(' · '),
    });
  };

  return (
    <div className="glass-panel rounded-3xl p-4 space-y-3">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-semibold">Optional Camera & Body Language Context</h3>
          <p className="text-xs text-[var(--text-secondary)]">
            Local framing check + manual feline posture guide. Never saves video or uses human emotion AI.
          </p>
        </div>
        {!cameraActive ? (
          <button
            type="button"
            onClick={startCameraAndScan}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl bg-[var(--accent-lavender-soft)] px-3.5 py-2 text-xs font-semibold text-[var(--accent-lavender)]"
            aria-label="Enable local camera framing check"
          >
            <Camera className="h-4 w-4" />
            Camera
          </button>
        ) : (
          <button
            type="button"
            onClick={stopCamera}
            className="inline-flex min-h-[44px] items-center gap-1.5 rounded-2xl bg-rose-500/15 px-3.5 py-2 text-xs font-semibold text-rose-600 dark:text-rose-300"
            aria-label="Stop camera"
          >
            <CameraOff className="h-4 w-4" />
            Stop
          </button>
        )}
      </div>

      {/* Scottish Fold Ear Adaptation Notice */}
      <div className="flex items-start gap-2 rounded-2xl bg-[var(--accent-pink-soft)]/70 p-3 text-xs">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-pink)]" />
        <div>
          <strong className="font-semibold">Scottish Fold Ear Adaptation:</strong> Her ears are naturally folded due to
          her breed trait — never interpret her folded ears alone as fear or aggression. Evaluate eyes, tail, posture,
          and movement together.
        </div>
      </div>

      {cameraError && (
        <div className="flex items-start gap-2 rounded-2xl bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{cameraError}</span>
        </div>
      )}

      {cameraActive && (
        <div className="overflow-hidden rounded-2xl border border-[var(--border-subtle)] bg-black">
          <video ref={videoRef} playsInline muted className="h-48 w-full object-cover" />
          <div className="bg-[var(--bg-elevated)] px-3 py-2 text-[11px] text-[var(--text-secondary)]">
            {cvStatus}
          </div>
        </div>
      )}

      <div>
        <div className="mb-1.5 text-xs font-medium text-[var(--text-secondary)]">Observed body posture & movement</div>
        <div className="flex flex-wrap gap-1.5">
          {POSTURE_CHIPS.map((p) => {
            const active = selectedPostures.includes(p);
            return (
              <button
                key={p}
                type="button"
                onClick={() => togglePosture(p)}
                className={`min-h-[38px] rounded-full border px-3 py-1 text-xs font-medium transition ${
                  active
                    ? 'border-[var(--accent-lavender)] bg-[var(--accent-lavender)] text-white'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-soft)] text-[var(--text-primary)]'
                }`}
              >
                {p}
              </button>
            );
          })}
        </div>
      </div>

      <div className="grid gap-2 sm:grid-cols-2">
        <label className="block text-xs">
          <span className="mb-1 block font-medium text-[var(--text-secondary)]">Tail position / movement</span>
          <select
            value={tailObs}
            onChange={(e) => setTailObs(e.target.value)}
            className="min-h-[44px] w-full rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 py-2 text-sm"
          >
            {TAIL_OPTIONS.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>

        <label className="flex min-h-[44px] cursor-pointer items-center gap-2 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)] px-3 py-2 text-xs font-medium sm:mt-5">
          <input
            type="checkbox"
            checked={slowBlink}
            onChange={(e) => setSlowBlink(e.target.checked)}
            className="h-4 w-4 accent-[var(--accent-lavender)]"
          />
          <span>Slow-blink / gentle eye narrowing observed (PMC7536207)</span>
        </label>
      </div>

      <button
        type="button"
        onClick={handleSaveObservation}
        className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-2xl bg-[var(--accent-lavender)] px-4 py-2.5 text-sm font-semibold text-white"
      >
        <CheckCircle2 className="h-4 w-4" />
        Attach Visual Context to Next Interpretation
      </button>
    </div>
  );
};
