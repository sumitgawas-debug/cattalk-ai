import React, { useEffect, useRef } from 'react';
import type { AcousticFeatures, SignalQuality } from '../types/domain';

interface Props {
  features: AcousticFeatures;
  signalQuality: SignalQuality;
  yamnetTopClasses: Array<{ label: string; score: number }>;
  latencyMs?: number;
}

export const AcousticTelemetryPanel: React.FC<Props> = ({
  features,
  signalQuality,
  yamnetTopClasses,
  latencyMs,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || features.spectrogramPreview.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const cols = features.spectrogramPreview.length;
    const rows = features.spectrogramPreview[0]?.length ?? 32;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    const cw = w / cols;
    const rh = h / rows;

    for (let x = 0; x < cols; x++) {
      const col = features.spectrogramPreview[x]!;
      for (let y = 0; y < rows; y++) {
        const norm = Math.max(0, Math.min(1, col[y] ?? 0));
        // Warm ivory -> lavender -> deep plum rose palette
        const r = Math.round(35 + norm * 190);
        const g = Math.round(28 + norm * 135);
        const b = Math.round(48 + norm * 165);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(x * cw, h - (y + 1) * rh, Math.ceil(cw), Math.ceil(rh));
      }
    }
  }, [features.spectrogramPreview]);

  return (
    <div className="mt-3 rounded-2xl border border-[var(--border-subtle)] bg-[var(--bg-soft)]/70 p-3.5 text-xs">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-semibold tracking-wide uppercase text-[11px] text-[var(--text-secondary)]">
          Acoustic Telemetry & Log-Mel Spectrogram
        </span>
        {latencyMs !== undefined && (
          <span className="rounded-full bg-[var(--accent-lavender-soft)] px-2 py-0.5 text-[10px] font-medium text-[var(--accent-lavender)]">
            Local ONNX: {latencyMs} ms
          </span>
        )}
      </div>

      {/* Waveform strip */}
      <div className="mb-2 flex h-10 items-end gap-[2px] rounded-xl bg-black/5 p-1.5 dark:bg-white/5" aria-label="Waveform amplitude envelope">
        {features.waveformPreview.map((v, idx) => (
          <div
            key={idx}
            className="flex-1 rounded-full bg-[var(--accent-lavender)]/80"
            style={{ height: `${Math.max(8, Math.min(100, Math.round(v * 280)))}%` }}
          />
        ))}
      </div>

      {/* Spectrogram canvas */}
      <canvas
        ref={canvasRef}
        width={320}
        height={96}
        className="mb-3 h-24 w-full rounded-xl border border-[var(--border-subtle)]"
        aria-label="Log-Mel spectrogram (125 to 7500 Hz)"
      />

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <MetricCell label="Duration" value={`${features.durationSec.toFixed(2)} s`} />
        <MetricCell label="SNR / Quality" value={`${signalQuality.snrDb} dB (${signalQuality.qualityTier})`} />
        <MetricCell label="Mean Pitch (F0)" value={features.f0MeanHz > 0 ? `${features.f0MeanHz} Hz` : 'Unvoiced'} />
        <MetricCell label="Contour" value={features.prosodicContourLabel} />
        <MetricCell label="Spectral Centroid" value={`${features.spectralCentroidHz} Hz`} />
        <MetricCell label="Purr 20–55Hz Mod" value={`${(features.purrModulationRatio * 100).toFixed(0)}%`} />
        <MetricCell label="Events / Rep Rate" value={`${features.eventCount} (${features.repetitionRateHz}/s)`} />
        <MetricCell label="Harmonicity Proxy" value={features.harmonicRatio.toFixed(2)} />
        <MetricCell
          label="Inter-Vocal Gap"
          value={features.interVocalIntervalSec !== null ? `${features.interVocalIntervalSec} s` : 'Single'}
        />
      </div>

      {yamnetTopClasses.length > 0 && (
        <div className="mt-3 border-t border-[var(--border-subtle)] pt-2">
          <div className="mb-1 text-[10px] font-medium uppercase tracking-wider text-[var(--text-secondary)]">
            YAMNet AudioSet-521 Backbone Signals
          </div>
          <div className="flex flex-wrap gap-1.5">
            {yamnetTopClasses.map((c) => (
              <span
                key={c.label}
                className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[11px]"
              >
                {c.label}: {(c.score * 100).toFixed(0)}%
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

const MetricCell: React.FC<{ label: string; value: string }> = ({ label, value }) => (
  <div className="rounded-xl bg-[var(--bg-elevated)] px-2.5 py-1.5">
    <div className="text-[10px] text-[var(--text-secondary)]">{label}</div>
    <div className="font-semibold text-[var(--text-primary)]">{value}</div>
  </div>
);
