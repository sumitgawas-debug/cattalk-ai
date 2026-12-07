import { afterEach, describe, expect, it, vi } from 'vitest';
import { loadOnnxModels, resetModelSessionsForTesting } from './onnxRuntime';

describe('ONNX Model Loader Failure Handling', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    resetModelSessionsForTesting();
  });

  it('throws clear error when required model manifest or ONNX files are missing', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response('Not Found', { status: 404 })
    );
    await expect(loadOnnxModels(false)).rejects.toThrow(/missing|unreachable/i);
  });

  it('rejects corrupted or truncated ONNX model binaries cleanly', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('model_manifest.json')) {
        return new Response(JSON.stringify({ manifestVersion: '1.0', generatedAt: '', models: [] }), { status: 200 });
      }
      if (url.includes('yamnet_mel_matrix.json')) {
        return new Response(JSON.stringify([0, 1]), { status: 200 });
      }
      if (url.includes('yamnet_class_map.json')) {
        return new Response(JSON.stringify(['Speech']), { status: 200 });
      }
      // Corrupted 16-byte ONNX response
      return new Response(new Uint8Array(16), { status: 200 });
    });

    await expect(loadOnnxModels(false)).rejects.toThrow(/Corrupted or truncated model file/i);
  });
});
