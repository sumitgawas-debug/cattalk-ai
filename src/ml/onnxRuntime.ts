import * as ort from 'onnxruntime-web/wasm';

export interface OnnxModelSessions {
  yamnet: ort.InferenceSession;
  stageA: ort.InferenceSession;
  stageB: ort.InferenceSession;
  melMatrix: Float32Array;
  classMap: string[];
  manifest: ModelManifest;
  executionProvider: 'webgpu' | 'wasm';
  loadTimeMs: number;
}

export interface ModelManifest {
  manifestVersion: string;
  generatedAt: string;
  models: Array<{
    modelId: string;
    version: string;
    role: string;
    selectedArchitecture?: string;
    inputNames?: string[];
    trainingDataset: string;
    license: string;
    supportedCategories: string[];
    unsupportedCategories: string[];
    validationMetrics: Record<string, number | string>;
    artifactPath: string;
    checksumSha256: string;
    sizeBytes: number;
  }>;
  benchmarkSummary?: Record<string, unknown>;
}

let cachedSessions: OnnxModelSessions | null = null;
let loadingPromise: Promise<OnnxModelSessions> | null = null;

export function resetModelSessionsForTesting(): void {
  cachedSessions = null;
  loadingPromise = null;
}

/**
 * Detect whether WebGPU is genuinely available and verify ONNX Runtime WASM fallback.
 * Single-threaded WASM is preferred on iOS Safari for thermal/battery efficiency and zero COOP/COEP issues.
 */
export async function loadOnnxModels(preferWebGpu = false): Promise<OnnxModelSessions> {
  if (cachedSessions) return cachedSessions;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const t0 = performance.now();
    // Self-hosted WASM binaries (100% offline PWA compatible; zero external CDN calls)
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = 'error';

    const hasWebGpu =
      preferWebGpu && typeof navigator !== 'undefined' && 'gpu' in navigator && (navigator as unknown as { gpu?: unknown }).gpu != null;

    const providers: ort.InferenceSession.ExecutionProviderConfig[] = hasWebGpu ? ['webgpu', 'wasm'] : ['wasm'];

    const fetchSafe = async (url: string): Promise<Response> => {
      try {
        return await fetch(url);
      } catch {
        // Fallback for strict/incognito HTTP cache write limits (e.g. ERR_CACHE_WRITE_FAILURE on >10MB ONNX)
        return await fetch(url, { cache: 'no-store' });
      }
    };

    const [manifestRes, melRes, mapRes] = await Promise.all([
      fetchSafe('/models/model_manifest.json'),
      fetchSafe('/models/yamnet_mel_matrix.json'),
      fetchSafe('/models/yamnet_class_map.json'),
    ]);

    if (!manifestRes.ok || !melRes.ok || !mapRes.ok) {
      throw new Error('Required ML model metadata files are missing or unreachable.');
    }

    const manifest = (await manifestRes.json()) as ModelManifest;
    const melArr = (await melRes.json()) as number[];
    const classMap = (await mapRes.json()) as string[];
    const melMatrix = Float32Array.from(melArr);

    const createSession = async (url: string): Promise<ort.InferenceSession> => {
      const resp = await fetchSafe(url);
      if (!resp.ok) {
        throw new Error(`Missing model artifact: ${url} (${resp.status})`);
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength < 1024) {
        throw new Error(`Corrupted or truncated model file: ${url}`);
      }
      return ort.InferenceSession.create(buf, {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
      });
    };

    const yamnet = await createSession('/models/yamnet_core.onnx');
    const stageA = await createSession('/models/cattalk_stage_a.onnx');
    const stageB = await createSession('/models/cattalk_stage_b_context.onnx');

    const sessions: OnnxModelSessions = {
      yamnet,
      stageA,
      stageB,
      melMatrix,
      classMap,
      manifest,
      executionProvider: hasWebGpu ? 'webgpu' : 'wasm',
      loadTimeMs: Math.round(performance.now() - t0),
    };
    cachedSessions = sessions;
    return sessions;
  })().catch((err) => {
    loadingPromise = null;
    throw err;
  });

  return loadingPromise;
}

export async function runStageAAndBInference(
  sessions: OnnxModelSessions,
  patches: Float32Array,
  numPatches: number,
  dspVector46: Float32Array,
  logMelFrames192x64?: Float32Array
): Promise<{
  yamnetMeanScores521: Float32Array;
  yamnetMaxScores521: Float32Array;
  yamnetEmbMean1024: Float32Array;
  yamnetEmbPooled3072: Float32Array;
  stageAProbs5: Float32Array;
  stageBProbs3: Float32Array;
  inferenceLatencyMs: number;
}> {
  const t0 = performance.now();
  const patchTensor = new ort.Tensor('float32', patches, [numPatches, 96, 64]);
  const ymOut = await sessions.yamnet.run({ mel_patches: patchTensor });

  const scoresTensor = ymOut['scores'];
  const embTensor = ymOut['embeddings'];
  if (!scoresTensor || !embTensor) {
    throw new Error('Unexpected YAMNet ONNX output names.');
  }

  const scData = scoresTensor.data as Float32Array;
  const emData = embTensor.data as Float32Array;

  const scMean = new Float32Array(521);
  const scMax = new Float32Array(521);
  for (let p = 0; p < numPatches; p++) {
    const off = p * 521;
    for (let c = 0; c < 521; c++) {
      const v = scData[off + c]!;
      scMean[c]! += v;
      if (v > scMax[c]!) scMax[c] = v;
    }
  }
  for (let c = 0; c < 521; c++) scMean[c]! /= numPatches;

  const emMean = new Float32Array(1024);
  const emStd = new Float32Array(1024);
  const emMax = new Float32Array(1024);
  emMax.fill(-Infinity);

  for (let p = 0; p < numPatches; p++) {
    const off = p * 1024;
    for (let d = 0; d < 1024; d++) {
      const v = emData[off + d]!;
      emMean[d]! += v;
      if (v > emMax[d]!) emMax[d] = v;
    }
  }
  for (let d = 0; d < 1024; d++) emMean[d]! /= numPatches;

  if (numPatches > 1) {
    for (let p = 0; p < numPatches; p++) {
      const off = p * 1024;
      for (let d = 0; d < 1024; d++) {
        const diff = emData[off + d]! - emMean[d]!;
        emStd[d]! += diff * diff;
      }
    }
    for (let d = 0; d < 1024; d++) emStd[d] = Math.sqrt(emStd[d]! / numPatches);
  }

  const emPooled = new Float32Array(3072);
  emPooled.set(emMean, 0);
  emPooled.set(emStd, 1024);
  emPooled.set(emMax, 2048);

  // Stage A: [1, 3118] = [emMean(1024), emStd(1024), emMax(1024), dspVector(46)]
  const stageAInput = new Float32Array(3118);
  stageAInput.set(emPooled, 0);
  stageAInput.set(dspVector46, 3072);

  const stageAOut = await sessions.stageA.run({
    features: new ort.Tensor('float32', stageAInput, [1, 3118]),
  });
  const stageAProbs5 = (stageAOut['probabilities']?.data as Float32Array) ?? new Float32Array(5);

  // Stage B: dynamically bind exact input tensors defined by manifest
  const stageBMeta = sessions.manifest.models.find((m) => m.modelId === 'cattalk-stage-b-context-v1');
  const inputNames = stageBMeta?.inputNames ?? sessions.stageB.inputNames;
  const feedsB: Record<string, ort.Tensor> = {};
  for (const name of inputNames) {
    if (name === 'yamnet_embeddings') {
      feedsB[name] = new ort.Tensor('float32', emPooled, [1, 3072]);
    } else if (name === 'dsp_features') {
      feedsB[name] = new ort.Tensor('float32', dspVector46, [1, 46]);
    } else if (name === 'log_mel' && logMelFrames192x64) {
      feedsB[name] = new ort.Tensor('float32', logMelFrames192x64, [1, 192, 64]);
    }
  }
  const stageBOut = await sessions.stageB.run(feedsB);
  const stageBProbs3 = (stageBOut['probabilities']?.data as Float32Array) ?? new Float32Array([0.33, 0.34, 0.33]);

  return {
    yamnetMeanScores521: scMean,
    yamnetMaxScores521: scMax,
    yamnetEmbMean1024: emMean,
    yamnetEmbPooled3072: emPooled,
    stageAProbs5,
    stageBProbs3,
    inferenceLatencyMs: Math.round(performance.now() - t0),
  };
}
