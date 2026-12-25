// Browser Warsh Acoustic Phoneme & Tashkeel Recognition Engine
// Runs safisaf5/salam-warsh (fp32 ONNX, 79 MB, trained on 84,331 Warsh clips)
// directly inside the browser via onnxruntime-web WASM with Cache API persistence.

import { computeWhisperMel, resampleTo16k } from "./mel.js";
import { decodeCTC, verifyRecitation } from "./verifier.js";

const MODEL_URL = "https://huggingface.co/safisaf5/salam-warsh/resolve/main/onnx/model-fp32.onnx";
const MODEL_CACHE = "warsh-acoustic-model-v2";
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

let ortSession = null;
let loadingPromise = null;

/**
 * Fetch model bytes with Cache API persistence & progress callback.
 */
async function fetchModelBytes(onProgress) {
  if ("caches" in window) {
    try {
      const cache = await caches.open(MODEL_CACHE);
      const cached = await cache.match(MODEL_URL);
      if (cached) {
        onProgress?.({ stage: "cache", pct: 100, msg: "تم تحميل نموذج ورش الصوتي من الذاكرة المحلية" });
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) {}
  }

  onProgress?.({ stage: "download", pct: 0, msg: "جارٍ تنزيل نموذج ورش الصوتي الدقيق (79 ميغابايت — مرة واحدة فقط)..." });
  const resp = await fetch(MODEL_URL, { mode: "cors" });
  if (!resp.ok) throw new Error(`تعذر تنزيل النموذج الصوتي (HTTP ${resp.status})`);

  const total = Number(resp.headers.get("content-length")) || 82524290;
  const reader = resp.body?.getReader();
  let bytes;

  if (reader) {
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const pct = Math.min(99, Math.round((loaded / total) * 100));
      onProgress?.({
        stage: "download",
        pct,
        msg: `جارٍ تنزيل نموذج ورش الصوتي... ${pct}% (${(loaded / 1048576).toFixed(1)} / ${(total / 1048576).toFixed(1)} MB)`
      });
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) { bytes.set(c, offset); offset += c.byteLength; }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  // Save in Cache API for instant offline reuse
  if ("caches" in window) {
    try {
      const cache = await caches.open(MODEL_CACHE);
      await cache.put(MODEL_URL, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (_) {}
  }
  return bytes;
}

/**
 * Initialize ONNX Runtime Web and load safisaf5/salam-warsh model.
 */
export async function loadWarshModel(onProgress) {
  if (ortSession) return ortSession;
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    if (!window.ort) {
      throw new Error("مكتبة onnxruntime-web غير محمّلة");
    }
    window.ort.env.wasm.wasmPaths = ORT_BASE;
    // Single-threaded WASM works everywhere (no SharedArrayBuffer / COOP-COEP needed)
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.simd = true;

    const bytes = await fetchModelBytes(onProgress);
    onProgress?.({ stage: "init", pct: 99, msg: "جارٍ تهيئة محرك التحقق الصوتي..." });
    ortSession = await window.ort.InferenceSession.create(bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all"
    });
    onProgress?.({ stage: "ready", pct: 100, msg: "نموذج ورش الصوتي جاهز (دقة الفونيمات والتشكيل)" });
    return ortSession;
  })();

  try {
    return await loadingPromise;
  } catch (err) {
    loadingPromise = null;
    throw err;
  }
}

export function isModelLoaded() {
  return !!ortSession;
}

/**
 * Run Warsh CTC acoustic phoneme recognition on 16 kHz mono Float32Array audio.
 */
export async function analyzeWarshAudio(audio16k, refWords, opts = {}) {
  const session = await loadWarshModel(opts.onProgress);

  // Trim leading/trailing near-silence (gentle gate) while keeping 120ms margin
  const trimmed = trimSilence(audio16k, 16000);
  if (trimmed.length < 16000 * 0.18) {
    throw new Error("التسجيل قصير جدًا أو لم يُلتقط صوت واضح — تكلّم بوضوح قرب الميكروفون");
  }

  // Cap at 28.5 seconds (model limit is 30s including 0.8s silence padding)
  const maxSamples = Math.floor(16000 * 28.5);
  const clipped = trimmed.length > maxSamples ? trimmed.subarray(0, maxSamples) : trimmed;

  // Peak-normalize quiet microphone recordings gently (avoid boosting pure noise)
  let peak = 0;
  for (let i = 0; i < clipped.length; i++) {
    const a = Math.abs(clipped[i]);
    if (a > peak) peak = a;
  }
  const normalized = new Float32Array(clipped.length);
  const gain = peak > 0.015 ? Math.min(3.5, 0.85 / peak) : 1.0;
  for (let i = 0; i < clipped.length; i++) normalized[i] = Math.max(-1, Math.min(1, clipped[i] * gain));

  const t0 = performance.now();
  const { data: melData, frames, paddedDuration } = computeWhisperMel(normalized);
  if (frames < 4) throw new Error("الصوت المسجّل غير كافٍ للتحليل");

  const melTensor = new window.ort.Tensor("float32", melData, [1, 80, frames]);
  // riwaya = 1 selects Warsh 'an Nafi' inside safisaf5/salam-warsh!
  const riwayaTensor = new window.ort.Tensor("int64", BigInt64Array.from([1n]), [1]);

  const outputs = await session.run({ mel: melTensor, riwaya: riwayaTensor });
  const lpTensor = outputs.logprobs || Object.values(outputs)[0];
  const [_, T, V] = lpTensor.dims;

  const decoded = decodeCTC(lpTensor.data, T, V, paddedDuration);
  const verification = verifyRecitation(refWords, decoded, {
    confidenceThreshold: opts.confidenceThreshold ?? 0.70,
    singleWord: !!opts.singleWord
  });

  return {
    ...verification,
    decoded,
    durationSec: clipped.length / 16000,
    inferenceMs: Math.round(performance.now() - t0)
  };
}

function trimSilence(audio, sr) {
  const win = Math.floor(sr * 0.02); // 20ms
  let maxRms = 0;
  const energies = [];
  for (let i = 0; i < audio.length; i += win) {
    let sum = 0;
    const end = Math.min(audio.length, i + win);
    for (let j = i; j < end; j++) sum += audio[j] * audio[j];
    const rms = Math.sqrt(sum / Math.max(1, end - i));
    energies.push(rms);
    if (rms > maxRms) maxRms = rms;
  }
  if (maxRms < 0.004) return audio.subarray(0, 0);
  const thr = Math.max(0.004, maxRms * 0.06);
  let first = 0, last = energies.length - 1;
  while (first < energies.length && energies[first] < thr) first++;
  while (last > first && energies[last] < thr) last--;
  const pad = Math.floor(sr * 0.12);
  const start = Math.max(0, first * win - pad);
  const end = Math.min(audio.length, (last + 1) * win + pad);
  return audio.subarray(start, end);
}

/**
 * Clean microphone recorder returning 16 kHz mono Float32Array + live RMS level callback.
 */
export class MicRecorder {
  constructor({ onLevel, onTick, maxSec = 28 } = {}) {
    this.onLevel = onLevel;
    this.onTick = onTick;
    this.maxSec = maxSec;
    this.stream = null;
    this.ctx = null;
    this.proc = null;
    this.chunks = [];
    this.sampleRate = 16000;
    this.startTime = 0;
    this.timer = null;
    this.active = false;
  }

  async start(onAutoStop) {
    if (this.active) return;
    this.chunks = [];
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    this.sampleRate = this.ctx.sampleRate;
    const src = this.ctx.createMediaStreamSource(this.stream);
    const proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.proc = proc;

    proc.onaudioprocess = (e) => {
      if (!this.active) return;
      const input = e.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input.length);
      copy.set(input);
      this.chunks.push(copy);

      if (this.onLevel) {
        let s = 0;
        for (let i = 0; i < input.length; i += 4) s += input[i] * input[i];
        const rms = Math.sqrt(s / (input.length / 4));
        this.onLevel(Math.min(1, rms * 6));
      }
    };

    src.connect(proc);
    proc.connect(this.ctx.destination);
    this.active = true;
    this.startTime = performance.now();

    this.timer = setInterval(() => {
      const sec = (performance.now() - this.startTime) / 1000;
      this.onTick?.(sec);
      if (sec >= this.maxSec) {
        onAutoStop?.();
      }
    }, 100);
  }

  async stop() {
    if (!this.active) return new Float32Array(0);
    this.active = false;
    clearInterval(this.timer);
    try { this.proc?.disconnect(); } catch (_) {}
    try { this.stream?.getTracks().forEach(t => t.stop()); } catch (_) {}
    const rate = this.sampleRate;
    try { await this.ctx?.close(); } catch (_) {}

    let total = 0;
    for (const c of this.chunks) total += c.length;
    const merged = new Float32Array(total);
    let offset = 0;
    for (const c of this.chunks) { merged.set(c, offset); offset += c.length; }
    this.chunks = [];

    if (rate === 16000) return merged;
    // Use high-quality OfflineAudioContext resampling when available
    try {
      const targetLen = Math.ceil((merged.length * 16000) / rate);
      const off = new OfflineAudioContext(1, targetLen, 16000);
      const buf = off.createBuffer(1, merged.length, rate);
      buf.copyToChannel(merged, 0);
      const src = off.createBufferSource();
      src.buffer = buf;
      src.connect(off.destination);
      src.start(0);
      const rendered = await off.startRendering();
      return rendered.getChannelData(0);
    } catch (_) {
      return resampleTo16k(merged, rate);
    }
  }
}
