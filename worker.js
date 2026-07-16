/* ============================================================
   RL Sinhala Transcriber — worker.js
   Runs entirely off the main thread so the page and the rest
   of the computer stay responsive while the model loads and
   while transcription runs (no "Not Responding" freezes).
   ============================================================ */

import {
  pipeline,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.2.4";

env.allowLocalModels = false;
env.useBrowserCache = true;

/* ---------- local-file interception (manual model folder mode) ---------- */
let localFileMap = null; // Map<string relPathSuffix, Blob>

function guessContentType(name) {
  if (name.endsWith(".json")) return "application/json";
  if (name.endsWith(".onnx")) return "application/octet-stream";
  if (name.endsWith(".txt")) return "text/plain";
  return "application/octet-stream";
}

const originalFetch = self.fetch.bind(self);
self.fetch = async function patchedFetch(input, init) {
  if (localFileMap && localFileMap.size) {
    const url = typeof input === "string" ? input : input.url;
    for (const [suffix, blob] of localFileMap) {
      if (suffix.length > 3 && url.endsWith(suffix)) {
        return new Response(blob, {
          status: 200,
          headers: { "Content-Type": guessContentType(suffix) },
        });
      }
    }
  }
  return originalFetch(input, init);
};

/* ---------- pipeline state ---------- */
let pipe = null;
let loadedKey = null;

self.onmessage = async (e) => {
  const msg = e.data || {};

  switch (msg.type) {
    case "set-local-files": {
      const files = msg.files || [];
      if (!files.length) {
        localFileMap = null;
        env.useBrowserCache = true;
        break;
      }
      localFileMap = new Map();
      for (const f of files) {
        const parts = f.relPath.split("/");
        localFileMap.set(f.relPath, f.blob);
        if (parts.length > 1) localFileMap.set(parts.slice(1).join("/"), f.blob);
        localFileMap.set(parts[parts.length - 1], f.blob);
      }
      env.useBrowserCache = false; // never touch disk cache in local mode
      pipe = null; // force reload with new source next time
      loadedKey = null;
      self.postMessage({ type: "local-files-ready", count: files.length });
      break;
    }

    case "clear-local-files": {
      localFileMap = null;
      env.useBrowserCache = true;
      pipe = null;
      loadedKey = null;
      break;
    }

    case "load-model": {
      const { modelSize, device, modelId } = msg;
      const key = `${modelSize}:${device}:${localFileMap ? "local" : "remote"}`;
      if (pipe && loadedKey === key) {
        self.postMessage({ type: "model-ready" });
        break;
      }
      try {
        const opts = {
          progress_callback: (p) => self.postMessage({ type: "load-progress", data: p }),
        };
        if (device === "webgpu") opts.device = "webgpu";
        pipe = await pipeline("automatic-speech-recognition", modelId, opts);
        loadedKey = key;
        self.postMessage({ type: "model-ready" });
      } catch (err) {
        self.postMessage({ type: "error", message: String((err && err.message) || err) });
      }
      break;
    }

    case "transcribe-chunk": {
      const { audio, chunkIndex, totalChunks, timeOffset } = msg;
      try {
        if (!pipe) throw new Error("Model not loaded yet");
        const output = await pipe(audio, {
          language: "sinhala",
          task: "transcribe",
          return_timestamps: true,
        });
        self.postMessage({
          type: "chunk-result",
          chunkIndex,
          totalChunks,
          timeOffset,
          text: output.text || "",
          chunks: output.chunks || [],
        });
      } catch (err) {
        self.postMessage({
          type: "error",
          chunkIndex,
          message: String((err && err.message) || err),
        });
      }
      break;
    }

    default:
      break;
  }
};
