/* ============================================================
   RL Sinhala Transcriber — worker.js
   Runs entirely off the main thread so the page and the rest
   of the computer stay responsive while the model loads and
   while transcription runs (no "Not Responding" freezes).

   Model storage: instead of the browser's own Cache Storage
   (which can bloat/slow some machines), this worker can read
   and write model files directly to a real folder on disk that
   the person picked via the File System Access API. On first
   use for a given model, files are downloaded once and saved
   into that folder; on every later use (this session or a
   future visit), matching files already in the folder are read
   straight from disk — no network call, no browser cache.
   ============================================================ */

import {
  pipeline,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.2.4";

env.allowLocalModels = false;
env.useBrowserCache = true; // used only when no storage folder has been picked

/* ---------- disk-backed model cache (File System Access API) ---------- */
let storageDirHandle = null; // FileSystemDirectoryHandle, set from main thread

function guessContentType(name) {
  if (name.endsWith(".json")) return "application/json";
  if (name.endsWith(".onnx")) return "application/octet-stream";
  if (name.endsWith(".txt")) return "text/plain";
  return "application/octet-stream";
}

// Turn a Hugging Face file URL into a stable relative path we can mirror
// on disk, e.g. ".../onnx-community/whisper-large-v3-turbo/resolve/main/onnx/x.onnx"
// -> "onnx-community/whisper-large-v3-turbo/onnx/x.onnx"
function urlToRelPath(url) {
  try {
    const u = new URL(url);
    return u.pathname.replace(/^\//, "").replace("/resolve/main/", "/");
  } catch {
    return null;
  }
}

async function getNestedFileHandle(rootHandle, relPath, create) {
  const parts = relPath.split("/").filter(Boolean);
  let dir = rootHandle;
  for (let i = 0; i < parts.length - 1; i++) {
    dir = await dir.getDirectoryHandle(parts[i], { create });
  }
  return dir.getFileHandle(parts[parts.length - 1], { create });
}

async function readFromDisk(relPath) {
  try {
    const fh = await getNestedFileHandle(storageDirHandle, relPath, false);
    const file = await fh.getFile();
    if (!file || file.size === 0) return null; // guard against empty/corrupted files

    if (relPath.endsWith(".json")) {
      // Validate JSON files before trusting them — a file left over from a
      // previously interrupted/raced write would otherwise fail deep inside
      // the model-loading code with a confusing "Unexpected end of JSON
      // input" error every single time. Treat invalid JSON as "not cached"
      // so it gets re-downloaded and overwritten instead.
      try {
        JSON.parse(await file.text());
      } catch {
        return null;
      }
    }
    return file;
  } catch {
    return null; // not cached yet
  }
}

async function writeToDisk(relPath, blob) {
  try {
    const fh = await getNestedFileHandle(storageDirHandle, relPath, true);
    const writable = await fh.createWritable();
    await writable.write(blob);
    await writable.close();
  } catch (err) {
    // Non-fatal — worst case the file just gets re-downloaded next time.
    self.postMessage({ type: "storage-write-error", message: String((err && err.message) || err) });
  }
}

// De-duplicate concurrent fetch+save for the same file: transformers.js
// requests several files in parallel, and without this, two requests for
// the same file could both decide "not cached yet" and write to disk at
// the same time, corrupting it. Every request for a given relPath now
// shares a single in-flight download+write.
const inFlightDownloads = new Map(); // relPath -> Promise<Blob>

function downloadAndCache(relPath, input, init) {
  if (inFlightDownloads.has(relPath)) return inFlightDownloads.get(relPath);
  const promise = (async () => {
    const resp = await originalFetch(input, init);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} for ${relPath}`);
    const blob = await resp.blob();
    await writeToDisk(relPath, blob); // awaited + serialized per relPath by this shared promise
    self.postMessage({ type: "disk-cache-write", file: relPath });
    return blob;
  })();
  inFlightDownloads.set(relPath, promise);
  promise.finally(() => inFlightDownloads.delete(relPath));
  return promise;
}

const originalFetch = self.fetch.bind(self);
self.fetch = async function patchedFetch(input, init) {
  const url = typeof input === "string" ? input : input.url;
  const isHFModelFile = /huggingface\.co\//.test(url);

  if (storageDirHandle && isHFModelFile) {
    const relPath = urlToRelPath(url);
    if (relPath) {
      const cached = await readFromDisk(relPath);
      if (cached) {
        self.postMessage({ type: "disk-cache-hit", file: relPath });
        return new Response(cached, {
          status: 200,
          headers: { "Content-Type": guessContentType(relPath), "Content-Length": String(cached.size) },
        });
      }
      try {
        const blob = await downloadAndCache(relPath, input, init);
        return new Response(blob, {
          status: 200,
          headers: { "Content-Type": guessContentType(relPath), "Content-Length": String(blob.size) },
        });
      } catch (err) {
        // Fall back to a plain network fetch (without disk caching) rather
        // than failing the whole model load over a storage hiccup.
        self.postMessage({ type: "storage-write-error", message: String((err && err.message) || err) });
        return originalFetch(input, init);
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
    case "set-storage-handle": {
      storageDirHandle = msg.handle || null;
      env.useBrowserCache = !storageDirHandle; // disk folder replaces browser cache entirely
      pipe = null; // force reload so the new source takes effect
      loadedKey = null;
      break;
    }

    case "clear-storage-handle": {
      storageDirHandle = null;
      env.useBrowserCache = true;
      pipe = null;
      loadedKey = null;
      break;
    }

    case "load-model": {
      const { modelSize, device, modelId } = msg;
      const key = `${modelSize}:${device}:${storageDirHandle ? "disk" : "cache"}`;
      if (pipe && loadedKey === key) {
        self.postMessage({ type: "model-ready" });
        break;
      }
      try {
        const opts = {
          progress_callback: (p) => self.postMessage({ type: "load-progress", data: p }),
        };
        if (device === "webgpu") {
          // Known-good config for Whisper on WebGPU (fp32 encoder + q4 decoder).
          // Other dtype combos are documented to error out or produce garbage.
          opts.device = "webgpu";
          opts.dtype = { encoder_model: "fp32", decoder_model_merged: "q4" };
        } else {
          opts.dtype = "q8"; // solid default for CPU/WASM
        }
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
