/* ============================================================
   RL Sinhala Transcriber — script.js
   Main-thread UI logic. All heavy AI work (model load +
   transcription) runs inside worker.js so the page and the
   rest of the computer never freeze. Audio is transcribed in
   sequential chunks, with the transcript updating live as each
   chunk finishes.
   By V.P.R. Lakshan Vidanapathirana — lakshan.vercel.app
   ============================================================ */

const MODEL_MAP = {
  turbo: "onnx-community/whisper-large-v3-turbo",
  small: "Xenova/whisper-small",
  base: "Xenova/whisper-base",
};
// Small/older Whisper checkpoints are known to mistranslate low-resource
// languages like Sinhala into English even when a language is forced.
// whisper-large-v3-turbo does not have this problem — it correctly detects
// and transcribes in the spoken language.
const UNRELIABLE_SINHALA_MODELS = new Set(["small", "base"]);
const CHUNK_SECONDS = 28; // per-chunk audio length sent to the model
const SAMPLE_RATE = 16000;

/* ---------------- DOM refs ---------------- */
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const fileInfo = document.getElementById("fileInfo");
const fileNameEl = document.getElementById("fileName");
const fileMetaEl = document.getElementById("fileMeta");
const removeFileBtn = document.getElementById("removeFileBtn");
const audioPreview = document.getElementById("audioPreview");
const videoPreview = document.getElementById("videoPreview");

const transcribeBtn = document.getElementById("transcribeBtn");
const progressBlock = document.getElementById("progressBlock");
const progressLabel = document.getElementById("progressLabel");
const progressPct = document.getElementById("progressPct");
const progressFill = document.getElementById("progressFill");
const progressNote = document.getElementById("progressNote");

const transcriptOutput = document.getElementById("transcriptOutput");
const charCountEl = document.getElementById("charCount");
const wordCountEl = document.getElementById("wordCount");
const copyBtn = document.getElementById("copyBtn");
const downloadTxtBtn = document.getElementById("downloadTxtBtn");
const downloadSrtBtn = document.getElementById("downloadSrtBtn");
const clearOutputBtn = document.getElementById("clearOutputBtn");
const engineBadge = document.getElementById("engineBadge");
const toast = document.getElementById("toast");
const copyYearEl = document.getElementById("copyYear");

const pickStorageFolderBtn = document.getElementById("pickStorageFolderBtn");
const storageStatus = document.getElementById("storageStatus");
const unsupportedNote = document.getElementById("unsupportedNote");

copyYearEl.textContent = new Date().getFullYear();

/* ---------------- state ---------------- */
let currentFile = null;
let currentFileURL = null;
let isVideo = false;
let lastChunks = null; // for .srt export
let device = "wasm";
let storageDirHandle = null; // FileSystemDirectoryHandle the tool downloads model files into

/* ---------------- worker setup ---------------- */
const worker = new Worker("worker.js", { type: "module" });

let modelReadyResolve = null;
let modelReadyReject = null;
let loadProgressCb = null;
const chunkResolvers = new Map();

worker.onmessage = (e) => {
  const msg = e.data || {};
  switch (msg.type) {
    case "load-progress":
      if (loadProgressCb) loadProgressCb(msg.data);
      break;
    case "model-ready":
      if (modelReadyResolve) { modelReadyResolve(); modelReadyResolve = null; modelReadyReject = null; }
      break;
    case "chunk-result": {
      const resolver = chunkResolvers.get(msg.chunkIndex);
      if (resolver) { resolver.resolve(msg); chunkResolvers.delete(msg.chunkIndex); }
      break;
    }
    case "disk-cache-write":
      // A model file was downloaded and saved to the chosen folder for next time.
      break;
    case "disk-cache-hit":
      // A model file was read straight from the chosen folder (no download).
      break;
    case "storage-write-error":
      console.warn("Could not save to folder:", msg.message);
      break;
    case "error": {
      if (msg.chunkIndex != null && chunkResolvers.has(msg.chunkIndex)) {
        chunkResolvers.get(msg.chunkIndex).reject(new Error(msg.message));
        chunkResolvers.delete(msg.chunkIndex);
      } else if (modelReadyReject) {
        modelReadyReject(new Error(msg.message));
        modelReadyResolve = null;
        modelReadyReject = null;
      } else {
        console.error(msg.message);
      }
      break;
    }
    default:
      break;
  }
};

function loadModelInWorker(modelSize, onProgress) {
  return new Promise((resolve, reject) => {
    modelReadyResolve = resolve;
    modelReadyReject = reject;
    loadProgressCb = onProgress;
    worker.postMessage({
      type: "load-model",
      modelSize,
      device,
      modelId: MODEL_MAP[modelSize],
    });
  });
}

function transcribeChunkInWorker(audio, chunkIndex, totalChunks, timeOffset) {
  return new Promise((resolve, reject) => {
    chunkResolvers.set(chunkIndex, { resolve, reject });
    // Transfer the underlying buffer — avoids copying large audio data.
    worker.postMessage(
      { type: "transcribe-chunk", audio, chunkIndex, totalChunks, timeOffset },
      [audio.buffer]
    );
  });
}

/* ---------------- engine / device detection ---------------- */
(async function detectEngine() {
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        device = "webgpu";
        engineBadge.textContent = "Engine: WebGPU ⚡";
        return;
      }
    }
  } catch (e) {
    /* fall through to wasm */
  }
  device = "wasm";
  engineBadge.textContent = "Engine: CPU (WASM)";
})();

/* ---------------- toast helper ---------------- */
let toastTimer = null;
function showToast(msg) {
  toast.textContent = msg;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), 3200);
}

/* ---------------- model storage folder (File System Access API) ---------------- */
const STORAGE_SUPPORTED = "showDirectoryPicker" in window;
const IDB_NAME = "rl-sinhala-transcriber";
const IDB_STORE = "handles";
const IDB_KEY = "modelStorageDir";

function idbOpen() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(IDB_STORE);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function idbSet(key, value) {
  const db = await idbOpen();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, "readwrite");
    tx.objectStore(IDB_STORE).put(value, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
async function idbGet(key) {
  const db = await idbOpen();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(IDB_STORE, "readonly");
    const req = tx.objectStore(IDB_STORE).get(key);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function activateStorageFolder(handle) {
  storageDirHandle = handle;
  worker.postMessage({ type: "set-storage-handle", handle });
  storageStatus.innerHTML = `✓ <strong>${handle.name}</strong> folder එකට connect විය — model files එතනට save/load වේ (cache/download නැවත වෙන්නේ නෑ).`;
  pickStorageFolderBtn.textContent = "📁 වෙනස් Folder එකක් තෝරන්න";
  delete pickStorageFolderBtn.dataset.reconnect;
}

async function initStorageFolder() {
  if (!STORAGE_SUPPORTED) {
    unsupportedNote.hidden = false;
    pickStorageFolderBtn.hidden = true;
    return;
  }
  try {
    const saved = await idbGet(IDB_KEY);
    if (!saved) return;
    const perm = await saved.queryPermission({ mode: "readwrite" });
    if (perm === "granted") {
      activateStorageFolder(saved);
    } else {
      storageStatus.innerHTML = `🔌 කලින් තෝරාගත් <strong>${saved.name}</strong> folder එකට reconnect වීමට click කරන්න.`;
      pickStorageFolderBtn.textContent = `🔌 ${saved.name} වෙත Reconnect වෙන්න`;
      pickStorageFolderBtn.dataset.reconnect = "1";
    }
  } catch (e) {
    /* nothing saved yet — fine, default state stays */
  }
}
initStorageFolder();

pickStorageFolderBtn.addEventListener("click", async () => {
  try {
    if (pickStorageFolderBtn.dataset.reconnect === "1") {
      const saved = await idbGet(IDB_KEY);
      const perm = await saved.requestPermission({ mode: "readwrite" });
      if (perm === "granted") {
        activateStorageFolder(saved);
        showToast("✓ Folder එකට reconnect විය");
      } else {
        showToast("⚠ Permission ලැබුණේ නෑ");
      }
      return;
    }
    const handle = await window.showDirectoryPicker({ mode: "readwrite" });
    await idbSet(IDB_KEY, handle);
    activateStorageFolder(handle);
    showToast("✓ Folder එක save කරගන්නා ලදී");
  } catch (e) {
    if (e && e.name !== "AbortError") {
      console.error(e);
      showToast("⚠ Folder select කිරීමේ දෝෂයක්");
    }
  }
});

/* ---------------- file handling ---------------- */
function humanSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function acceptFile(file) {
  if (!file) return;
  const okType = /audio|video/.test(file.type) ||
    /\.(mp3|mp4|wav|m4a|aac|ogg|webm|mov)$/i.test(file.name);
  if (!okType) {
    showToast("⚠ කරුණාකර audio හෝ video ෆයිල් එකක් තෝරන්න");
    return;
  }

  currentFile = file;
  isVideo = /video/.test(file.type) || /\.(mp4|webm|mov)$/i.test(file.name);

  if (currentFileURL) URL.revokeObjectURL(currentFileURL);
  currentFileURL = URL.createObjectURL(file);

  fileNameEl.textContent = file.name;
  fileMetaEl.textContent = `${humanSize(file.size)} · ${file.type || "unknown type"}`;
  fileInfo.hidden = false;

  if (isVideo) {
    videoPreview.src = currentFileURL;
    videoPreview.hidden = false;
    audioPreview.hidden = true;
    audioPreview.removeAttribute("src");
  } else {
    audioPreview.src = currentFileURL;
    audioPreview.hidden = false;
    videoPreview.hidden = true;
    videoPreview.removeAttribute("src");
  }

  transcribeBtn.disabled = false;
  dropzone.querySelector(".dz-title").textContent = "ෆයිල් එක තෝරාගෙන ඇත ✓ — වෙනස් කිරීමට නැවත click කරන්න";
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", (e) => acceptFile(e.target.files[0]));

["dragenter", "dragover"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });
});
["dragleave", "drop"].forEach((evt) => {
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  });
});
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  acceptFile(file);
});

removeFileBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  currentFile = null;
  fileInput.value = "";
  fileInfo.hidden = true;
  transcribeBtn.disabled = true;
  dropzone.querySelector(".dz-title").textContent = "ෆයිල් එක මෙතනට drag කරන්න, හෝ Browse කරන්න";
  if (currentFileURL) { URL.revokeObjectURL(currentFileURL); currentFileURL = null; }
});

/* ---------------- audio decode + resample to 16kHz mono (main thread) ---------------- */
async function fileToMono16k(file) {
  const arrayBuffer = await file.arrayBuffer();
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const decodeCtx = new AudioCtx();
  const audioBuffer = await decodeCtx.decodeAudioData(arrayBuffer);
  decodeCtx.close();

  const offline = new OfflineAudioContext(
    1,
    Math.ceil(audioBuffer.duration * SAMPLE_RATE),
    SAMPLE_RATE
  );
  const source = offline.createBufferSource();
  source.buffer = audioBuffer;
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();
  return { data: rendered.getChannelData(0), duration: audioBuffer.duration };
}

function splitAudio(float32, chunkSeconds) {
  const chunkSize = chunkSeconds * SAMPLE_RATE;
  const chunks = [];
  for (let start = 0; start < float32.length; start += chunkSize) {
    const end = Math.min(start + chunkSize, float32.length);
    // .slice() copies — each chunk becomes an independent transferable buffer.
    chunks.push({ data: float32.slice(start, end), timeOffset: start / SAMPLE_RATE });
  }
  return chunks.length ? chunks : [{ data: float32, timeOffset: 0 }];
}

// Sinhala Unicode block is U+0D80–U+0DFF. If a non-trivial chunk of text
// comes back with no Sinhala characters at all, the model has likely
// drifted into English (a known issue with smaller Whisper checkpoints).
const SINHALA_RANGE = /[\u0D80-\u0DFF]/;
let englishDriftWarned = false;
function checkForEnglishDrift(text, modelSize) {
  if (englishDriftWarned) return;
  const trimmed = text.trim();
  if (trimmed.length < 8) return;
  if (!SINHALA_RANGE.test(trimmed) && /[a-zA-Z]{4,}/.test(trimmed)) {
    englishDriftWarned = true;
    const suggestion = UNRELIABLE_SINHALA_MODELS.has(modelSize)
      ? ' "Turbo" model එකට මාරු වී නැවත try කරන්න.'
      : "";
    showToast("⚠ Output එක English බවට හැරී ඇති බව පෙනේ." + suggestion);
  }
}

function setProgress(pct) {
  const clamped = Math.max(0, Math.min(100, pct));
  progressFill.style.width = clamped.toFixed(0) + "%";
  progressPct.textContent = clamped.toFixed(0) + "%";
}

/* ---------------- transcription flow ---------------- */
transcribeBtn.addEventListener("click", async () => {
  if (!currentFile) return;

  const modelSize = document.querySelector('input[name="modelSize"]:checked').value;

  transcribeBtn.disabled = true;
  copyBtn.disabled = true;
  downloadTxtBtn.disabled = true;
  downloadSrtBtn.disabled = true;
  clearOutputBtn.disabled = true;
  transcriptOutput.value = "";
  lastChunks = null;
  englishDriftWarned = false;
  updateCounts();
  progressBlock.hidden = false;

  try {
    // 1) Load model (in worker — page stays responsive)
    progressLabel.textContent = storageDirHandle
      ? `"${modelSize}" model එක folder එකෙන් load / download වෙමින්…`
      : `"${modelSize}" model download/load වෙමින්…`;
    progressNote.textContent = storageDirHandle
      ? "Folder එකේ already save කරගත් files නම් network එකකින් තොරව කෙලින්ම load වේ; නැති ඒවා පමණක් download කර folder එකටම save වේ."
      : "පළමු වතාවේ පමණි — ඊළඟට browser cache එකෙන් ඉක්මනින් load වේ.";
    setProgress(0);

    const fileProgress = new Map();
    await loadModelInWorker(modelSize, (p) => {
      if (p.status === "progress" && p.file) {
        fileProgress.set(p.file, p.progress || 0);
        const values = Array.from(fileProgress.values());
        const avg = values.reduce((a, b) => a + b, 0) / values.length;
        setProgress(avg);
      }
    });

    // 2) Decode + resample audio on main thread (fast, then handed off)
    progressLabel.textContent = "Audio decode වෙමින්…";
    progressNote.textContent = "";
    setProgress(0);
    const { data: audioData, duration } = await fileToMono16k(currentFile);

    // 3) Split into chunks and transcribe sequentially in the worker,
    //    streaming each chunk's text into the transcript as it lands.
    const chunks = splitAudio(audioData, CHUNK_SECONDS);
    let combinedText = "";
    const combinedChunks = [];

    for (let i = 0; i < chunks.length; i++) {
      progressLabel.textContent = `සිංහල පෙළට හරවමින්… (කොටස ${i + 1}/${chunks.length})`;
      progressNote.textContent = `මුළු කාලසීමාව: ~${Math.round(duration)} තත්පර`;

      const result = await transcribeChunkInWorker(chunks[i].data, i, chunks.length, chunks[i].timeOffset);

      const pieceText = (result.text || "").trim();
      if (pieceText) {
        combinedText += (combinedText ? " " : "") + pieceText;
        transcriptOutput.value = combinedText;
        updateCounts();
        copyBtn.disabled = false;
        downloadTxtBtn.disabled = false;
        clearOutputBtn.disabled = false;
        checkForEnglishDrift(pieceText, modelSize);
      }

      (result.chunks || []).forEach((c) => {
        const [s, en] = c.timestamp || [0, 0];
        combinedChunks.push({
          text: c.text || "",
          timestamp: [(s ?? 0) + result.timeOffset, (en ?? s ?? 0) + result.timeOffset],
        });
      });
      lastChunks = combinedChunks;
      downloadSrtBtn.disabled = !(lastChunks && lastChunks.length);

      setProgress(((i + 1) / chunks.length) * 100);
    }

    progressLabel.textContent = "සම්පූර්ණයි ✓";
    progressNote.textContent = "";
    showToast(combinedText ? "✓ Transcript එක සම්පූර්ණයි" : "හඬක් හඳුනාගත නොහැකි විය");
    setTimeout(() => { progressBlock.hidden = true; }, 1500);
  } catch (err) {
    console.error(err);
    progressLabel.textContent = "දෝෂයක් ඇතිවිය";
    progressNote.textContent = String((err && err.message) || err);
    showToast("⚠ දෝෂයක් — console එක බලන්න");
  } finally {
    transcribeBtn.disabled = false;
  }
});

/* ---------------- counts ---------------- */
function updateCounts() {
  const text = transcriptOutput.value || "";
  const chars = text.length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  charCountEl.textContent = `${chars} අකුරු`;
  wordCountEl.textContent = `${words} වචන`;
}
transcriptOutput.addEventListener("input", () => {
  updateCounts();
  const hasText = transcriptOutput.value.trim().length > 0;
  copyBtn.disabled = !hasText;
  downloadTxtBtn.disabled = !hasText;
  clearOutputBtn.disabled = !hasText;
});

/* ---------------- output actions ---------------- */
copyBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(transcriptOutput.value);
    showToast("Copy කළා ✓");
  } catch {
    transcriptOutput.select();
    document.execCommand("copy");
    showToast("Copy කළා ✓");
  }
});

function downloadBlob(content, filename, type) {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

downloadTxtBtn.addEventListener("click", () => {
  const base = (currentFile && currentFile.name.replace(/\.[^.]+$/, "")) || "transcript";
  downloadBlob(transcriptOutput.value, `${base}.txt`, "text/plain;charset=utf-8");
  showToast("⬇ .txt බාගත විය");
});

function srtTimestamp(sec) {
  if (sec == null || Number.isNaN(sec)) sec = 0;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  const ms = Math.round((sec - Math.floor(sec)) * 1000);
  const pad = (n, l = 2) => String(n).padStart(l, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms, 3)}`;
}

downloadSrtBtn.addEventListener("click", () => {
  if (!lastChunks || !lastChunks.length) return;
  let srt = "";
  lastChunks.forEach((chunk, i) => {
    const [start, end] = chunk.timestamp || [0, 0];
    srt += `${i + 1}\n${srtTimestamp(start)} --> ${srtTimestamp(end ?? start + 2)}\n${(chunk.text || "").trim()}\n\n`;
  });
  const base = (currentFile && currentFile.name.replace(/\.[^.]+$/, "")) || "transcript";
  downloadBlob(srt, `${base}.srt`, "text/plain;charset=utf-8");
  showToast("⬇ .srt බාගත විය");
});

clearOutputBtn.addEventListener("click", () => {
  transcriptOutput.value = "";
  lastChunks = null;
  updateCounts();
  copyBtn.disabled = true;
  downloadTxtBtn.disabled = true;
  downloadSrtBtn.disabled = true;
  clearOutputBtn.disabled = true;
});
