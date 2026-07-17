# RL Sinhala Transcriber

Sri Lanka's own in-browser Sinhala audio/video → text transcription tool.
Upload an MP3, MP4, WAV, M4A, OGG or WEBM file and get a Sinhala transcript —
powered by OpenAI's **Whisper** speech-recognition model, running entirely
inside the visitor's browser via [transformers.js](https://github.com/huggingface/transformers.js)
(WebGPU when available, WASM/CPU otherwise).

**No server. No API key. No file ever leaves the user's device.**

## Features

- 🎙️ Drag-and-drop or click-to-browse upload for audio/video files
- 🧠 Three Whisper model sizes (Tiny / Base / Small) — trade off speed vs. accuracy
- ⚡ Automatic WebGPU acceleration with WASM/CPU fallback
- 🧵 **Runs entirely in a Web Worker** — the page (and the rest of the computer)
  never freezes or shows "Not Responding," even on long files or weak PCs
- 🧩 **Chunk-by-chunk streaming** — long audio is split into ~28s pieces and
  transcribed one at a time, with the transcript updating live after each
  piece instead of making you wait for the whole file
- 🖥️ **Optional local model folder mode** — pre-download a model manually and
  point the tool at that folder; it loads straight from disk with **no
  network download and no browser cache writes**, which avoids the slowdown
  some machines see when the browser caches a large model
- 📝 Editable transcript output with live character/word count
- 📋 Copy to clipboard
- ⬇️ Download as `.txt`
- 🎬 Download as `.srt` (subtitles with timestamps) — great for video creators
- 🌙 Dark, professional "Night Tea Estate" theme
- 📱 Fully responsive

## How it works

`worker.js` loads [`@huggingface/transformers`](https://www.npmjs.com/package/@huggingface/transformers)
from a CDN inside a dedicated Web Worker and runs the
`automatic-speech-recognition` pipeline with a Whisper model, forcing
`language: "sinhala"`. `script.js` (main thread) only handles UI, decodes the
uploaded file's audio track to 16kHz mono via the Web Audio API, splits it
into chunks, and hands each chunk to the worker — the model itself never
runs on the main thread, so the tab and OS stay responsive throughout.
Nothing is ever uploaded to a server.

### Default mode (browser cache)
The first time a visitor uses a given model size, their browser downloads
the model weights from the Hugging Face CDN and caches them (via the Cache
API), so subsequent visits are fast. On lower-spec machines this first
download/cache step can be heavy — see "Local model mode" below to skip it.

### Local model storage folder (skip repeated downloads/cache)
Click **"🖥️ Model එක Computer එකේ Folder එකක Save කරගන්න"** and pick any folder.
From then on the tool manages that folder itself:

- If the needed model files aren't in the folder yet, the tool downloads them
  once from Hugging Face and **saves a copy straight into the folder** (via
  the File System Access API) — no browser Cache Storage bloat.
- On every later run (this session or a future visit, once you reconnect the
  folder), the tool checks the folder first and reads matching files
  straight from disk — no network call at all.
- If you already have a previously-downloaded model folder, the tool
  detects the existing files automatically and uses them as-is.

This only works in Chromium-based browsers (Chrome, Edge) that support the
File System Access API; unsupported browsers automatically fall back to the
normal browser-cache mode, with a note explaining why.

## Hosting on GitHub Pages

This is a static site — no build step required.

1. Push `index.html`, `style.css`, `script.js`, and `worker.js` to a GitHub repository.
2. Go to **Settings → Pages**.
3. Under **Source**, choose the branch (usually `main`) and root folder `/`.
4. Save — GitHub will give you a URL like
   `https://<username>.github.io/<repo-name>/`.

That's it. No Node build, no server, no environment variables.

## Why the transcript sometimes came out in English (and the fix)

Whisper's smaller checkpoints (`tiny`, `base`, `small`) were trained on very
little Sinhala audio. Even when you force `language: "sinhala"`, they can
silently "translate" instead of transcribe — this is a
[documented Whisper limitation](https://huggingface.co/openai/whisper-large-v3/discussions/71),
not a bug in this tool's code.

**Fix applied:** the default/recommended model is now
[`onnx-community/whisper-large-v3-turbo`](https://huggingface.co/onnx-community/whisper-large-v3-turbo) —
a pruned, ONNX-converted version of OpenAI's Whisper large-v3 that correctly
detects and transcribes low-resource languages like Sinhala instead of
translating them. It's a larger download (roughly 900MB–1.5GB depending on
quantization) but is what community WebGPU-in-browser Whisper demos use for
reliable multilingual output. The `Small`/`Base` options are still available
(faster, smaller) but are labeled as unreliable for Sinhala, and the tool
shows a warning toast if it detects the output has drifted into English.

For best results:
- Use the **Large-v3 Turbo** model (the default/recommended option).
- Use a recording with minimal background noise.
- Shorter, clearer speech transcribes more reliably than long noisy audio.

## Credits

Developed by **V.P.R. Lakshan Vidanapathirana** — [lakshan.vercel.app](https://lakshan.vercel.app)
