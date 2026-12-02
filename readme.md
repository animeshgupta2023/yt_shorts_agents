# YouTube Shorts Agent

**A modular AI media pipeline that turns long-form YouTube videos into polished, vertical Shorts.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![Whisper](https://img.shields.io/badge/ASR-faster--whisper-412991)
![YOLO](https://img.shields.io/badge/Vision-YOLOv8n-00FFFF)
![FFmpeg](https://img.shields.io/badge/Media-FFmpeg-007808)

This project combines YouTube ingestion, local speech recognition, LLM-based highlight selection, scene detection, person tracking, dynamic captions, and media rendering into one inspectable workflow. Intermediate files are retained in a per-video workspace, so every stage can be debugged, rerun, or reused independently.

## What the system does

The primary `run` command executes this pipeline:

```text
YouTube URL
    │
    ▼
yt-dlp ingestion ──► raw.mp4 + metadata.json
    │
    ▼
FFmpeg audio demux ──► 16 kHz mono WAV
    │
    ▼
faster-whisper ──► transcript.json + aligned_words.json
    │
    ▼
Gemini or local GGUF ──► ranked clips.json
    │
    ├──► shot detection + YOLOv8 person tracking
    │         └──► scene-aware 9:16 crop trajectory
    │
    ├──► word-to-clip subtitle generation
    │         └──► kinetic ASS subtitles
    │
    ▼
FFmpeg compositing ──► vertical Short MP4
```

## Recruiter and engineering highlights

- **End-to-end media AI pipeline:** implemented all major stages in Python, from URL ingestion through final MP4 export.
- **Structured LLM outputs:** Pydantic schemas validate generated clip metadata and prevent malformed highlight data from reaching rendering stages.
- **Cloud/local model flexibility:** uses Google Gemini with automatic fallback to a local Qwen GGUF model through `llama-cpp-python`.
- **Word-level speech intelligence:** faster-whisper/CTranslate2 produces segment and word timestamps for precise highlight boundaries and karaoke-style captions.
- **Automatic Hindi routing:** detects Hindi from an audio probe and switches to the bundled fine-tuned Whisper model when available.
- **Scene-aware subject reframing:** PySceneDetect identifies shot changes, YOLOv8n detects people, and smoothed crop keyframes keep the subject visually centered.
- **Production-style output:** FFmpeg generates 1080×1920 video, `-14 LUFS` audio normalization, ASS word highlighting, NVENC encoding, and libx264 fallback.
- **Artifact-based resumability:** all media, transcripts, candidate moments, trajectories, subtitles, and final clips are persisted for inspection and reruns.

---

## Features and implementation

### 1. YouTube and source ingestion

The ingestion module accepts a YouTube URL, extracts the 11-character video ID, and creates `workspace/<video-id>/`.

- Uses `yt-dlp` with a format selector for AVC/H.264 plus M4A when available.
- Limits source height with `ingest.max_height` (1080p by default).
- Retries with browser cookies when a clean download fails due to age gating or an access check.
- Downloads metadata including title, channel, description, duration, chapters, and replay heatmap.
- Demuxes audio to 16 kHz, mono, PCM 16-bit WAV using FFmpeg.
- Reuses existing `raw.mp4`, `audio.wav`, and `metadata.json` files automatically.
- Handles Deno-based `yt-dlp-ejs` challenge solving if Deno is installed.

**Implementation:** [`src/modules/ingest.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/ingest.py)

### 2. Speech transcription and word alignment

The transcription stage loads a local faster-whisper CTranslate2 model and processes the demuxed WAV.

- Supports tiny, base, small, medium, and large-v3 model mappings.
- Uses beam search, word timestamps, Silero VAD filtering, and silence-aware segmentation.
- Generates segment-level transcript text and an independent aligned-word list.
- Reads a 30-second language probe from the audio after skipping the normal opening period for longer videos.
- Switches from the configured base model to `models/whisper-hindi-small/` when Hindi is detected at a probability of at least 0.65.
- Downloads missing standard Whisper models from Hugging Face directly into `models/`.
- Releases model references and CUDA cache between stages.

**Implementation:** [`src/modules/transcribe.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/transcribe.py)

**Output files**

- `transcript.json`: segment IDs, segment timing, text, and word timing.
- `aligned_words.json`: a flat, ordered list of every aligned spoken word.

### 3. AI highlight mining

The miner converts the transcript into precise timestamped context and asks an LLM to identify standalone moments.

Two profiles are available:

| Mode | Intended content | Typical clip duration |
|---|---|---|
| `value` | Lessons, explanations, frameworks, analogies | 25–58 seconds |
| `viral` | Hooks, conflict, humor, reactions, surprising moments | 15–60 seconds |

Mining rules require:

- A strong opening hook.
- A complete setup, insight, and takeaway.
- Exact transcript timestamps.
- No sponsor, intro, or outro material.
- Distinct, non-overlapping clips.
- A score from 1–10, title, topic, reasoning, banner text, and visual cues.

Gemini is the primary provider. If `GEMINI_API_KEY` is absent or the API call fails, the system falls back to the configured local GGUF model. Local inference uses the same Pydantic response schema and JSON structured-output format.

Candidate end points are snapped to the nearest real spoken-word boundaries. Clips are sorted by AI score and saved in `clips.json`.

**Implementation:** [`src/modules/miner.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/miner.py)

### 4. Scene detection and smart reframing

Each selected clip is first extracted as normalized H.264/YUV420p media for reliable OpenCV decoding.

The reframer then:

1. Detects shot boundaries with PySceneDetect's `ContentDetector`.
2. Reads the subclip frame by frame with OpenCV.
3. Runs YOLOv8n with person class filtering.
4. Selects the largest detected person as the active subject.
5. Calculates a target horizontal crop center.
6. Applies a deadband to ignore small movements.
7. Applies exponential moving-average smoothing.
8. Resets the camera estimate at scene cuts.
9. Persists one crop keyframe per frame.

The final renderer converts the trajectory into a scene-stable FFmpeg expression and calculates a median crop position for each shot. This prevents both micro-jitter and sudden bad pans across hard cuts.

**Implementation:** [`src/modules/reframer.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/reframer.py) and [`src/modules/detector.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/detector.py)

### 5. Dynamic subtitles

The subtitle stage filters the aligned word list to the selected clip and converts global timestamps into clip-relative ASS timestamps.

- Generates groups of configurable word count.
- Uppercases words for short-form readability.
- Highlights one active word at a time in yellow.
- Keeps the other words in the group white.
- Uses a bottom margin designed to stay above common YouTube overlay UI.
- Writes a 1080×1920 ASS script for FFmpeg rendering.

**Implementation:** [`src/modules/subtitler.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/subtitler.py)

### 6. Final FFmpeg render

The renderer crops and scales to 9:16, burns subtitles, normalizes audio, and encodes the result.

- Crops to the detected scene-aware trajectory.
- Scales the frame to 1080×1920 with Lanczos filtering.
- Burns the ASS subtitle file into the video.
- Uses EBU R128 loudness normalization at `-14 LUFS`, with `-1.5 dB` true peak.
- Attempts NVIDIA `h264_nvenc` encoding first.
- Automatically retries the same render with CPU `libx264` if NVENC fails.
- Writes AAC audio at 192 kbps.

**Implementation:** [`src/modules/render.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/modules/render.py)

### 7. Three-agent highlight refinement

[`src/shorter_video.py`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/src/shorter_video.py) is an alternative LangChain/Google GenAI workflow:

1. An extraction agent proposes important moments.
2. An evaluation agent scores and filters them.
3. A refinement agent improves boundaries using surrounding transcript context.
4. Quote matching snaps proposed boundaries to exact aligned-word spans.
5. A stitcher cuts clean segments with fades and concatenates them into `condensed_video.mp4`.

This workflow produces a condensed landscape-style montage. The staged CLI and `run` command below are the primary implementation for generating individual 9:16 Shorts.

---

## Technology stack

| Area | Libraries and tools |
|---|---|
| Language | Python 3.10+ |
| CLI | Typer, Rich |
| Configuration | Pydantic, PyYAML, python-dotenv |
| Download and metadata | yt-dlp, yt-dlp-ejs |
| Speech recognition | faster-whisper, CTranslate2, Hugging Face Hub |
| Machine learning | PyTorch, Ultralytics YOLOv8n |
| Cloud LLM | Google GenAI SDK |
| Local LLM | llama-cpp-python, GGUF |
| Agent workflow | LangChain, LangChain Google GenAI |
| Video analysis | OpenCV, PySceneDetect |
| Rendering | FFmpeg, ASS, NVENC/libx264 |

---

## Repository structure

```text
yt_shorts_agent/
├── configs/
│   └── config.yaml
├── models/
│   ├── Qwen3.5-4B-Q4_K_M.gguf
│   ├── whisper-small/
│   ├── whisper-medium/
│   └── whisper-hindi-small/
├── src/
│   ├── cli.py                 # Staged commands and full run command
│   ├── config.py              # Typed configuration and environment loading
│   ├── shorter_video.py       # Alternative three-agent condensation flow
│   ├── agent/
│   │   ├── agent.py           # LangChain extraction/evaluation/refinement agents
│   │   ├── models.py          # Google GenAI model setup
│   │   ├── objects.py         # Structured response schemas
│   │   └── prompt.py          # Agent system prompts
│   ├── modules/
│   │   ├── ingest.py
│   │   ├── transcribe.py
│   │   ├── miner.py
│   │   ├── detector.py
│   │   ├── reframer.py
│   │   ├── subtitler.py
│   │   ├── render.py
│   │   └── stitcher.py
│   └── utils/
│       ├── logger.py
│       └── shell.py
├── workspace/
├── requirements.txt
└── requirements.lock.txt
```

---

## Requirements

### Software

- Python 3.10 or newer
- FFmpeg and `ffprobe` available on `PATH`
- NVIDIA GPU and CUDA build recommended for faster ASR, YOLO, and NVENC
- Deno is optional; the ingest code adds `~/.deno/bin` to `PATH`
- Google Gemini API key for cloud mining
- A local GGUF model for offline/fallback mining

### Hardware guidance

| Configuration | Expected behavior |
|---|---|
| NVIDIA GPU + CUDA | Fast Whisper, YOLO tracking, and NVENC rendering |
| CPU-only | Set `whisper.device: "cpu"` and use `float32` or `int8`; rendering falls back to libx264 |
| Low VRAM | Use `small`/`int8` Whisper and reduce GGUF GPU layers |

---

## Installation

```bash
git clone https://github.com/animeshgupta2023/yt_shorts_agents.git
cd yt_shorts_agents

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install FFmpeg separately and verify it is visible to the process:

```bash
ffmpeg -version
ffprobe -version
```

Create the environment file:

```dotenv
GEMINI_API_KEY=your_api_key_here
```

The project loads `.env` automatically through `python-dotenv`. Gemini is optional only when `llm.provider` is set to `local_gguf` or when the pipeline is allowed to fall back to it.

---

## Configuration

The default configuration is [`configs/config.yaml`](/home/animesh-gupta/Desktop/projects/yt_shorts_agent/configs/config.yaml).

```yaml
project:
  workspace_dir: "./workspace"
  models_dir: "./models"

llm:
  provider: "gemini"
  default_mode: "value"
  gemini:
    model: "gemini-4-hydrogen"
    temperature: 0.2
  local_gguf:
    model_path: "./models/Qwen3.5-4B-Q4_K_M.gguf"
    temperature: 0.2
    n_ctx: 8192
    n_gpu_layers: -1

whisper:
  model_size: "small"
  device: "cuda"
  compute_type: "float16"

reframe:
  target_aspect_ratio: [9, 16]
  scene_threshold: 27.0
  deadband_pixels: 25
  ema_alpha: 0.15

subtitles:
  font_name: "Montserrat Black"
  font_size: 24
  words_per_group: 3
  bottom_margin_percent: 0.25

ingest:
  max_height: 1080
  cookies_from_browser: "chrome"
  player_clients: ["web_safari", "tv", "mweb", "web"]
```

Key behaviors:

- `llm.provider`: `gemini` or `local_gguf`.
- `llm.default_mode`: not all CLI paths consume this; pass `--mode value|viral` to `run`.
- `whisper.device`: `cuda` or `cpu`.
- `whisper.compute_type`: `float16` for GPU; `int8` or `float32` for lower-memory/CPU setups.
- `llm.local_gguf.n_gpu_layers`: `-1` offloads all possible layers; `0` keeps inference on CPU.
- `reframe.deadband_pixels`: larger values ignore more small tracking movement.
- `reframe.ema_alpha`: lower values make motion smoother but more delayed.
- `subtitles.words_per_group`: controls how many words appear together.

---

## Usage

### 1. Check the environment

```bash
python src/cli.py test-env
```

This reports workspace/configuration values, CUDA availability, GPU name, and Gemini key status.

### 2. Download and ingest

```bash
python src/cli.py ingest "https://www.youtube.com/watch?v=<video-id>"
```

### 3. Transcribe and align words

```bash
python src/cli.py transcribe "<video-id>"
```

Override model size:

```bash
python src/cli.py transcribe "<video-id>" --model-size medium
```

### 4. Mine highlights

```bash
python src/cli.py mine "<video-id>" --max-clips 3
```

Override provider:

```bash
python src/cli.py mine "<video-id>" --provider local_gguf
```

### 5. Reframe one selected clip

```bash
python src/cli.py reframe "<video-id>" --clip-index 0
```

This creates the raw subclip and crop trajectory for the selected `clips.json` entry.

### 6. Generate subtitles

```bash
python src/cli.py subtitles "<video-id>" --clip-index 0 --words-per-group 3
```

### 7. Render one selected clip

```bash
python src/cli.py render "<video-id>" --clip-index 0
```

Force CPU encoding:

```bash
python src/cli.py render "<video-id>" --clip-index 0 --cpu
```

### Full end-to-end run

```bash
python src/cli.py run "https://www.youtube.com/watch?v=<video-id>" \
  --max-shorts 3 \
  --mode value \
  --whisper-size small
```

Available options:

```text
--max-shorts       Number of generated Shorts
--mode             value or viral
--provider         gemini or local_gguf
--whisper-size     tiny, base, small, medium, or large-v3
```

The run command executes ingest, transcription, highlight mining, reframing, subtitle generation, and rendering for each of the top candidate clips.

### Alternative condensed montage

```bash
python src/shorter_video.py
```

This prompts for a URL and runs the three-agent extraction/evaluation/refinement workflow. It writes `good_moments.json`, proposed moments, cut parts, chapters, and `condensed_video.mp4`.

---

## Generated artifacts

```text
workspace/<video-id>/
├── raw.mp4
├── audio.wav
├── metadata.json
├── transcript.json
├── aligned_words.json
├── clips.json
├── clips/
│   ├── clip_00_raw.mp4
│   ├── clip_00_trajectory.json
│   ├── clip_00_subtitles.ass
│   └── clip_00.mp4
└── out/
    └── short_00.mp4
```

| Artifact | Purpose |
|---|---|
| `raw.mp4` | Source video selected by yt-dlp |
| `audio.wav` | 16 kHz mono audio used for ASR |
| `metadata.json` | Title, channel, duration, chapters, description, and replay heatmap |
| `transcript.json` | Segment-level text and word timestamps |
| `aligned_words.json` | Flat word list used for boundaries and subtitles |
| `clips.json` | Ranked AI-highlight candidates |
| `clip_XX_raw.mp4` | Extracted normalized candidate subclip |
| `clip_XX_trajectory.json` | Scene ranges and per-frame crop coordinates |
| `clip_XX_subtitles.ass` | Word-highlighted subtitle script |
| `short_XX.mp4` | Final 1080×1920 Short |

The same workspace can be used across stages, avoiding repeated downloads or transcription.

---

## Dependency notes

`requirements.txt` contains direct/runtime dependencies:

- **No separate FFmpeg package is used in Python:** install FFmpeg on the host system.
- **CUDA package builds depend on the machine:** PyTorch, CTranslate2, llama-cpp-python, and the Ultralytics runtime may require platform-specific wheel builds.
- **Browser cookies:** Chrome is the default, but another cookie source may require a code/config change in `ingest.cookies_from_browser`.
- **Optional local assets:** Whisper weights and the GGUF model are model artifacts, not source-code dependencies.
- **Lock file:** `requirements.lock.txt` captures a previously resolved environment. Use `requirements.txt` for a fresh setup and the lock file when exact reproduction is required.

---

## Known limitations

- Gemini model availability and API schema support can change; update `llm.gemini.model` if a configured model is unavailable.
- The local GGUF profile in `mine.py` currently has a fixed 25–60-second local prompt even when the value/viral profile differs.
- Subject tracking follows people only; it does not currently track other objects or faces.
- The CLI does not currently run a single `run-all` loop for staged commands.
- YOLOv8 downloads `yolov8n.pt` if no local weight file is present.
- The project has no automated test suite or CI workflow yet.
- Download success may depend on YouTube access controls, browser cookie availability, and a compatible yt-dlp version.

---

## Suggested roadmap

- Add automated unit and integration tests for each module.
- Add a download/cache check command.
- Persist configuration overrides in the CLI.
- Add multi-person and speaker-aware reframing.
- Support open-vocabulary object tracking.
- Add title, thumbnail, and description generation.
- Add human preview/approval between mining and rendering.
- Package GPU and CPU environments with Docker.
- Add YouTube upload and scheduling integration.
- Add CI, quality checks, and pinned supported Python/CUDA matrices.

## License

No license is currently included. Add a license before distributing binaries, model bundles, or commercial derivatives.
