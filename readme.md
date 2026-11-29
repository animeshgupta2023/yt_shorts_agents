# YouTube Shorts Agent

**An AI-assisted, GPU-accelerated pipeline that converts long-form YouTube videos into vertical, subtitle-ready short-form clips.**

The project combines YouTube ingestion, local speech recognition, structured highlight mining, computer vision, shot detection, and FFmpeg rendering into a reusable Python pipeline.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GPU-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-v8n-00FFFF)
![Whisper](https://img.shields.io/badge/Speech-faster--whisper-412991)
![FFmpeg](https://img.shields.io/badge/Media-FFmpeg-007808?logo=ffmpeg&logoColor=white)

---

## Why this project

Editing highlight reels is repetitive: downloading source footage, transcribing speech, identifying strong moments, converting 16:9 framing to 9:16, tracking subjects, and burning readable captions can take hours.

This project explores how an end-to-end automation system can handle those steps with:

- **Structured AI outputs** backed by Pydantic schemas
- **Local-first transcription** with faster-whisper
- **Cloud or local language models** for highlight selection
- **Scene-aware subject tracking** with YOLOv8
- **GPU or CPU rendering** with NVENC/libx264 fallback
- **Artifact-based resumability** for repeatable and debuggable processing

## Recruiter highlights

- Built a modular AI media pipeline in Python with typed configuration and data models.
- Implemented word-level Hindi/English transcription with automatic Hindi model routing.
- Designed structured prompt profiles for educational and viral highlight extraction.
- Added fallback logic from Gemini to a local GGUF model.
- Applied scene detection and YOLO person tracking to generate stable 9:16 crop trajectories.
- Produced word-highlighted ASS subtitles and final Shorts with FFmpeg.
- Added EBU R128 loudness normalization and NVENC encoding with CPU fallback.
- Persisted intermediate artifacts to make the workflow reproducible and easy to inspect.

---

## System overview

```mermaid
flowchart LR
    A["YouTube URL"] --> B["yt-dlp Ingestion"]
    B --> C["WAV Audio + Metadata"]
    C --> D["faster-whisper"]
    D --> E["Timestamped Transcript"]
    D --> F["Aligned Words"]
    E --> G["Gemini or Local GGUF"]
    G --> H["Ranked Clip Candidates"]
    F --> I["Word-boundary Timestamps"]
    H --> J["Raw Subclips"]
    I --> J
    J --> K["Scene Detection"]
    K --> L["YOLOv8 Subject Tracking"]
    L --> M["Crop Trajectory"]
    J --> N["ASS Subtitle Generation"]
    M --> O["FFmpeg Vertical Render"]
    N --> O
    O --> P["9:16 Short + Loudness Normalization"]
```

## Technical capabilities

### 1. Video ingestion

- Parses YouTube video IDs.
- Downloads H.264/AAC media where available, capped by configurable height.
- Falls back to browser cookies for age-gated or protected videos.
- Demuxes 16 kHz mono PCM audio for Whisper.
- Reuses existing raw video, WAV, and metadata artifacts.

**Implementation:** [`src/modules/ingest.py`](src/modules/ingest.py)

### 2. Speech recognition and alignment

- Uses CTranslate2-backed faster-whisper models.
- Supports word-level timestamps and Silero VAD filtering.
- Automatically probes the opening speech and routes Hindi audio to a bundled/fine-tuned Hindi model.
- Releases CUDA memory after transcription.
- Downloads standard Whisper models into `models/` when not already present.

**Implementation:** [`src/modules/transcribe.py`](src/modules/transcribe.py)

### 3. Highlight mining

- Converts segment-level transcription into timestamped prompt context.
- Supports two mining profiles:
  - **Value** — educational concepts, frameworks, and insights.
  - **Viral** — hooks, tension, humour, reactions, and shareable moments.
- Uses Gemini structured JSON output or a local GGUF model.
- Automatically falls back from Gemini to local inference when credentials or API calls fail.
- Snaps proposed boundaries to real spoken-word timestamps.
- Ranks candidates by model-generated score and returns non-overlapping clips.

**Implementation:** [`src/modules/miner.py`](src/modules/miner.py)

### 4. Smart 9:16 reframing

- Extracts a clip with normalized H.264 output.
- Detects shot boundaries with PySceneDetect.
- Tracks person-class detections with YOLOv8n.
- Keeps the strongest subject centered.
- Uses an EMA smoothing filter and deadband to reduce micro-jitter.
- Resets framing at scene cuts and persists per-frame crop keyframes.

**Implementation:** [`src/modules/reframer.py`](src/modules/reframer.py)

### 5. Dynamic subtitles

- Converts aligned words into clip-relative timestamps.
- Generates ASS subtitles with configurable word groups.
- Highlights each active word in yellow while surrounding words remain white.
- Keeps subtitles above the YouTube bottom interface area.

**Implementation:** [`src/modules/subtitler.py`](src/modules/subtitler.py)

### 6. Final rendering

- Builds a scene-aware FFmpeg crop expression.
- Scales output to 1080×1920.
- Burns ASS subtitles into the frame.
- Normalizes audio to `-14 LUFS`.
- Uses NVIDIA NVENC when available and retries with libx264 if encoding fails.

**Implementation:** [`src/modules/render.py`](src/modules/render.py)

---

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python 3.10+ |
| CLI and display | Typer, Rich |
| Configuration | Pydantic, PyYAML, python-dotenv |
| Video ingestion | yt-dlp, yt-dlp-ejs, FFmpeg |
| Speech AI | faster-whisper, CTranslate2, Silero VAD |
| LLM orchestration | Google Gemini API, llama-cpp-python |
| Computer vision | OpenCV, Ultralytics YOLOv8, PyTorch |
| Shot detection | PySceneDetect |
| Media processing | FFmpeg, ASS subtitles |

---

## Repository structure

```text
yt_shorts_agent/
├── configs/
│   └── config.yaml              # Central pipeline configuration
├── models/
│   ├── Qwen3.5-4B-Q4_K_M.gguf   # Optional local highlight model
│   └── whisper-*                # Faster-whisper / Hindi model weights
├── src/
│   ├── cli.py                   # Interactive ingest and transcription entry point
│   ├── config.py                # Typed configuration models
│   ├── shorter_video.py         # Pipeline-oriented orchestration entry point
│   └── modules/
│       ├── ingest.py            # Download and audio demux
│       ├── transcribe.py        # ASR and word alignment
│       ├── miner.py             # Gemini/local highlight mining
│       ├── reframer.py          # Subclip and crop trajectory generation
│       ├── detector.py          # PySceneDetect shot boundaries
│       ├── subtitler.py         # ASS subtitle generation
│       └── render.py            # FFmpeg compositing and encoding
├── workspace/                   # Per-video generated artifacts
├── requirements.txt
└── requirements.lock.txt
```

---

## Setup

### Prerequisites

- Python 3.10 or newer
- FFmpeg available on `PATH`
- NVIDIA GPU with CUDA recommended for faster transcription and reframing
- Chrome or another configured browser when downloading cookies is required
- Google Gemini API key for cloud highlight mining
- Deno is optional in the ingestion flow and is discovered from `~/.deno/bin`

### Installation

```bash
git clone https://github.com/animeshgupta2023/yt_shorts_agents.git
cd yt_shorts_agents

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

> FFmpeg must be installed separately and available as `ffmpeg`.

### Environment variables

Copy the example and add a Gemini key:

```bash
cp .env.example .env
```

```dotenv
GEMINI_API_KEY=your_api_key_here
```

If no key is configured, the miner falls back to the local GGUF model.

---

## Configuration

The pipeline is configured through [`configs/config.yaml`](configs/config.yaml).

```yaml
project:
  workspace_dir: "./workspace"
  models_dir: "./models"

llm:
  provider: "gemini"
  default_mode: "value"

whisper:
  model_size: "medium"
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
```

Key options:

- `llm.provider`: `gemini` or `local_gguf`
- `llm.default_mode`: `value` or `viral`
- `whisper.model_size`: local faster-whisper model size
- `whisper.device`: `cuda` or `cpu`
- `whisper.compute_type`: `float16`, `int8`, or another CTranslate2-supported type
- `reframe.ema_alpha`: lower values produce smoother movement
- `subtitles.words_per_group`: controls kinetic subtitle density

---

## Usage

The repository's current interactive entry point ingests a YouTube URL and transcribes the audio:

```bash
python src/cli.py
```

Enter a YouTube URL when prompted. The resulting workspace will contain:

```text
workspace/<video-id>/
├── raw.mp4
├── audio.wav
├── metadata.json
├── transcript.json
└── aligned_words.json
```

The remaining stages can be used programmatically:

```python
from pathlib import Path

from src.config import load_config
from src.modules.miner import mine_highlights
from src.modules.reframer import extract_raw_clip, generate_crop_trajectory
from src.modules.subtitler import generate_clip_subtitles
from src.modules.render import render_short

config = load_config()
workspace = Path("workspace/<video-id>")

# 1. Mine candidate highlights
clips_path = mine_highlights(
    workspace_dir=workspace,
    config=config,
    max_clips=3,
    mode="value",
)

# 2. Process the highest-ranked clip
import json

clips = json.loads(clips_path.read_text(encoding="utf-8"))
clip = clips["clips"][0]

raw_clip = extract_raw_clip(
    source_video=workspace / "raw.mp4",
    output_clip_path=workspace / "clips" / "clip_00_raw.mp4",
    start_time=clip["start_time"],
    duration=clip["duration"],
)

trajectory = generate_crop_trajectory(
    clip_video_path=raw_clip,
    output_trajectory_path=workspace / "clips" / "clip_00_trajectory.json",
    device=config.whisper.device,
)

subtitles = generate_clip_subtitles(
    aligned_words_path=workspace / "aligned_words.json",
    clips_json_path=clips_path,
    output_ass_path=workspace / "clips" / "clip_00_subtitles.ass",
)

render_short(
    clip_video_path=raw_clip,
    trajectory_path=trajectory,
    ass_subtitles_path=subtitles,
    output_video_path=workspace / "clips" / "clip_00.mp4",
)
```

---

## Generated artifacts

Each video gets an isolated workspace, making processing state inspectable and resumable:

| Artifact | Purpose |
|---|---|
| `raw.mp4` | Downloaded source video |
| `audio.wav` | 16 kHz mono audio for Whisper |
| `metadata.json` | Title, channel, duration, chapters, and heatmap |
| `transcript.json` | Segments with timestamps and language metadata |
| `aligned_words.json` | Word-level timestamps for snapping and subtitles |
| `clips.json` | AI-ranked, standalone highlight candidates |
| `clip_00_raw.mp4` | Extracted highlight subclip |
| `clip_00_trajectory.json` | Scene and crop keyframes |
| `clip_00_subtitles.ass` | Kinetic word-highlighted captions |
| `clip_00.mp4` | Final 9:16 rendered Short |

---

## Engineering decisions

- **Pydantic schemas** validate LLM responses and prevent silent malformed clip data.
- **Timestamped transcript formatting** gives the model precise temporal context.
- **Word-boundary snapping** improves clip boundaries and subtitle alignment.
- **YOLO detection of the largest person** avoids arbitrary center crops.
- **EMA filtering plus a deadband** balances subject tracking with visual stability.
- **Scene-cut-aware crop resets** prevent a shot transition from producing a bad pan.
- **Median scene anchors** provide stable framing instead of frame-by-frame jitter.
- **AV1/VP9-safe subclip extraction** transcodes instead of stream-copying.
- **Two-stage media encoding** supports NVIDIA GPUs while preserving CPU compatibility.
- **VRAM cleanup** releases Whisper and GGUF resources between processing stages.

## Current scope

The modular stages for ingestion, transcription, highlight mining, reframing, subtitle generation, and rendering are implemented. The interactive [`src/cli.py`](src/cli.py) currently runs ingestion and transcription; full single-command orchestration is an intended next step.

## Roadmap

- Complete a polished end-to-end interactive CLI
- Add automatic clip export loops for all mined candidates
- Add thumbnail and title/description generation
- Add per-clip review and retention previews
- Add YouTube upload integration
- Add a web UI for configuration and artifact review
- Add automated tests and CI
- Package the project as a Docker-based GPU/CPU service

## License

No license has been added to this repository. Add one before using or distributing the project.
