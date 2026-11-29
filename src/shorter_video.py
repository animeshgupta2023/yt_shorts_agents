from pathlib import Path
import sys
import json
from rich.table import Table

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.modules.ingest import ingest_video
from src.modules.transcribe import transcribe_audio
from src.modules.miner import format_transcript_with_timestamps
from src.modules.stitcher import stitch_moments
from src.utils.logger import console

from src.agent.agent import agent, evaluator_agent

def main():
    config = load_config()

    url = input("Enter YouTube URL: ").strip()
    target_raw = input("Target condensed length in minutes [20]: ").strip()
    target_minutes = float(target_raw) if target_raw else 20.0

    # Stage 1: Ingest (reuses cached files automatically)
    ingest_res = ingest_video(url, config.project.workspace_dir, config.ingest)
    workspace_dir = ingest_res.workspace_dir

    # Stage 2: Transcribe (skip if already transcribed)
    transcript_path = workspace_dir / "transcript.json"
    if not transcript_path.exists():
        transcribe_audio(
            audio_path=ingest_res.audio_wav_path,
            workspace_dir=workspace_dir,
            model_size=config.whisper.model_size,
            device=config.whisper.device,
            compute_type=config.whisper.compute_type,
            models_dir=config.project.models_dir,
        )
    else:
        console.print(f"[info]Using cached transcript at {transcript_path}[/info]")

    # stage 3: Extract important moments
    segments = json.loads((workspace_dir / "transcript.json").read_text(encoding="utf-8"))["segments"]
    transcript_text = format_transcript_with_timestamps(segments)

    extract_res = agent.invoke({
        "messages": [{"role": "user", "content": f"Transcript:\n{transcript_text}"}]
    })
    proposed = extract_res["structured_response"].moments

    proposed_json = json.dumps([m.model_dump() for m in proposed], indent=2)
    eval_res = evaluator_agent.invoke({
        "messages": [{
            "role": "user",
            "content": f"Proposed Moments:\n{proposed_json}\n\nTranscript:\n{transcript_text}"
        }]
    })
    evaluated = eval_res["structured_response"].moments

    good_moments = sorted([m for m in evaluated if m.score >= 7], key=lambda m: m.start)

    if not good_moments:
        console.print("[warning]No moments scored >= 7. Stopping before stitch.[/warning]")
        return

    # Save for inspection & stitching
    out_path = workspace_dir / "good_moments.json"
    proposed_path = workspace_dir / "proposed_moments.json"

    proposed_path.write_text(
        json.dumps([m.model_dump() for m in proposed], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    
    out_path.write_text(
        json.dumps([m.model_dump() for m in good_moments], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # stage 4 stitch moments into a new video
    stitch_moments(
        raw_video_path=ingest_res.raw_video_path,
        moments_path=out_path,
        workspace_dir=workspace_dir,
    )


if __name__ == "__main__":
    main()