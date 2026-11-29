from pathlib import Path
import sys
from typing import Optional
import typer
import json
from rich.table import Table

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.modules.miner import mine_highlights
from src.modules.ingest import extract_video_id, ingest_video
from src.modules.transcribe import transcribe_audio
from src.modules.reframer import extract_raw_clip, generate_crop_trajectory
from src.modules.subtitler import generate_clip_subtitles
from src.modules.render import render_short
from src.utils.logger import console

def main():
    config = load_config()

    url = input("Enter YouTube URL: ").strip()

    ingest_res = ingest_video(url, config.project.workspace_dir, config.ingest)
    workspace_dir = ingest_res.workspace_dir

    chosen_whisper = config.whisper.model_size

    transcribe_audio(
        audio_path=ingest_res.audio_wav_path,
        workspace_dir=workspace_dir,
        model_size=chosen_whisper,
        device=config.whisper.device,
        compute_type=config.whisper.compute_type,
    )

    


if __name__ == "__main__":
    main()