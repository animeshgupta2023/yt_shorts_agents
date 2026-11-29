import json
from pathlib import Path
from typing import Tuple

from src.utils.logger import console
from src.utils.shell import run_command


def _format_ts(seconds: float) -> str:
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"

# get the important moments start and duration and cut them 
def _cut_part(
    raw_video_path: Path,
    part_path: Path,
    start: float,
    duration: float,
    fade_sec: float,
    label: str,
) -> None:
    fade_out_start = max(0.0, duration - fade_sec)

    audio_fade = 0.06
    v_fade_out = max(0.0, duration - fade_sec)
    a_fade_out = max(0.0, duration - audio_fade)

    vf = f"fade=t=in:st=0:d={fade_sec},fade=t=out:st={v_fade_out:.3f}:d={fade_sec}"
    af = f"afade=t=in:st=0:d={audio_fade},afade=t=out:st={a_fade_out:.3f}:d={audio_fade}"

    common_in = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", str(raw_video_path),
        "-t", f"{duration:.3f}",
        "-vf", vf,
        "-af", af,
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-ar", "48000",
        "-ac", "2",
        "-b:a", "192k",
        "-avoid_negative_ts", "make_zero",
    ]

    gpu_cmd = common_in + ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21", str(part_path)]
    cpu_cmd = common_in + ["-c:v", "libx264", "-preset", "fast", "-crf", "20", str(part_path)]

    try:
        run_command(gpu_cmd, desc=f"Cutting {label} [NVENC]")
    except Exception:
        run_command(cpu_cmd, desc=f"Cutting {label} [CPU]")


def stitch_moments(
    raw_video_path: Path,
    moments_path: Path,
    workspace_dir: Path,
    fade_sec: float = 0.35,
) -> Tuple[Path, Path]:
    """
    Reads good_moments.json (list of evaluated moments), extracts each 16:9 clip
    with clean fades, and concatenates them into condensed_video.mp4.
    """
    moments = json.loads(moments_path.read_text(encoding="utf-8"))
    valid_moments = [m for m in moments if float(m["end"]) > float(m["start"]) + 1.0]

    if not valid_moments:
        raise ValueError(f"No valid moments to stitch in {moments_path}")

    parts_dir = workspace_dir / "condensed_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    part_paths = []
    chapter_lines = []
    timeline_sec = 0.0

    for idx, m in enumerate(valid_moments, start=1):
        start = float(m["start"])
        end = float(m["end"])
        duration = end - start
        title = m.get("title") or f"Part {idx}"

        part_path = parts_dir / f"part_{idx:02d}.mp4"
        _cut_part(
            raw_video_path=raw_video_path,
            part_path=part_path,
            start=start,
            duration=duration,
            fade_sec=fade_sec,
            label=f"part {idx}/{len(valid_moments)}: {title}",
        )
        part_paths.append(part_path)
        chapter_lines.append(f"{_format_ts(timeline_sec)} {title}")
        timeline_sec += duration

    # Concat demuxer joins identical-spec parts instantly with zero re-encoding
    concat_file = parts_dir / "concat_list.txt"
    concat_lines = [
        f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'"
        for p in part_paths
    ]
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

    output_video = workspace_dir / "condensed_video.mp4"
    run_command(
        [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_video),
        ],
        desc="Stitching condensed video",
    )

    chapters_path = workspace_dir / "chapters.txt"
    chapters_path.write_text("\n".join(chapter_lines) + "\n", encoding="utf-8")

    console.print(f"[success]Condensed video saved:[/success] {output_video} ({timeline_sec / 60:.1f} min)")
    console.print(f"[success]Chapters saved:[/success] {chapters_path}")
    return output_video, chapters_path