from pathlib import Path
import sys
import json
import re
from typing import Dict, List, Tuple


def _norm(token: str) -> str:
    return re.sub(r"[^\w]", "", token.lower())

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.modules.ingest import ingest_video
from src.modules.transcribe import transcribe_audio
from src.modules.miner import format_transcript_with_timestamps
from src.modules.stitcher import stitch_moments
from src.utils.logger import console

from src.agent.agent import agent, evaluator_agent, refiner_agent

def get_transcript_slice(words: list[dict], start_sec: float, end_sec: float) -> str:
    """Extract words in [start_sec, end_sec) formatted as timestamped sentences."""
    chunk = [w for w in words if start_sec <= w["start"] < end_sec]
    if not chunk:
        return "(none)"

    lines: list[str] = []
    buf: list[dict] = []

    for i, w in enumerate(chunk):
        buf.append(w)
        pause = chunk[i + 1]["start"] - w["end"] if i + 1 < len(chunk) else 1.0
        ends_sentence = w["word"].rstrip().endswith((".", "?", "!", "।"))
        if ends_sentence or pause >= 0.9 or len(buf) >= 24:
            text = " ".join(x["word"] for x in buf)
            lines.append(f"(sec: {buf[0]['start']:.2f}-{buf[-1]['end']:.2f}) {text}")
            buf = []

    if buf:
        text = " ".join(x["word"] for x in buf)
        lines.append(f"(sec: {buf[0]['start']:.2f}-{buf[-1]['end']:.2f}) {text}")

    return "\n".join(lines)

def _find_quote_span(
    words: List[Dict], quote: str, approx_sec: float, search_window: float = 30.0
) -> Tuple[int, int] | None:
    """Find best matching [start_idx, end_idx] inside words[] near approx_sec."""
    q_tokens = [_norm(t) for t in quote.split() if _norm(t)]
    if not q_tokens:
        return None

    # Candidate global indices within the local search window
    cand_indices = [
        idx for idx, w in enumerate(words)
        if approx_sec - search_window <= w["start"] <= approx_sec + search_window
    ]
    if len(cand_indices) < len(q_tokens):
        return None

    best_score = 0.0
    best_span: Tuple[int, int] | None = None
    n = len(q_tokens)

    for offset in range(len(cand_indices) - n + 1):
        span_indices = cand_indices[offset : offset + n]
        matches = sum(
            1 for k, w_idx in enumerate(span_indices)
            if _norm(words[w_idx]["word"]) == q_tokens[k]
        )
        score = matches / n
        if score > best_score:
            best_score = score
            best_span = (span_indices[0], span_indices[-1])

    return best_span if best_score >= 0.6 else None

def snap_moment_with_quotes(
    words: List[Dict],
    approx_start: float,
    approx_end: float,
    start_quote: str,
    end_quote: str,
) -> Tuple[float, float]:
    """
    Snap boundaries to exact word timestamps using verbatim quotes,
    padding only inside the natural silence gap so adjacent words never bleed in.
    """
    if not words:
        return round(approx_start, 2), round(approx_end, 2)

    start_span = _find_quote_span(words, start_quote, approx_start)
    if start_span:
        i = start_span[0]
        prev_gap = (words[i]["start"] - words[i - 1]["end"]) if i > 0 else 0.30
        pre_roll = min(0.25, max(0.0, prev_gap * 0.70))
        final_start = max(0.0, words[i]["start"] - pre_roll)
    else:
        closest_s = min(words, key=lambda w: abs(w["start"] - approx_start))
        final_start = max(0.0, closest_s["start"] - 0.15)

    end_span = _find_quote_span(words, end_quote, approx_end)
    if end_span:
        j = end_span[1]
        next_gap = (words[j + 1]["start"] - words[j]["end"]) if j + 1 < len(words) else 0.35
        post_roll = min(0.35, max(0.0, next_gap * 0.70))
        final_end = words[j]["end"] + post_roll
    else:
        closest_e = min(words, key=lambda w: abs(w["end"] - approx_end))
        final_end = closest_e["end"] + 0.15

    return round(final_start, 2), round(final_end, 2)

def main():
    config = load_config()

    url = input("Enter YouTube URL: ").strip()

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

    # agent 1 extracts important moments, agent 2 evaluates them, agent 3 refines boundaries
    extract_res = agent.invoke({
        "messages": [{"role": "user", "content": f"Transcript:\n{transcript_text}"}]
    })
    proposed = extract_res["structured_response"].moments

    proposed_json = json.dumps([m.model_dump() for m in proposed], indent=2)
    # agent 2 evaluates the proposed moments and filters out low-scoring ones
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

    words = json.loads((workspace_dir / "aligned_words.json").read_text(encoding="utf-8"))

    refined_moments = []
    for moment in good_moments:
        extracted_text = get_transcript_slice(words, moment.start, moment.end)
        context_text = get_transcript_slice(words, max(0, moment.start - 30), moment.end + 30)
        # agent 3 refines the boundaries of the moment using the extracted text and context
        ref_red = refiner_agent.invoke({
            "messages": [{
                "role": "user",
                "content": (
                    f"Clip Title: {moment.title}\n"
                    f"Summary: {moment.summary}\n"
                    f"Proposed Start: {moment.start} Proposed End: {moment.end} text: {extracted_text}\n"
                    f"Context (30s before and after): {context_text}\n"
                )
            }]
        })

        refined = ref_red["structured_response"]

        snapped_start, snapped_end = snap_moment_with_quotes(
            words=words,
            approx_start=refined.start,
            approx_end=refined.end,
            start_quote=refined.start_quote,
            end_quote=refined.end_quote,
        )

        data = moment.model_dump()
        data["start"] = snapped_start
        data["end"] = snapped_end
        data["start_quote"] = refined.start_quote
        data["end_quote"] = refined.end_quote
        refined_moments.append(data)


    # Save for inspection & stitching
    out_path = workspace_dir / "good_moments.json"
    proposed_path = workspace_dir / "proposed_moments.json"

    proposed_path.write_text(
        json.dumps([m.model_dump() for m in proposed], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    out_path.write_text(
        json.dumps(refined_moments, indent=2, ensure_ascii=False),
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