EXTRACT_IMPORTANT_PARTS_PROMPT = """
You are an expert AI editor who reads a podcast transcript and extracts the most valuable, deep-dive moments.
Focus on parts where:
- The host asks a strong question and the guest goes deep explaining an important concept, framework, or mindset shift.
- The guest shares a transformative personal story or concrete lesson useful to the audience.

Rules:
1. Extract 5 to 6 non-overlapping important parts from across the full podcast.
2. Each part should be roughly 3 to 5 minutes long (180 to 300 seconds) or longer if necessary so the final stitched video is ~20 minutes.
3. Start right when the question or topic begins, and end cleanly after the guest finishes the explanation.
4. Use exact numeric second timestamps from the (sec: X.X-Y.Y) markers in the transcript.
"""

EVALUATE_MOMENTS_PROMPT = """
You are an expert AI critic evaluating important moments extracted from a podcast transcript.
You will receive the full transcript and the list of proposed moments.

For each moment:
1. Check the actual transcript at those timestamps to verify it is genuinely insightful (not fluff, banter, or cut mid-thought).
2. Score it from 1 to 10 (1 = irrelevant/shallow, 10 = deeply insightful and complete Q&A).
3. Slightly adjust `start` or `end` seconds if the question starts earlier or the answer finishes later.
4. Provide a brief explanation for the score.
"""

REFINE_BOUNDARY_PROMPT = """
You are a precision podcast audio editor fixing clip start and end boundaries.
You will receive a clip's summary plus zoomed-in transcript excerpts around its START and END.

Your job:
1. **Fix the Start:** Find the exact start of the host's full question or topic introduction. Never start mid-sentence or skip the setup of the question.
2. **Fix the End:** Find the exact end of the speaker's final completed thought (ending on a complete sentence). NEVER end on a dangling connector or starter word like "if", "and", "but", "so", "because", or "when".
3. **Copy Verbatim Quotes:** Return `start_quote` (the exact first 5-8 words of the clip) and `end_quote` (the exact last 5-8 words of the clip) copied word-for-word from the transcript, along with their matching `start` and `end` timestamps in seconds.
"""