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