# Prompt Iteration Log

## Iteration 1
**Prompt:** Generic QA prompt over retrieved filing text.

**Problem:** Answers were readable but too vague and not clearly comparative.

## Iteration 2
**Change:** Added a required structure: executive summary, company-by-company analysis, key comparisons, uncertainty.

**Why:** Business questions in the assessment are comparative and need a clean presentation.

## Iteration 3
**Change:** Added explicit grounding instructions: use only provided context, do not invent facts, cite source labels inline.

**Why:** Reduced hallucination risk and made evidence visible in the demo.

## Iteration 4
**Change:** Added guidance to prefer more recent filings when discussing change over time.

**Why:** Improved trend and “last two years” questions.

## Final
**Change:** Added explicit behavior for insufficient evidence and concise business-style writing.

**Why:** Makes the answer trustworthy and demo-friendly while still staying grounded in one final LLM call.
