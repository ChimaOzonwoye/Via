# Prompt Book

This document records the production prompt Via sends to the vision model
and explains why each element exists.

**Source of truth:** the prompt lives in `server/server.py` as the constant
`VIA_PROMPT`, versioned by the constant `PROMPT_VERSION` (currently `1.0`).
The text below is a verbatim copy. If the prompt changes in `server.py`,
this file and `PROMPT_VERSION` must change in the same commit.

Note on formatting: in the Python source the schema's braces are doubled
(`{{` and `}}`) because the string goes through `.format()`. The text below
shows the prompt as the model receives it, with `{year_a}` and `{year_b}`
replaced by the two capture years at request time.

---

## The production prompt (verbatim)

```text
You are looking at two Google Street View images of the same street
frontage, taken years apart. The FIRST image is from {year_a}. The
SECOND image is from {year_b}.

STEP 1: List what you observe has changed about the buildings between
the two images. Look at facades, paint, storefronts, windows, doors,
roofs, signage condition, and structural elements. List changes before
you judge them.

STEP 2: Based only on the changes you listed, classify the frontage:
- "improved": visible renovation, repair, repainting, new construction,
restored or newly opened storefronts.
- "declined": visible boarding-up, broken or missing elements,
structural decay, abandonment, accumulating damage.
- "same": no clear physical change to the buildings themselves.
- "cannot_assess": you cannot see enough of the buildings to judge.

IGNORE completely: vehicles, people, weather, lighting, season, image
quality differences, and temporary items such as trash bins or market
stalls. Active scaffolding means work in progress: treat that frontage
as "cannot_assess", not as decline.

OBSTRUCTION: If trees, vehicles, or construction block most of the
frontage in either image, report "severe" obstruction and do not
guess. If they block part of it, report "partial".

Return ONLY a JSON object in exactly this schema:
{
  "verdict": "improved | same | declined | cannot_assess",
  "confidence": "high | medium | low",
  "changes_observed": ["short factual phrases"],
  "obstruction": "none | partial | severe",
  "obstruction_cause": "what blocks the view, or empty string"
}
Return ONLY the JSON object.
```

(Line breaks above are for readability; the source constant is a single
concatenated string with the same wording.)

---

## Why each element exists

**Two images, one request, years stated.** Via asks a comparative
question, not two absolute ones. Sending both images in a single message
and naming the years lets the model anchor "first" and "second" and judge
the difference directly. Kai, the predecessor project, scored each year in
isolation and subtracted; that amplified per-image noise.

**Enumeration before judgment (STEP 1 before STEP 2).** Forcing the model
to list observed changes before classifying them improves reliability and
produces the `changes_observed` evidence list the report shows the user.
The server enforces this contract: an `improved` or `declined` verdict
that arrives with an empty evidence list is downgraded to `same` with low
confidence, because a judgment without stated evidence is a guess.

**Verdicts defined in physical terms only.** Each verdict is defined by
visible physical facts: paint, boards, decay, construction. Nothing in the
prompt invites judgments about desirability, safety, or people, and the
claims policy in the README forbids adding any.

**The IGNORE list.** Street View pairs differ in season, weather, lighting,
camera generation, and street clutter. Every item on the ignore list is a
change the model might otherwise misread as a building change. Scaffolding
gets a special rule: it usually means work in progress, so the honest
answer is "cannot assess", not "declined".

**The obstruction rule.** Tree growth is the single most common reason a
frontage cannot be compared across fifteen years. Telling the model to
report severe obstruction instead of guessing gives the server something
to enforce: any response with severe obstruction is forced to
`cannot_assess` regardless of the verdict field.

**Fixed JSON schema and the closing instruction.** The server parses the
response as JSON (requests are also sent with Ollama's JSON format flag)
and validates every field. Unknown verdict strings map to
`cannot_assess`, unknown confidence maps to `low`, and malformed lists are
coerced or emptied. The duplicate "Return ONLY the JSON object" at the end
is deliberate: small models weigh the last line heavily.

---

## Determinism

Every call is sent with `temperature: 0` and a fixed `seed` (constants
`OLLAMA_TEMPERATURE` and `OLLAMA_SEED` in `server/server.py`). Same images
in, same verdict out. `server/test_determinism.py` verifies this by
running one comparison twice and asserting identical output.
