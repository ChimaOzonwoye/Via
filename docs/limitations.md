# Limitations

This document records what Via cannot do, written honestly and checked
against the code. If a claim here disagrees with the behavior of the
tool, that is a bug in this document; please report it.

---

## What it can do

- Compare the oldest and newest available Street View images of building
  frontages at sample points along a block, one point every 20 meters
  (the constant `SAMPLE_INTERVAL_METERS` in `server/server.py`). The
  points follow the walking route between the two ends you marked, so
  they stay on the roadway when the block bends, and each one gets its
  own pair of side headings from the direction the street runs there.
- Classify each compared view as improved, same, declined, or cannot
  assess, with a stated evidence list for every improved or declined
  verdict (enforced in `validate_verdict`).
- Aggregate those verdicts into a block trajectory (improving, declining,
  stable, or not enough data), computed by the server from the individual
  records, never by the model.
- Optionally compare a middle year as well ("Detailed timeline" toggle),
  so the report can say roughly when a change happened. The middle year
  is aligned on its own before it is used, each timeline entry carries
  its own `low_alignment` flag, and if the middle year cannot be aligned
  the timeline is skipped for that view rather than guessed at, with the
  reason recorded in `timeline_skipped`.
- Run on your own computer with no accounts and no keys. Two public
  services are consulted about the coordinates you marked: Google, for
  the imagery, and a routing service, for the shape of the street.

## What it cannot do

### It only sees what the camera saw

Street View coverage is uneven. Some blocks have fifteen years of
imagery; some have two passes; some points have none. Via reports points
without imagery as not assessable and shows the gap in the coverage
line. It cannot fill the gap.

### Trees, trucks, and scaffolding block views

Fifteen years of tree growth is the most common reason a frontage cannot
be judged. The prompt tells the model to report severe obstruction
rather than guess, and the server forces any severely obstructed pair to
"cannot assess" (`validate_verdict` in `server/server.py`). This is
deliberate: a skipped point is better than a confident wrong answer.

### Sample points can fall back to a straight line

Via asks a public OSRM instance at `routing.openstreetmap.de` for the
walking route between the two ends you marked, then spaces the sample
points along that route by arc length. It needs no key and no account.

It falls back to the straight line between your two points when the
route request fails, when it times out (`OSRM_TIMEOUT_SECONDS`, five
seconds, so a slow service never holds up a scan), when the service
returns no usable path, or when the route it returns is more than
`MAX_ROUTE_DETOUR_FACTOR` times longer than the straight line, which
usually means it routed around the block rather than along it.

On a straight block the two are the same. On a bent or curved one the
straight line cuts the corner: points drift off the roadway and the side
headings stop facing the buildings, which degrades alignment and every
verdict that follows. Via therefore says which one it used in the step 2
summary, so a fallback is never silent. If you see the straight-line
wording on a block that bends, treat the results with more caution, or
scan the block in two straighter halves.

### Camera position drifts between years

Google's camera does not stop in the same spot every year, so the old
and new views of a point can show different stretches of the street. Via
searches nearby angles and scores how well the two frames match
(`/auto-align`). When the match score is below the threshold constant
`LOW_ALIGNMENT_SSIM`, the pair is flagged "Views may not match" in the
interface and in the report field `low_alignment`, and you are invited
to adjust the views by hand or skip the point. The flag is a warning,
not a fix: on visually busy corners the automatic match can still pick
the wrong angle without scoring low.

### The model can be wrong

The default model is small (`gemma3:4b`) because it runs on ordinary
hardware. It can misread a repainted wall as new construction, miss
subtle decay, or hallucinate a change. Via reduces this risk by forcing
the model to list evidence before judging, discarding evidence-free
verdicts, and pinning temperature and seed so results are at least
reproducible (`test_determinism.py`), but reproducible is not the same
as correct. Treat every verdict as a lead to check with your own eyes;
the side-by-side images are shown for exactly that purpose.

To swap in a stronger model: `ollama pull <model-name>`, then change the
single constant `OLLAMA_MODEL` at the top of `server/server.py`.

### Old imagery is worse imagery

Early Street View passes (2007 to 2011) are lower resolution and
blurrier. Comparisons against those years lean on less visual
information, and confidence should be read accordingly.

### It judges buildings, nothing else

Via makes observational claims about visible physical condition only.
It does not and must not make claims about crime, safety, "good" or
"bad" neighborhoods, desirability, or the people who live in an area,
and it does not predict prices. Those uses are explicitly out of scope,
both because facade condition is a poor proxy for them and because using
it as one creates fair housing risk.

### The imagery source is unofficial

Via reads public Street View imagery through an undocumented Google
thumbnail service, the same method the streetview Python package and the
predecessor project used. That service only answers requests carrying
the headers a browser on Google Maps would send, so Via sends them. In
plain words: this is an unofficial way of reading public imagery, it may
stop working whenever Google changes things, and Via deliberately does
not store the images, both as a matter of respect for that source and by
policy. The temporary on-disk cache
lives in the system temp directory, is capped in size with the oldest
files deleted first, and can be emptied at any time with the
"Clear cached images" button. The only thing Via keeps is its own
written findings, exported as the report file.

### One street at a time

Via has no batch mode, no database, and no map overlay. It answers one
question about one block per run, and the exported report file is the
entire persistent output.
