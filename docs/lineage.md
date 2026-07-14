# Where Via Comes From

Via is the Latin and Italian word for street. The name honors where this
project came from: [Kai](https://github.com/ChimaOzonwoye/Kai), the
repository housing the Shrine Change Tracker, built by the same author,
Chima Ozonwoye, with academic supervision at the New Jersey Institute of
Technology. The Shrine Change Tracker followed change on the streets of
Rome, streets literally named Via.

## The research idea

The research proposal behind Kai was titled "Compounding the Little Things:
Automating the Detection of Incremental Change in Public Spaces." Its
thesis: small, incremental changes in public spaces go untracked until
their cumulative effects become impossible to ignore. A plaque appears on a
shrine wall. A storefront gets boarded up. A facade gets repainted. No
single change makes the news, but ten years of them decide what a place
becomes.

Kai tested that thesis on Roman votive shrines, walls where worshippers
leave plaques, flowers, and candles. It used Google Street View's
historical imagery as a free, public time machine, and a vision model
running locally on the researcher's own computer to read each year's
image, so the whole pipeline needed no cloud services, no accounts, and
no budget.

## What Kai proved, and what it could not do

Kai validated the pipeline. Historical Street View retrieval works. Local
vision models can read street-level imagery. Year-over-year comparison at
a fixed viewpoint is achievable with alignment correction. All of that
carries into Via nearly unchanged.

Kai also proved a limitation that Via is built around: small, dense
objects cannot be counted reliably by locally run vision models. Asked to
count dozens of overlapping plaques in a weathered photograph, the model
produced different numbers on different runs, and none of them
trustworthy. Counting was the wrong task for the tool.

## Why the target changed

Via keeps the validated pipeline and swaps the question. Instead of
"how many plaques are on this wall?" it asks "compared to the older image,
has this building frontage visibly improved, stayed the same, or
declined?" That is a three-way classification of a large subject, which is
exactly the kind of judgment these models handle well. The design choices
that follow from Kai's lessons:

- **Pairwise comparison, not absolute scoring.** The model sees both
  years in one request and judges the difference, rather than scoring each
  image alone and having the tool subtract.
- **Evidence before judgment.** The prompt forces the model to list the
  changes it observes before classifying them, and the server discards any
  improved or declined verdict that arrives without stated evidence.
- **Determinism.** Kai ran with a small amount of sampling randomness, so
  identical runs could disagree. Via fixes the temperature at zero with a
  fixed seed: same images in, same verdict out.
- **Honest failure.** Kai could silently substitute demo data when a
  search failed. Via never does; a point with no imagery is reported as
  not assessable, and a pair whose views cannot be aligned is flagged
  rather than judged.

## Who it is for now

Kai served researchers studying devotion in public space. Via serves
anyone deciding whether to commit to a block: a home buyer, a renter about
to sign a year's lease on a street they saw once, a small investor, or a
resident who wants evidence about where their street has been heading.
The little things still compound. Via measures which direction they
compound in.
