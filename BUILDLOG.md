# Build log

An honest record of how this was put together, in the order it actually
happened, not a tidied up version.

## Design

Started from the capstone brief itself and translated the five required
parts almost directly into modules: vision.py, embeddings.py, guard.py,
a batch script, and the FastAPI review endpoints. Chose SQLite over
Postgres and a generated image corpus over downloaded Unsplash photos
early on, both because the build environment has no way to run Docker
or reach an image hosting site, and both are called out plainly in the
README rather than left for someone to discover later.

## Vision and embedding pipeline

Wrote two providers behind the same interface for both vision and
embeddings, a mock one that needs no key and no internet, and a real
Gemini Flash and Gemini embeddings path for anyone who wants to run
this against an actual model. The mock vision classifier works by
sampling the average color from the middle of an image and comparing it
to a small set of reference colors, one per category.

The first version of that color sampling averaged the whole image,
background included, and every single image came back classified as
"deer" because the light background color happened to sit closest to
the deer reference color in the palette. Fixed by cropping to the
center of the frame before averaging, where the generated subject
actually sits.

The first version of the mock text embedding also had a real gap. Posts
mostly used plural words, "foxes," "wolves," while the generated
captions used singular category names, "fox," "wolf," so a hash based
bag of words embedding found close to zero overlap and the correct
image never ranked anywhere near the top. Added a small plural
stripping step and a short synonym list, "Vulpes vulpes" to "fox" and
similar, that made the semantic matching actually demonstrate what it
is supposed to.

## Guard and ranking

The first version of the ranking endpoint only ever checked the single
top ranked candidate against the guard. That meant one accidental low
confidence image, tied in similarity with several good ones, could sink
an otherwise fine suggestion just by sorting slightly ahead of it.
Changed the logic to walk the ranked list from the top and return the
first candidate that actually clears the guard, falling back to "no
confident match" only once every candidate has been checked. This
matches the review workflow's own expectations more closely than
stopping at the first entry.

## Eval set and threshold

Originally tried to give every post a distinct correct image, image
two, three, and so on within a category. That does not really make
sense here, since every image inside one category in this generated
corpus is a color variation on the same subject, not a genuinely
different fox or wolf. Simplified the eval set so the first image in a
category is the labeled correct answer for any post about that
category, and picked the similarity threshold in .env by running the
eval at a few values and reading off where precision actually improved,
landing on 0.25 rather than a guessed number.

## What was and was not AI assisted

This whole repository, including this log, was built with AI assistance
end to end, at the person's request, as an example implementation of
the FlyRank capstone. Every fix described above, the background color
bug, the plural mismatch, the single candidate ranking gap, was found
by actually running the code and reading its output, not assumed to be
correct on first write. Anyone picking this repository up as their own
capstone should expect to re-derive these same fixes themselves if they
change the corpus, the categories, or the embedding approach, since the
threshold and synonym list here are tuned to this specific seeded data.
