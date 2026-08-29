# AI Image Understanding and Content Matching Engine

A small backend that looks at a library of images, understands what is
actually in each one, and matches the right image to the right blog post.
The point of the system is not just finding a match. It is refusing a
wrong one. A post about red foxes should get a fox photo, a similar
looking wolf photo should be turned down, and when nothing in the library
is a good enough fit the system says so instead of guessing.

## What this is built with

Python and FastAPI for the service, SQLite for storage instead of
Postgres, and Pillow for generating a small synthetic image corpus so the
whole pipeline can be run with no download step and no image licensing
questions. See the Limitations section for why these substitutions were
made and how to swap in the original stack.

## Architecture

```
Images --(batch job)--> Vision Model --> validated tags --> images table
  |  embed(caption) --------------------------------------> images.embedding

Posts ----------------------> embed(title + body) --------> posts.embedding

GET /posts/:id/suggestion
  -> rank every image against the post by cosine similarity
  -> walk the ranking from the top, checking each candidate against
     the mismatch guard (category match, confidence, similarity)
  -> return the first candidate that clears the guard, or
     "no confident match" with a reason if none do

Review API: approve or reject a suggestion, inspect why it was made
```

## Setup and run

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python scripts/seed_corpus.py       # generates images, posts, and the eval set
python scripts/process_corpus.py    # the batch job: classify images, embed everything
uvicorn app.main:app --reload       # starts the API on http://localhost:8000
python scripts/run_eval.py          # prints top 1 precision on the labeled set
```

The seed script only needs to run once. The process script can be run
again any time and will skip anything already processed.

## Trying the mismatch guard directly

```
curl http://localhost:8000/posts/1/suggestion
curl -X POST http://localhost:8000/match/check \
  -H "Content-Type: application/json" \
  -d '{"post_id": 1, "image_id": 42}'
```

The second call forces a wolf photo as the candidate for the fox post
(image id 42 is wolf_01.png, post id 1 is the fox post, in the seeded
data) and comes back rejected with a category mismatch explanation.

## Using a real vision model instead of the mock

By default `VISION_PROVIDER` and `EMBEDDING_PROVIDER` in `.env` are set
to `mock`, which uses a simple offline color classifier and a small
hashing based embedding, so the demo needs no API key and no internet
access. To use the real path:

1. Get a free Gemini API key at Google AI Studio, no card required.
2. Set `GEMINI_API_KEY` in `.env`.
3. Set `VISION_PROVIDER=gemini` and `EMBEDDING_PROVIDER=gemini`.
4. Delete `data/capstone.db` and rerun `process_corpus.py` so every
   image gets reclassified through the real model.

## Using a real image corpus instead of the generated one

Drop licensed free images from Unsplash or Pexels into `data/images`,
update `data/posts.json` with real post text, and rewrite
`data/eval_set.json` with the correct image filename for each post.
Nothing else in the pipeline needs to change, since the vision,
embedding, and guard modules only look at the file path and the schema,
never the filename or where the image came from.

## Limitations, stated plainly

This build favors a runnable, reviewable demo over matching every detail
of the suggested stack:

- SQLite is used instead of Postgres. At this scale, around 50 images,
  a table scan for cosine similarity is fast enough that pgvector would
  add setup cost without changing behavior. The queries are written
  plainly enough that moving to Postgres later would mostly mean
  swapping the connection layer in app/db.py.
- The seeded corpus is generated with Pillow rather than downloaded from
  Unsplash or Pexels, since this environment cannot reach those sites.
  Each image is a colored shape whose color is drawn from a fixed
  palette per category, plus one image deliberately mixed between two
  categories to give the pipeline a genuine low confidence case.
- The default vision and embedding providers are a mock color classifier
  and a small hashing based text embedding, not a live model call. Both
  sit behind the same interface as the real Gemini path, so switching
  providers is a config change, not a code change.
- The mock embedding is a bag of words hash, not a trained model. It can
  occasionally rank an unrelated image above the right one by
  coincidence, since it has no real notion of meaning. This actually
  shows up once in the eval run below, and the guard's threshold catches
  it by rejecting rather than confidently suggesting the wrong animal.
  A real embedding model would not have this particular weakness.
- Because every image inside one category is a generated variation of
  the same subject, the eval set treats the first image in a category as
  the one correct answer for any post about that category, rather than
  expecting the system to tell apart, say, ten interchangeable fox
  photos from each other.

## Top 1 precision

Measured by `scripts/run_eval.py` against the eleven categorized posts
in the seeded eval set: **9 out of 11 correct, 0.82 precision.** Full
output is pasted in EVIDENCE.md.
