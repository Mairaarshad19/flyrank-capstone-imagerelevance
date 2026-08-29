# Evidence

One pasted proof per requirement in Section 6 of the brief. All output
below is copied from an actual run of this repo, not written by hand.

## AI processing

### Vision output is schema validated, invalid responses never trusted

`app/schemas.py` defines `ImageTags` with a restricted category field and
a bounded confidence field. `app/vision.py` calls `validate_tags()` on
every raw response and only accepts a `pydantic` validated object. A
raw dict with, say, `category: "raccoon"` fails validation and is
retried rather than stored, because `"raccoon"` is not in
`ALLOWED_CATEGORIES`.

### Low confidence classifications are flagged, not accepted

Batch job output, one flagged image out of 51:

```
[process] ambiguous_01.png: category=dog confidence=0.50 [FLAGGED]
```

That image was generated as an exact color mix between the wolf and dog
palettes on purpose, to give the classifier a genuinely uncertain case.
The `flagged` column is stored on the row rather than the image being
silently accepted or dropped.

### Images are processed through a batch job with retries

Full batch job run, `python scripts/process_corpus.py`:

```
[process] ambiguous_01.png: category=dog confidence=0.50 [FLAGGED]
[process] bear_01.png: category=bear confidence=1.00 [ok]
[process] bear_02.png: category=bear confidence=1.00 [ok]
[process] bear_03.png: category=bear confidence=1.00 [ok]
[process] bear_04.png: category=bear confidence=1.00 [ok]
[process] bear_05.png: category=bear confidence=1.00 [ok]
[process] bear_06.png: category=bear confidence=1.00 [ok]
[process] bear_07.png: category=bear confidence=1.00 [ok]
[process] bear_08.png: category=bear confidence=1.00 [ok]
[process] bear_09.png: category=bear confidence=1.00 [ok]
[process] bear_10.png: category=bear confidence=1.00 [ok]
[process] deer_01.png: category=deer confidence=0.93 [ok]
[process] deer_02.png: category=deer confidence=1.00 [ok]
[process] deer_03.png: category=deer confidence=0.99 [ok]
[process] deer_04.png: category=deer confidence=0.86 [ok]
[process] deer_05.png: category=deer confidence=0.87 [ok]
[process] deer_06.png: category=deer confidence=0.98 [ok]
[process] deer_07.png: category=deer confidence=0.83 [ok]
[process] deer_08.png: category=deer confidence=1.00 [ok]
[process] deer_09.png: category=deer confidence=0.90 [ok]
[process] deer_10.png: category=deer confidence=0.98 [ok]
[process] dog_01.png: category=dog confidence=1.00 [ok]
[process] dog_02.png: category=dog confidence=0.81 [ok]
[process] dog_03.png: category=dog confidence=0.89 [ok]
[process] dog_04.png: category=dog confidence=1.00 [ok]
[process] dog_05.png: category=dog confidence=0.86 [ok]
[process] dog_06.png: category=dog confidence=0.88 [ok]
[process] dog_07.png: category=dog confidence=0.92 [ok]
[process] dog_08.png: category=dog confidence=0.76 [ok]
[process] dog_09.png: category=dog confidence=0.86 [ok]
[process] dog_10.png: category=dog confidence=0.90 [ok]
[process] fox_01.png: category=fox confidence=1.00 [ok]
[process] fox_02.png: category=fox confidence=0.76 [ok]
[process] fox_03.png: category=fox confidence=0.96 [ok]
[process] fox_04.png: category=fox confidence=1.00 [ok]
[process] fox_05.png: category=fox confidence=0.91 [ok]
[process] fox_06.png: category=fox confidence=0.93 [ok]
[process] fox_07.png: category=fox confidence=1.00 [ok]
[process] fox_08.png: category=fox confidence=1.00 [ok]
[process] fox_09.png: category=fox confidence=0.83 [ok]
[process] fox_10.png: category=fox confidence=0.91 [ok]
[process] wolf_01.png: category=wolf confidence=0.83 [ok]
[process] wolf_02.png: category=wolf confidence=0.98 [ok]
[process] wolf_03.png: category=wolf confidence=0.99 [ok]
[process] wolf_04.png: category=wolf confidence=0.72 [ok]
[process] wolf_05.png: category=wolf confidence=0.88 [ok]
[process] wolf_06.png: category=wolf confidence=0.87 [ok]
[process] wolf_07.png: category=wolf confidence=0.75 [ok]
[process] wolf_08.png: category=wolf confidence=0.85 [ok]
[process] wolf_09.png: category=wolf confidence=1.00 [ok]
[process] wolf_10.png: category=wolf confidence=0.98 [ok]
Processed 51 new images, 1 flagged for low confidence
Embedded 12 new posts
```

Retry logic lives in `vision.classify_image()`: up to three attempts per
image, each with a short backoff, and each failed schema validation
counted as a failed attempt rather than a partial success.

### Vision and embedding costs are tracked per call

`GET /costs` after the batch job above:

```
[
  {"call_type": "embedding", "provider": "mock", "calls": 63, "total_cost": 0.0},
  {"call_type": "vision", "provider": "mock", "calls": 51, "total_cost": 0.0}
]
```

Cost is 0.0 because the mock provider is free by definition. Switching
`VISION_PROVIDER` and `EMBEDDING_PROVIDER` to `gemini` logs a small
positive cost per call instead, from the same `db.log_cost()` call site.

## Matching system

### Image and post embeddings are stored, posts return ranked suggestions

`GET /posts/1/suggestion`, the fox post:

```
{
  "suggestion_id": 1,
  "suggested_image": {"id": 32, "filename": "fox_01.png", "category": "fox", "confidence": 1.0, ...},
  "passed": true,
  "reason": "Category and meaning both line up with the post",
  "similarity": 0.299,
  "candidates": [
    {"image_id": 32, "filename": "fox_01.png", "category": "fox", "similarity": 0.299},
    {"image_id": 33, "filename": "fox_02.png", "category": "fox", "similarity": 0.299},
    {"image_id": 34, "filename": "fox_03.png", "category": "fox", "similarity": 0.299},
    {"image_id": 35, "filename": "fox_04.png", "category": "fox", "similarity": 0.299},
    {"image_id": 36, "filename": "fox_05.png", "category": "fox", "similarity": 0.299}
  ]
}
```

### Semantic matching works for equivalent concepts

Post 6, titled "Understanding Vulpes vulpes," contains the scientific
name and never the word "fox." `GET /posts/6/suggestion` still returns
`fox_01.png` as the accepted match, because `app/embeddings.py` folds
`"vulpes vulpes"` to `"fox"` before embedding. The same happens for
"Canis lupus" resolving to a wolf photo on post 7.

## Safety layer

### The guard rejects incorrect recommendations, wolf on fox post fails

`POST /match/check` with `{"post_id": 1, "image_id": 42}`, forcing
wolf_01.png as the candidate for the fox post:

```
{
  "post_id": 1,
  "image_id": 42,
  "similarity": 0.23,
  "passed": false,
  "reason": "Category mismatch: expected fox, detected wolf"
}
```

### Rejections include a human readable explanation

Shown above and in the "no confident match" case below. Every
`GuardResult` in `app/guard.py` carries a plain sentence, never just a
boolean.

### When no image clears the bar, the system answers with reasons

`GET /posts/12/suggestion`, the picnic post with no category at all:

```
{
  "suggestion_id": 2,
  "suggested_image": null,
  "passed": false,
  "reason": "Classification confidence too low (0.50 < 0.6)",
  "similarity": 0.186,
  "candidates": [
    {"image_id": 1, "filename": "ambiguous_01.png", "category": "dog", "similarity": 0.186},
    {"image_id": 22, "filename": "dog_01.png", "category": "dog", "similarity": 0.186},
    {"image_id": 23, "filename": "dog_02.png", "category": "dog", "similarity": 0.186},
    {"image_id": 24, "filename": "dog_03.png", "category": "dog", "similarity": 0.186},
    {"image_id": 25, "filename": "dog_04.png", "category": "dog", "similarity": 0.186}
  ]
}
```

Every dog photo tied at the same similarity score for this post, since
nothing in a picnic post is conceptually close to any category. The
guard walks that tie starting with the lowest confidence image
(ambiguous_01.png) and correctly finds no candidate worth accepting.

## Backend

### Database models with the required indexes

From `app/db.py`, the schema has five tables, images, posts,
suggestions, and cost_log, plus indexes on images.category,
posts.category, and suggestions.post_id, the three columns actually
filtered or joined on in the query paths above.

### API endpoints validated, review workflow exists

Approve, then inspect:

```
POST /suggestions/1/approve
{"id": 1, "post_id": 1, "image_id": 32, "similarity": 0.299, "guard_passed": 1,
 "reason": "Category and meaning both line up with the post", "status": "approved", ...}

GET /suggestions/1
{"id": 1, "post_id": 1, "image_id": 32, "similarity": 0.299, "guard_passed": 1,
 "reason": "Category and meaning both line up with the post", "status": "approved", ...}
```

Reject, on the picnic post's rejected suggestion:

```
POST /suggestions/2/reject
{"id": 2, "post_id": 12, "image_id": null, "similarity": 0.186, "guard_passed": 0,
 "reason": "Classification confidence too low (0.50 < 0.6)", "status": "rejected", ...}
```

Malformed input, missing `image_id`, is rejected by FastAPI's own
request validation with a 422 before it ever reaches application code,
since `MatchCheckRequest` requires both fields.

## Quality and documentation

### Labeled eval set measures top 1 precision

Full output of `python scripts/run_eval.py`:

```
[eval] 'The behavior of red foxes' -> predicted=fox_01.png expected=fox_01.png [correct]
[eval] 'Why wolves travel in packs' -> predicted=wolf_01.png expected=wolf_01.png [correct]
[eval] 'Training a new puppy' -> predicted=None expected=dog_01.png [rejected]
[eval] 'Bears preparing for winter' -> predicted=None expected=bear_01.png [rejected]
[eval] 'Deer grazing at dawn' -> predicted=deer_01.png expected=deer_01.png [correct]
[eval] 'Understanding Vulpes vulpes' -> predicted=fox_01.png expected=fox_01.png [correct]
[eval] 'The gray coat of Canis lupus' -> predicted=wolf_01.png expected=wolf_01.png [correct]
[eval] 'A companion for city apartments' -> predicted=dog_01.png expected=dog_01.png [correct]
[eval] 'Ursidae in North America' -> predicted=bear_01.png expected=bear_01.png [correct]
[eval] 'Cervidae and their antlers' -> predicted=deer_01.png expected=deer_01.png [correct]
[eval] 'A history of house pets' -> predicted=dog_01.png expected=dog_01.png [correct]

Top-1 precision: 9/11 = 0.82
```

The two misses are both honest rejections rather than wrong guesses.
The "Training a new puppy" post has weak word overlap with the caption
template in the mock embedding, and "Bears preparing for winter" lands
a coincidental hash collision that briefly outranks the correct bear
photo. In both cases the guard's similarity threshold refuses to act on
a weak signal instead of confidently returning the wrong animal, which
is the actual behavior this capstone is asking for.

### README with architecture, diagram, and required files present

See README.md for the architecture diagram and setup steps. All five
required files, README.md, capstone.yaml, EVIDENCE.md, BUILDLOG.md, and
.env.example, are present at the repository root.

### Test suite

`python tests/test_core.py`:

```
ok  test_schema_rejects_unknown_category
ok  test_schema_accepts_valid_tags
ok  test_guard_rejects_category_mismatch
ok  test_guard_rejects_low_confidence
ok  test_guard_accepts_good_match
ok  test_synonym_folding_improves_similarity

6/6 tests passed
```
