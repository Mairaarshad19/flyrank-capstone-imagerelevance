"""
Phase 1 data setup.

Builds a small, reproducible corpus so anyone can clone this repo and get
the exact same demo, with no download step and no license questions:
  - 50 generated images across 5 categories (fox, wolf, dog, bear, deer)
  - a set of blog posts, one of them written with a scientific name on
    purpose, to exercise the "concepts, not exact words" requirement
  - a labeled eval set pairing each post with its one correct image

To grade against real photography instead, drop your own Unsplash or
Pexels images (see README) into data/images and adjust data/posts.json
and data/eval_set.json to match; nothing else in the pipeline needs to change.
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from PIL import Image, ImageDraw
from app import config

random.seed(7)

CATEGORY_COLOR = {
    "fox":  (222, 122, 45),
    "wolf": (120, 122, 128),
    "dog":  (150, 105, 70),
    "bear": (74, 52, 38),
    "deer": (188, 158, 110),
}

IMAGES_PER_CATEGORY = 10


def jitter(color, amount=18):
    return tuple(max(0, min(255, c + random.randint(-amount, amount))) for c in color)


def make_image(path, category):
    base = jitter(CATEGORY_COLOR[category])
    img = Image.new("RGB", (200, 200), color=(230, 240, 225))
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 60, 160, 170), fill=base)
    draw.ellipse((60, 30, 100, 70), fill=base)
    draw.ellipse((100, 30, 140, 70), fill=base)
    img.save(path)


def build_images():
    os.makedirs(config.IMAGES_DIR, exist_ok=True)
    manifest = []
    for category in CATEGORY_COLOR:
        for i in range(1, IMAGES_PER_CATEGORY + 1):
            filename = f"{category}_{i:02d}.png"
            make_image(os.path.join(config.IMAGES_DIR, filename), category)
            manifest.append(filename)
    # One deliberately ambiguous image, halfway between wolf and dog in
    # color, so the pipeline has a real low-confidence case to flag.
    ambiguous_path = os.path.join(config.IMAGES_DIR, "ambiguous_01.png")
    mix = tuple((a + b) // 2 for a, b in zip(CATEGORY_COLOR["wolf"], CATEGORY_COLOR["dog"]))
    img = Image.new("RGB", (200, 200), color=(230, 240, 225))
    ImageDraw.Draw(img).ellipse((40, 60, 160, 170), fill=mix)
    img.save(ambiguous_path)
    manifest.append("ambiguous_01.png")
    return manifest


POSTS = [
    {"title": "The behavior of red foxes", "body": "Red foxes are adaptable hunters that thrive near forests and open fields, hunting small mammals mostly at dawn and dusk.", "category": "fox"},
    {"title": "Why wolves travel in packs", "body": "Wolf packs cooperate to hunt large prey and defend territory across the forest.", "category": "wolf"},
    {"title": "Training a new puppy", "body": "A friendly dog learns basic commands fastest with short, consistent daily sessions.", "category": "dog"},
    {"title": "Bears preparing for winter", "body": "A large bear spends autumn eating heavily before entering its den for the winter.", "category": "bear"},
    {"title": "Deer grazing at dawn", "body": "Deer with tall antlers graze at the edge of the forest in the early morning light.", "category": "deer"},
    {"title": "Understanding Vulpes vulpes", "body": "Vulpes vulpes, the scientific name for the common fox, is found across most of the northern hemisphere.", "category": "fox"},
    {"title": "The gray coat of Canis lupus", "body": "Canis lupus, better known as the gray wolf, ranges across forests and tundra alike.", "category": "wolf"},
    {"title": "A companion for city apartments", "body": "A small, friendly companion animal adjusts well to apartment life with daily walks.", "category": "dog"},
    {"title": "Ursidae in North America", "body": "Members of Ursidae, the bear family, include some of the largest land predators in North America.", "category": "bear"},
    {"title": "Cervidae and their antlers", "body": "Cervidae, the deer family, are known for antlers that are shed and regrown every year.", "category": "deer"},
    {"title": "A history of house pets", "body": "Long before modern breeds, early domestic dogs already lived closely alongside people.", "category": "dog"},
    {"title": "Recipes for a weekend picnic", "body": "A simple picnic works best with food that travels well and needs no reheating.", "category": None},
]


def build_posts():
    with open(config.POSTS_PATH, "w") as f:
        json.dump(POSTS, f, indent=2)


def build_eval_set(manifest):
    # Every image within a category is a generated variation of the same
    # subject, so the canonical "_01" of the matching category is the
    # correct label for every post about that category. Skips the post
    # with no category, which exists to prove the guard also fires when
    # nothing in the corpus is a fit.
    eval_entries = []
    for idx, post in enumerate(POSTS):
        if not post["category"]:
            continue
        filename = f"{post['category']}_01.png"
        eval_entries.append({"post_index": idx, "post_title": post["title"], "correct_image_filename": filename})
    with open(config.EVAL_PATH, "w") as f:
        json.dump(eval_entries, f, indent=2)


if __name__ == "__main__":
    manifest = build_images()
    build_posts()
    build_eval_set(manifest)
    print(f"Seeded {len(manifest)} images, {len(POSTS)} posts, and an eval set at {config.EVAL_PATH}")
