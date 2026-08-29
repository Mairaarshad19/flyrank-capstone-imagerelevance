import os

def load_dotenv_if_present():
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

load_dotenv_if_present()

VISION_PROVIDER = os.getenv("VISION_PROVIDER", "mock")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_VISION_MODEL = os.getenv("GEMINI_VISION_MODEL", "gemini-2.0-flash")

EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "mock")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATABASE_PATH = os.getenv("DATABASE_PATH", os.path.join(BASE_DIR, "data", "capstone.db"))
IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")
POSTS_PATH = os.path.join(BASE_DIR, "data", "posts.json")
EVAL_PATH = os.path.join(BASE_DIR, "data", "eval_set.json")
