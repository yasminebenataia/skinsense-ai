from pathlib import Path
import hashlib
import shutil

import cv2
import imagehash
import torch
from PIL import Image
from icrawler.builtin import BingImageCrawler
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[2]
ORIGIN_DIR = ROOT / "data/raw/skin_type/data"
OUT_ROOT = ROOT / "data/raw/skin_type_extra"
CAND_DIR = OUT_ROOT / "_candidates"

N_PER_CLASS, MIN_SIDE, MIN_BLUR, CLIP_THR, PHASH_DIST = 30, 224, 60, 0.55, 6

QUERIES = {
    "oily":   ["oily skin face close up", "shiny oily face skin"],
    "dry":    ["dry flaky skin face close up", "dry skin face dermatology"],
    "normal": ["normal healthy skin face close up", "balanced clear skin face"],
}

PROMPTS = {
    "oily":   "a close-up photo of a human face with oily shiny skin",
    "dry":    "a close-up photo of a human face with dry flaky skin",
    "normal": "a close-up photo of a human face with normal healthy skin",
}
NEGATIVES = [
    "a cartoon or illustration",
    "a skincare product bottle",
    "a text or infographic",
    "a landscape or object",
]

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def count_files(d):
    return sum(1 for p in d.rglob("*") if p.is_file()) if d.exists() else 0


# 1) Téléchargement
def download_bing(cls):
    d = CAND_DIR / cls
    d.mkdir(parents=True, exist_ok=True)
    for q in QUERIES[cls]:
        # log_level=20 (INFO) pour voir les erreurs de Bing
        c = BingImageCrawler(storage={"root_dir": str(d)}, log_level=20)
        c.crawl(keyword=q, max_num=80, file_idx_offset="auto")


def download_ddg(cls):
    """Plan B si Bing ne renvoie rien : pip install ddgs requests"""
    from ddgs import DDGS
    import requests

    d = CAND_DIR / cls
    d.mkdir(parents=True, exist_ok=True)
    ext_map = {"jpeg": ".jpg", "jpg": ".jpg", "png": ".png", "webp": ".webp"}
    for q in QUERIES[cls]:
        try:
            results = DDGS().images(q, max_results=80)
        except Exception as e:
            print(f"  [ddg] erreur recherche '{q}': {e}")
            continue
        for r in results:
            url = r.get("image")
            if not url:
                continue
            try:
                resp = requests.get(url, timeout=10)
                ctype = resp.headers.get("content-type", "").split("/")[-1].lower()
                ext = ext_map.get(ctype)
                if resp.status_code != 200 or ext is None:
                    continue
                name = hashlib.md5(url.encode()).hexdigest()[:12] + ext
                (d / name).write_bytes(resp.content)
            except Exception:
                continue


def ensure_candidates(cls):
    d = CAND_DIR / cls
    n = count_files(d)
    print(f"[{cls}] candidats déjà présents : {n}")
    if n == 0:
        print(f"[{cls}] téléchargement via Bing...")
        download_bing(cls)
        n = count_files(d)
        print(f"[{cls}] après Bing : {n} fichiers")
    if n == 0:
        print(f"[{cls}] Bing n'a rien donné, essai via DuckDuckGo...")
        try:
            download_ddg(cls)
        except ImportError:
            print("  -> installe d'abord : pip install ddgs requests")
        n = count_files(d)
        print(f"[{cls}] après DuckDuckGo : {n} fichiers")
    return n


# 2) Filtres
def ok_quality(p):
    img = cv2.imread(str(p))
    if img is None:
        return False
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        return False
    blur = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return blur >= MIN_BLUR


def load_hashes():
    hs = []
    for p in ORIGIN_DIR.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            try:
                hs.append(imagehash.phash(Image.open(p).convert("RGB")))
            except Exception:
                continue
    return hs


def is_dup(h, seen):
    return any(h - s <= PHASH_DIST for s in seen)


model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


@torch.no_grad()
def clip_class_prob(img, target):
    texts = list(PROMPTS.values()) + NEGATIVES
    inp = proc(text=texts, images=img, return_tensors="pt", padding=True)
    probs = model(**inp).logits_per_image.softmax(-1)[0]
    return probs[list(PROMPTS).index(target)].item()


# 3) Pipeline
def main():
    seen = load_hashes()
    print(f"Images de référence (dossier d'origine) : {len(seen)}")
    for cls in QUERIES:
        n_cand = ensure_candidates(cls)
        out = OUT_ROOT / cls
        out.mkdir(parents=True, exist_ok=True)
        stats = {"candidats": n_cand, "illisible": 0, "qualite": 0,
                 "doublon": 0, "clip": 0, "retenues": 0}
        best_clip = 0.0
        for p in sorted((CAND_DIR / cls).glob("*")):
            if stats["retenues"] >= N_PER_CLASS:
                break
            if not ok_quality(p):
                stats["qualite"] += 1
                continue
            try:
                img = Image.open(p).convert("RGB")
            except Exception:
                stats["illisible"] += 1
                continue
            h = imagehash.phash(img)
            if is_dup(h, seen):
                stats["doublon"] += 1
                continue
            prob = clip_class_prob(img, cls)
            best_clip = max(best_clip, prob)
            if prob < CLIP_THR:
                stats["clip"] += 1
                continue
            shutil.copy(
                p, out / f"extra_{cls}_{stats['retenues']:03d}{p.suffix.lower()}"
            )
            seen.append(h)
            stats["retenues"] += 1
        print(f"{cls}: {stats} | meilleur score CLIP vu = {best_clip:.2f}")


if __name__ == "__main__":
    main()