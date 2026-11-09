from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import io
import shutil
import time

import cv2
import imagehash
import requests
import torch
from ddgs import DDGS
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parents[2]
ORIGIN_DIR = ROOT / "data/raw/skin_type/data"
OUT_ROOT = ROOT / "data/raw/skin_type_extra150"
CAND_DIR = OUT_ROOT / "_candidates"

# ---------------- Paramètres ----------------
N_PER_CLASS = 150          # images à garder par classe
CAND_TARGET = 900          # nb de candidats à télécharger par classe (avant filtrage)
MIN_SIDE = 224             # taille minimale (px)
MIN_BLUR = 60              # netteté minimale (variance du Laplacien)
PHASH_DIST = 6             # distance pour considérer un doublon
MAX_RESULTS_PER_QUERY = 100
DL_WORKERS = 12            # téléchargements en parallèle

MIN_FACE_RATIO = 0.08      # le visage doit occuper au moins 8 % de l'image
MAX_FACES = 1              # rejette collages / photos de groupe
FACE_THR = 0.55            # CLIP : proba "photo de visage avec peau" (3 classes cumulées)
CLASS_SHARE_THR = 0.30     # CLIP : part de la classe visée parmi les 3 types de peau
# --------------------------------------------

QUERIES = {
    "oily": [
        "oily skin face close up",
        "shiny oily face skin",
        "oily skin T-zone face photo",
        "greasy shiny forehead face",
        "oily facial skin pores close up",
        "woman with oily skin face portrait",
        "man with oily skin face",
        "oily skin enlarged pores nose cheeks",
        "oily face shine forehead nose",
        "oily combination skin face macro",
    ],
    "dry": [
        "dry flaky skin face close up",
        "dry skin face dermatology",
        "dehydrated dry skin face photo",
        "flaky dry skin on face cheeks",
        "woman with dry skin face portrait",
        "man with dry skin face",
        "dry peeling skin face close up",
        "winter dry skin face flaking",
        "xerosis facial skin face close up",
        "rough dry skin face texture",
    ],
    "normal": [
        "normal healthy skin face close up",
        "balanced clear skin face",
        "healthy glowing skin face photo",
        "woman natural skin face no makeup close up",
        "man natural skin face close up",
        "clear smooth skin face portrait",
        "bare face natural skin texture",
        "healthy skin face macro",
        "normal skin type face portrait",
        "natural skin no makeup face closeup",
    ],
}

# Descriptions CLIP : 3 classes de peau (indices 0..2) puis les négatifs
PROMPTS = {
    "oily":   "a close-up photo of a human face with oily shiny skin",
    "dry":    "a close-up photo of a human face with dry flaky skin",
    "normal": "a close-up photo of a human face with normal healthy skin",
}
NEGATIVES = [
    "an image with text, a caption or a watermark",
    "an infographic or a diagram with words",
    "a skincare product, cream jar or bottle",
    "medicine, pills or a pharmacy product",
    "a person holding a cosmetic product",
    "a before and after collage of several photos",
    "a cartoon, drawing or medical illustration",
    "a close-up of a hand, arm, leg or other body part",
    "a landscape or an object",
]
CLASSES = list(PROMPTS)
TEXTS = list(PROMPTS.values()) + NEGATIVES

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def count_files(d):
    return sum(1 for p in d.rglob("*") if p.is_file()) if d.exists() else 0


# 1) Téléchargement via DuckDuckGo (ddgs + requests), reprenable
def fetch_one(url, d):
    name = hashlib.md5(url.encode()).hexdigest()[:12] + ".jpg"
    path = d / name
    if path.exists():
        return False
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return False
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        img.save(path, "JPEG", quality=95)
        return True
    except Exception:
        return False


def search_images(q):
    for attempt in range(2):
        try:
            return DDGS().images(q, max_results=MAX_RESULTS_PER_QUERY)
        except Exception as e:
            print(f"  [ddg] erreur '{q}' (essai {attempt + 1}): {e}")
            time.sleep(5)
    return []


def download_class(cls):
    d = CAND_DIR / cls
    d.mkdir(parents=True, exist_ok=True)
    for q in QUERIES[cls]:
        if count_files(d) >= CAND_TARGET:
            break
        results = search_images(q)
        urls = [r.get("image") for r in results if r.get("image")]
        with ThreadPoolExecutor(max_workers=DL_WORKERS) as ex:
            new = sum(ex.map(lambda u: fetch_one(u, d), urls))
        print(f"  [ddg] '{q}' -> {len(urls)} URLs, {new} nouvelles images "
              f"(total {count_files(d)})")
        time.sleep(2)


def ensure_candidates(cls):
    d = CAND_DIR / cls
    n = count_files(d)
    print(f"[{cls}] candidats déjà présents : {n}")
    if n < CAND_TARGET:
        print(f"[{cls}] téléchargement via DuckDuckGo...")
        download_class(cls)
        n = count_files(d)
        print(f"[{cls}] après téléchargement : {n} fichiers")
    return n


# 2) Filtres
try:
    CASCADES = [
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
        cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"),
    ]
    if any(c.empty() for c in CASCADES):
        raise RuntimeError("cascade vide")
except Exception as e:
    CASCADES = []
    print(f"ATTENTION : détecteur de visage OpenCV indisponible ({e}). "
          f"Seul le filtre CLIP sera utilisé pour les visages.")


def face_check(img_bgr):
    """Retourne (ok, motif). Exige un seul visage assez grand."""
    if not CASCADES:
        return True, ""
    h, w = img_bgr.shape[:2]
    pad = int(0.25 * max(h, w))  # marge : aide sur les gros plans
    padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad,
                                cv2.BORDER_CONSTANT, value=(128, 128, 128))
    gray = cv2.equalizeHist(cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY))
    min_size = max(40, int(0.15 * min(h, w)))
    faces = []
    for c in CASCADES:
        f = c.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                               minSize=(min_size, min_size))
        if len(f):
            faces = list(f)
            break
    if not faces:
        return False, "no_face"
    ratios = [(fw * fh) / (w * h) for (_, _, fw, fh) in faces]
    if max(ratios) < MIN_FACE_RATIO:
        return False, "face_small"
    if sum(r >= 0.03 for r in ratios) > MAX_FACES:
        return False, "multi_face"
    return True, ""


def ok_quality(img_bgr):
    h, w = img_bgr.shape[:2]
    if min(h, w) < MIN_SIDE:
        return False
    blur = cv2.Laplacian(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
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
def clip_scores(img, target):
    """Retourne (face_prob, class_share) pour la classe visée."""
    inp = proc(text=TEXTS, images=img, return_tensors="pt", padding=True)
    probs = model(**inp).logits_per_image.softmax(-1)[0]
    skin = probs[: len(CLASSES)]
    face_prob = skin.sum().item()
    share = (skin[CLASSES.index(target)] / skin.sum()).item()
    return face_prob, share


# 3) Pipeline
def main():
    seen_origin = load_hashes()
    print(f"Images de référence (dossier d'origine) : {len(seen_origin)}")
    for cls in CLASSES:
        n_cand = ensure_candidates(cls)
        out = OUT_ROOT / cls
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob(f"extra_{cls}_*"):  # repart propre à chaque lancement
            old.unlink()
        seen = list(seen_origin)
        stats = {"candidats": n_cand, "qualite": 0, "no_face": 0, "face_small": 0,
                 "multi_face": 0, "doublon": 0, "clip_non_visage": 0,
                 "clip_classe": 0, "retenues": 0}
        for p in sorted((CAND_DIR / cls).glob("*")):
            if stats["retenues"] >= N_PER_CLASS:
                break
            img_bgr = cv2.imread(str(p))
            if img_bgr is None or not ok_quality(img_bgr):
                stats["qualite"] += 1
                continue
            ok, why = face_check(img_bgr)
            if not ok:
                stats[why] += 1
                continue
            img = Image.open(p).convert("RGB")
            h = imagehash.phash(img)
            if is_dup(h, seen):
                stats["doublon"] += 1
                continue
            face_prob, share = clip_scores(img, cls)
            if face_prob < FACE_THR:
                stats["clip_non_visage"] += 1
                continue
            if share < CLASS_SHARE_THR:
                stats["clip_classe"] += 1
                continue
            shutil.copy(
                p, out / f"extra_{cls}_{stats['retenues']:03d}{p.suffix.lower()}"
            )
            seen.append(h)
            stats["retenues"] += 1
        print(f"{cls}: {stats}")


if __name__ == "__main__":
    main()