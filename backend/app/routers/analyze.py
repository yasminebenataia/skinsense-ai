import io
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.services.inference import get_predictor

from ..database import get_db
from ..deps import get_current_user
from ..models import Analysis, Product, User, UserPreference
from ..schemas import Preferences
from ..services.recommend import product_to_dict, recommend_with_gemini

router = APIRouter(prefix="/api", tags=["analyze"])

MAX_BYTES = 10 * 1024 * 1024  # 10 Mo par image
MAX_IMAGES = 10

TYPE_LABELS = {"dry": "Sèche", "normal": "Normale", "oily": "Grasse"}
CONCERN_LABELS = {"acne": "Acné", "pigmentation": "Pigmentation", "rougeur": "Rougeurs"}
# Les classes du modèle -> identifiants utilisés par le catalogue produits (targets)
CONCERN_TO_CATALOG = {"acne": "imperfections", "rougeur": "rougeurs", "pigmentation": "pigmentation"}
NEEDS_BY_TYPE = {
    "dry": ["hydratation intense", "nettoyage doux"],
    "normal": ["entretien équilibré", "protection solaire"],
    "oily": ["contrôle du sébum", "nettoyage doux"],
}
NEEDS_BY_CONCERN = {
    "acne": ["soin anti-imperfections"],
    "pigmentation": ["anti-taches", "protection solaire SPF50"],
    "rougeur": ["soin apaisant", "protection solaire"],
}

SCHEMA = {
    "requestBody": {
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
                        "urls": {"type": "array", "items": {"type": "string"}},
                        "preferences": {"type": "string"},
                    },
                }
            }
        }
    }
}


def _open_image(data: bytes, name: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, f"Image invalide : {name}")


def _check_url(url: str):
    """Refuse les URL vers le réseau interne (protection SSRF)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise HTTPException(400, f"URL invalide : {url}")
    try:
        ips = {i[4][0] for i in socket.getaddrinfo(p.hostname, None)}
    except socket.gaierror:
        raise HTTPException(400, f"Hôte introuvable : {url}")
    for ip in ips:
        a = ipaddress.ip_address(ip)
        if a.is_private or a.is_loopback or a.is_link_local or a.is_reserved:
            raise HTTPException(400, "URL non autorisée")


async def _download(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
        for _ in range(4):
            _check_url(url)
            try:
                r = await client.get(url)
            except httpx.HTTPError:
                raise HTTPException(400, f"Téléchargement impossible : {url}")
            if r.is_redirect:
                url = urljoin(url, r.headers.get("location", ""))
                continue
            if r.status_code != 200:
                raise HTTPException(400, f"Téléchargement impossible ({r.status_code}) : {url}")
            if len(r.content) > MAX_BYTES:
                raise HTTPException(413, "Image trop grande (max 10 Mo)")
            return r.content
    raise HTTPException(400, "Trop de redirections")


def _read_prefs(raw, user: User, db: Session) -> dict:
    """Préférences envoyées avec la requête ; si vides, celles enregistrées en base."""
    sent: dict = {}
    if isinstance(raw, str) and raw.strip():
        try:
            sent = Preferences.model_validate_json(raw).model_dump()
        except ValidationError:
            raise HTTPException(422, "Préférences invalides")
    if any(sent.values()):
        return sent
    row = db.get(UserPreference, user.id)
    return Preferences(**(row.data if row else {})).model_dump()


def _to_contract(res: dict, prefs: dict, products: list[dict]) -> dict:
    """Convertit la sortie du modèle vers le format attendu par le frontend + recommandations."""
    st = res["skin_type"]
    problems = res["problems"]  # triés du plus probable au moins probable
    kept = [p for p in problems if p["confidence"] >= 0.10] or problems[:1]

    concerns = [
        {"id": p["label"], "label": CONCERN_LABELS.get(p["label"], p["label"]), "score": p["confidence"]}
        for p in kept
    ]
    needs = list(NEEDS_BY_TYPE.get(st["label"], []))
    for p in kept:
        needs += [n for n in NEEDS_BY_CONCERN.get(p["label"], []) if n not in needs]

    skin_type = {
        "id": st["label"],
        "label": TYPE_LABELS.get(st["label"], st["label"]),
        "confidence": st["confidence"],
    }
    # Le moteur de recommandation parle le vocabulaire du catalogue (imperfections, rougeurs...)
    catalog_concerns = [
        {"id": CONCERN_TO_CATALOG.get(c["id"], c["id"]), "label": c["label"], "score": c["score"]}
        for c in concerns
    ]
    return {
        "skinType": skin_type,
        "concerns": concerns,
        "needs": needs,
        "recommendations": recommend_with_gemini(catalog_concerns, skin_type, prefs, products),
    }


def _simulated_result() -> dict:
    """Keep local development usable when production checkpoints are absent."""
    return {
        "skin_type": {"label": "normal", "confidence": 0.5},
        "problems": [
            {"label": "acne", "confidence": 0.2},
            {"label": "pigmentation", "confidence": 0.2},
            {"label": "rougeur", "confidence": 0.2},
            {"label": "texture", "confidence": 0.2},
            {"label": "secheresse", "confidence": 0.2},
        ],
    }


def _to_out(a: Analysis) -> dict:
    return {
        "id": a.id,
        "createdAt": a.created_at,
        "skinType": {
            "id": a.skin_type,
            "label": TYPE_LABELS.get(a.skin_type, a.skin_type),
            "confidence": a.confidence,
        },
        "concerns": a.concerns,
        "needs": a.needs,
        "recommendations": a.recommendations,
    }


@router.post("/analyze", openapi_extra=SCHEMA)
async def analyze(
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    form = await request.form()

    files = [
        f for f in form.getlist("files")
        if isinstance(f, StarletteUploadFile) and f.filename
    ]
    urls = [
        u.strip() for u in form.getlist("urls")
        if isinstance(u, str) and u.strip().lower().startswith(("http://", "https://"))
    ]

    if not files and not urls:
        raise HTTPException(422, "Envoie au moins une image (files) ou une URL http(s) (urls)")
    if len(files) + len(urls) > MAX_IMAGES:
        raise HTTPException(400, f"Maximum {MAX_IMAGES} images")

    prefs = _read_prefs(form.get("preferences"), user, db)

    images = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"Image trop grande : {f.filename}")
        images.append(_open_image(data, f.filename))
    for u in urls:
        images.append(_open_image(await _download(u), u))

    simulated = False
    try:
        result = await run_in_threadpool(get_predictor().predict, images)
    except FileNotFoundError:
        result = _simulated_result()
        simulated = True
    products = [product_to_dict(p, include_price=True) for p in db.scalars(select(Product))]
    out = await run_in_threadpool(_to_contract, result, prefs, products)

    # Enregistrement en base (les photos ne sont PAS conservées : image_paths reste vide)
    row = Analysis(
        user_id=user.id,
        skin_type=out["skinType"]["id"],
        confidence=out["skinType"]["confidence"],
        concerns=out["concerns"],
        needs=out["needs"],
        recommendations=out["recommendations"],
        image_paths=[],
        simulated=simulated,
    )
    db.add(row)
    db.commit()
    response = _to_out(row)
    response["simulated"] = simulated
    if simulated:
        response["notice"] = "Modèles absents : résultat simulé pour le développement local."
    return response


@router.get("/analyses")
def history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Analysis).where(Analysis.user_id == user.id).order_by(Analysis.created_at.desc()))
    return [
        {"id": a.id, "createdAt": a.created_at, "skinType": TYPE_LABELS.get(a.skin_type, a.skin_type)}
        for a in rows
    ]


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = db.get(Analysis, analysis_id)
    if not a or a.user_id != user.id:
        raise HTTPException(404, "Analyse introuvable")
    return _to_out(a)


@router.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = db.get(Analysis, analysis_id)
    if not a or a.user_id != user.id:
        raise HTTPException(404, "Analyse introuvable")
    db.delete(a)
    db.commit()