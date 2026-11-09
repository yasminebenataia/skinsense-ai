import io
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from ..config import settings
from ..database import get_db
from ..deps import get_current_user
from ..models import Analysis, Product, User
from ..schemas import AnalysisOut, AnalysisSummary, Preferences
from ..services.predictor import SKIN_LABELS, predictor
from ..services.recommend import derive_needs, product_to_dict, recommend

router = APIRouter(prefix="/api", tags=["analyse"])


def _to_out(a: Analysis) -> AnalysisOut:
    return AnalysisOut(
        id=a.id, createdAt=a.created_at,
        skinType={"id": a.skin_type, "label": SKIN_LABELS.get(a.skin_type, a.skin_type.capitalize()), "confidence": a.confidence},
        concerns=a.concerns, needs=a.needs, recommendations=a.recommendations,
        simulated=a.simulated, notice=a.notice,
    )


@router.post("/analyze", response_model=AnalysisOut)
async def analyze(
    files: list[UploadFile] = File(...),
    preferences: str = Form("{}"),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not 1 <= len(files) <= settings.max_images:
        raise HTTPException(status_code=422, detail=f"Envoyez entre 1 et {settings.max_images} images")
    try:
        prefs = Preferences.model_validate_json(preferences or "{}")
    except ValidationError:
        raise HTTPException(status_code=422, detail="Préférences invalides")

    images: list[Image.Image] = []
    for f in files:
        data = await f.read()
        if len(data) > settings.max_image_bytes:
            raise HTTPException(status_code=413, detail=f"Image trop volumineuse : {f.filename}")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
            images.append(ImageOps.exif_transpose(img).convert("RGB"))
        except Exception:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"Fichier image invalide : {f.filename}")

    pred = await run_in_threadpool(predictor.predict, images)
    products = [product_to_dict(p) for p in db.scalars(select(Product))]
    recs = recommend(pred["concerns"], pred["skin_type"], prefs.model_dump(), products)

    analysis = Analysis(
        user_id=user.id, skin_type=pred["skin_type"]["id"], confidence=pred["skin_type"]["confidence"],
        concerns=pred["concerns"], needs=derive_needs(pred["concerns"]), recommendations=recs,
        image_paths=[], simulated=pred["simulated"], notice=pred["notice"],
    )
    db.add(analysis)
    db.flush()  # obtient analysis.id

    folder = Path(settings.upload_dir) / str(user.id) / str(analysis.id)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, img in enumerate(images):
        p = folder / f"face_{i}.jpg"
        img.save(p, "JPEG", quality=90)  # ré-encodage : supprime les métadonnées EXIF
        paths.append(str(p))
    analysis.image_paths = paths
    db.commit()

    return _to_out(analysis)


@router.get("/analyses", response_model=list[AnalysisSummary])
def history(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Analysis).where(Analysis.user_id == user.id).order_by(Analysis.created_at.desc()))
    return [AnalysisSummary(id=a.id, createdAt=a.created_at, skinType=a.skin_type, simulated=a.simulated) for a in rows]


@router.get("/analyses/{analysis_id}", response_model=AnalysisOut)
def get_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = db.get(Analysis, analysis_id)
    if not a or a.user_id != user.id:
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    return _to_out(a)


@router.delete("/analyses/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = db.get(Analysis, analysis_id)
    if not a or a.user_id != user.id:
        raise HTTPException(status_code=404, detail="Analyse introuvable")
    shutil.rmtree(Path(settings.upload_dir) / str(user.id) / str(a.id), ignore_errors=True)  # supprime aussi les photos
    db.delete(a)
    db.commit()
