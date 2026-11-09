import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .database import Base, SessionLocal, engine
from .routers import analyze, auth, preferences, products, profile
from .services.avatar import AVATAR_DIR
from .services.predictor import predictor
from .services.seed import seed_products

log = logging.getLogger("skinsense")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if settings.secret_key == "change-me":
        log.warning("SECRET_KEY par défaut : à changer avant tout déploiement !")
    Base.metadata.create_all(engine)  # simple pour démarrer ; passer à Alembic ensuite
    with SessionLocal() as db:
        seed_products(db)
    yield


app = FastAPI(title="SkinSense AI API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=settings.origins, allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

app.include_router(auth.router)
app.include_router(profile.router)
app.include_router(preferences.router)
app.include_router(products.router)
app.include_router(analyze.router)

# Seules les photos de profil sont publiques (jamais le reste de uploads/ : photos d'analyse)
app.mount("/avatars", StaticFiles(directory=AVATAR_DIR), name="avatars")


@app.get("/health", tags=["système"])
def health():
    return {"status": "ok", "models": predictor.status}