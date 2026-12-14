import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import settings
from .database import Base, SessionLocal, engine
from .routers import analyze, auth, preferences, products, profile
from .services.avatar import AVATAR_DIR
from .services.inference import models_status
from .services.metrics import snapshot
from .services.seed import seed_products

log = logging.getLogger("skinsense")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.secret_key == "change-me":
        log.warning(
            "SECRET_KEY par défaut : à changer avant tout déploiement !"
        )

    # Initialisation de la base de données
    Base.metadata.create_all(bind=engine)

    # Insertion des produits initiaux
    with SessionLocal() as db:
        seed_products(db)

    yield


app = FastAPI(
    title="SkinSense AI API",
    version="0.1.0",
    lifespan=lifespan
)

# Configuration CORS : communication React / FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes API
app.include_router(auth.router)
app.include_router(profile.router)
app.include_router(preferences.router)
app.include_router(products.router)
app.include_router(analyze.router)

# Images des avatars
app.mount(
    "/avatars",
    StaticFiles(directory=AVATAR_DIR),
    name="avatars"
)


@app.get("/health", tags=["système"])
def health():
    return {
        "status": "ok",
        "models": models_status(),
        "metrics": snapshot(),
    }


@app.get("/ready", tags=["système"])
def ready():
    models = models_status()
    ready = bool(models["skin_type_file"] and models["skin_problem_file"])
    if not ready:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail={"status": "not_ready", "models": models})
    return {"status": "ready", "models": models}


@app.get("/test", tags=["système"])
def test():
    return {
        "message": "Connexion React - FastAPI réussie !"
    }