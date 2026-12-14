# SkinSense AI — Backend (FastAPI + PostgreSQL)

## Lancer en local (sans Docker, SQLite par défaut)
```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # puis éditer (SQLite : DATABASE_URL=sqlite:///./skinsense.db)
uvicorn app.main:app --reload --port 8000
```
Docs interactives : http://localhost:8000/docs · Santé : http://localhost:8000/health

## Avec Docker + PostgreSQL
Fusionner `docker-compose.backend.example.yml` dans le `docker-compose.yml` racine, puis `docker compose up --build`.

## Brancher les modèles

Les checkpoints PyTorch/timm produits par `src.models.train` sont déployés depuis
les alias `Production` de MLflow :

```bash
python -m src.models.deploy_production --task skin_type
python -m src.models.deploy_production --task skin_problem
```

Les fichiers et manifestes sont placés dans `backend/models/`. Le volume est
monté en lecture seule par Compose. `/health` expose l'identité des modèles et
les métriques d'inférence ; `/ready` renvoie HTTP 503 tant que les deux modèles
ne sont pas disponibles.

## Endpoints
| Méthode | Route | Rôle |
|---|---|---|
| POST | /api/auth/register · /api/auth/login | Inscription / connexion → `{token, user}` |
| GET | /api/auth/me | Utilisateur courant |
| GET/PUT | /api/preferences | Préférences |
| POST | /api/analyze | Photos (`files`) + `preferences` (JSON) → analyse + recommandations |
| GET | /api/analyses · /api/analyses/{id} | Historique / détail |
| DELETE | /api/analyses/{id} | Supprime l'analyse et ses photos |
| GET | /api/products | Catalogue |
| GET/POST | /api/favorites · /api/favorites/{id} | Favoris (bascule) |

## Tests
```bash
pytest -q
```

Ne pas utiliser les valeurs de développement pour `SECRET_KEY` ou
`POSTGRES_PASSWORD`. Le fichier Compose exige ces variables explicitement.
