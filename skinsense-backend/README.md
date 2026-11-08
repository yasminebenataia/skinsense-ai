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

## Brancher le CNN
1. Entraîner/exporter le modèle en Keras : `model.save("backend/models/skin_type.keras")`.
2. Vérifier `CLASS_NAMES` (ordre des classes à l'entraînement) et `PREPROCESS` (rescale ou none) dans `.env`.
3. Décommenter `tensorflow` dans `requirements.txt` et relancer. `/health` doit afficher `skin_type_model: true`.
4. (Optionnel) modèle multi-label `models/concerns.keras` : 5 sorties sigmoïdes dans l'ordre
   imperfections, texture, rougeurs, pigmentation, secheresse.
Sans modèle, l'API renvoie des résultats simulés (`simulated: true`).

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
