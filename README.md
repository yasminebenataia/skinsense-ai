# SkinSense AI

Assistant cosmétique intelligent : analyse d'une photo du visage (type de peau et
caractéristiques visibles : acné, rougeurs, pigmentation), explicabilité avec Grad-CAM
et recommandation de produits personnalisée.

> Prototype académique. Ne constitue pas un diagnostic médical.

## Datasets

- Normal / Dry / Oily Skin Type (Kaggle) : type de peau
- ACNE04 (Kaggle) : acné et imperfections (niveaux de sévérité)
- Facial Skin, Acne / Pigmentation / Pores / Wrinkles (Kaggle) : pigmentation et rougeurs
  uniquement (les autres classes ne sont pas utilisées)
- MHS BLOOM Neutral Dermacosmetics (GitHub) : catalogue de produits

## Structure du dépôt

Voir l'arborescence : `src/` (Deep Learning et MLOps), `backend/` (API FastAPI),
`frontend/` (React), `data/` (versionné avec DVC).

## Documentation

- Exploration des datasets : `notebooks/01_exploration_datasets.ipynb`

## Récupérer les données

```bash
pip install "dvc[gdrive]"
dvc pull
```

## Installation

À compléter (jalons suivants).

## Auteurs

- Yasmine ben ataia
- Amira May
- Aziz Wesleti

TEK-UP.
