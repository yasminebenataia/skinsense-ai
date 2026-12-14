# Contribuer — conventions de l'équipe

## Branches

| Branche | Rôle | Déploiement |
|---|---|---|
| `main` | Code livrable, protégé (PR + CI verte obligatoires) | CD : staging, puis prod après approbation |
| `develop` | Intégration continue des fonctionnalités | CI uniquement (environnement dev) |
| `feature/<sujet>` | Une fonctionnalité (ex. `feature/drift-monitoring`) | CI sur chaque push |
| `fix/<sujet>`, `hotfix/<sujet>` | Corrections (`hotfix` part de `main`) | CI, puis CD |
| `ct/retrain-<id>` | Créée automatiquement par le workflow CT | PR vers `main` |

Flux : `feature/*` → PR vers `develop` → PR `develop` → `main` → tag `vX.Y.Z` pour une release.

```bash
git checkout develop && git pull
git checkout -b feature/ma-fonctionnalite
# ... commits ...
git push -u origin feature/ma-fonctionnalite   # puis PR vers develop
```

## Commits (Conventional Commits)

`feat:`, `fix:`, `data:` (nouvelle version DVC), `model:` (params / architecture), `ci:`, `docs:`, `test:`, `refactor:`.

## Avant d'ouvrir une PR

```bash
make lint && make test        # ruff + tests unitaires et d'intégration
git pull && dvc pull          # avant tout `dvc repro`
dvc repro && dvc push         # si les données ou paramètres ont changé, puis committer dvc.lock
```

- Ne jamais committer de données, de modèles (`*.pth`, `*.onnx`) ou de secrets (`.env`, `.dvc/config.local`).
- Si `dvc.lock` est en conflit, le régénérer avec `dvc repro` au lieu de le fusionner à la main.
- Toute nouvelle fonction ML s'accompagne d'un test dans `tests/unit/`.
