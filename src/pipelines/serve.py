"""Planification des flows Prefect (variante simple `serve()` : ce processus exécute les runs).

  prefect server start                  # UI : http://localhost:4200  (ou service `prefect-server` du compose)
  python -m src.pipelines.serve         # enregistre les deployments + exécute les runs planifiés

Planning :
  - drift-monitoring  : tous les jours à 02:00 (Africa/Tunis) -> déclenche le CT si drift ;
  - continuous-training : toutes les 6 h, réentraîne si >= 20 nouvelles images ont été ingérées ;
  - training-pipeline : réentraînement périodique hebdomadaire (lundi 03:00) + déclenchement manuel ;
  - ingestion         : à la demande (bouton « Run » de l'UI ou `prefect deployment run`).
Variante avec work pool + worker (infra dédiée, Docker) : voir prefect.yaml.
"""
from __future__ import annotations

from datetime import timedelta

from prefect import serve
from prefect.schedules import Cron, Interval

from src.pipelines.flows import continuous_training_flow, drift_monitoring_flow, ingestion_flow, training_flow

TZ = "Africa/Tunis"


def deployments():
    return [
        drift_monitoring_flow.to_deployment(name="daily-drift-check", schedule=Cron("0 2 * * *", timezone=TZ),
                                            tags=["monitoring"]),
        continuous_training_flow.to_deployment(name="ct-new-data", schedule=Interval(timedelta(hours=6)),
                                               parameters={"min_new_images": 20}, tags=["ct"]),
        training_flow.to_deployment(name="weekly-retraining", schedule=Cron("0 3 * * 1", timezone=TZ),
                                    tags=["training"]),
        ingestion_flow.to_deployment(name="manual-ingestion", tags=["data"]),
    ]


if __name__ == "__main__":
    serve(*deployments())
