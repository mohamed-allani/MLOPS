"""Etape 05 - Deploiement planifie des flows Prefect.

Terminal 1 : prefect server start                      (UI : http://localhost:4200)
Terminal 2 : python deploiement_prefect.py             (worker : execute les flows)
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
             prefect deployment run 'train/ml-pipeline-train'

Planification : l'expression cron est interpretee par le serveur Prefect
(UTC par defaut). "0 2 * * *" = tous les jours a 02:00.
"""

import os

# Pointe sur le serveur local (equivalent de `prefect config set PREFECT_API_URL=...`)
# Doit etre defini AVANT l'import de prefect.
os.environ.setdefault("PREFECT_API_URL", "http://127.0.0.1:4200/api")

from prefect import serve  # noqa: E402

from pipeline_prefect import (  # noqa: E402
    all_flow,
    clean_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        # Planifies : une fois par jour
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            cron="0 6 * * *",
            tags=["evaluation", "mlops"],
        ),
        # Lancement manuel (prefect deployment run ...)
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["code", "mlops"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
        clean_flow.to_deployment(
            name="ml-pipeline-clean", tags=["maintenance", "mlops"]
        ),
    )
