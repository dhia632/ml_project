"""Déploiements Prefect : planification automatique des flows."""

from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, install_flow, train_flow

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02h00
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    )
