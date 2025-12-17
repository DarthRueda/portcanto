"""
@ IOC - Arnau Rueda
"""

import sys
import logging
import mlflow

sys.path.append(".")

from clustersciclistes import (
    load_dataset,
    clean_data,
    extract_true_labels,
    clustering_kmeans,
)

from sklearn.metrics.cluster import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
)


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    EXPERIMENT_NAME = "K sklearn ciclistes"
    PATH_DATASET = "./data/ciclistes.csv"

    # Creem o recuperem l'experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Carreguem i preparem les dades
    df = load_dataset(PATH_DATASET)
    df = clean_data(df)
    df, true_labels = extract_true_labels(df)

    x_data = df[["pujada_seg", "baixada_seg"]]

    # Variem K de 2 a 8
    for k in range(2, 9):

        with mlflow.start_run(run_name=f"K={k}"):

            logging.info("Entrenant KMeans amb K=%s", k)

            model = clustering_kmeans(x_data, n_clusters=k)

            # Calculem les metriques
            hom = homogeneity_score(true_labels, model.labels_)
            comp = completeness_score(true_labels, model.labels_)
            vme = v_measure_score(true_labels, model.labels_)

            # Guardar parametres
            mlflow.log_param("k", k)

            # Guardar metriques
            mlflow.log_metric("homogeneity", hom)
            mlflow.log_metric("completeness", comp)
            mlflow.log_metric("v_measure", vme)

            # Guardar model
            mlflow.sklearn.log_model(model, artifact_path="model")

    print("S'han generat els runs correctament a MLflow")
