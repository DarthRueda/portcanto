"""
@ IOC - CE IABD
"""

import logging
import pickle
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.metrics.cluster import (
    homogeneity_score,
    completeness_score,
    v_measure_score,
)


def load_dataset(path):
    """
    Carrega el dataset de ciclistes.

    Args:
        path (str): ruta al fitxer CSV

    Returns:
        pandas.DataFrame: dataframe carregat
    """
    return pd.read_csv(path)


def exploratory_data_analysis(dataframe):
    """
    Realitza una anàlisi exploratòria bàsica del dataframe.

    Args:
        dataframe (pandas.DataFrame): dades dels ciclistes
    """
    logging.info("Primeres files del dataset:\n%s", dataframe.head())
    logging.info("Descripció estadística:\n%s", dataframe.describe())


def clean_data(dataframe):
    """
    Elimina les columnes innecessàries per al clustering.
    Només elimina les que existeixen al dataframe.

    Args:
        dataframe (pandas.DataFrame)

    Returns:
        pandas.DataFrame net
    """
    cols_to_drop = [c for c in ["dorsal", "tt"] if c in dataframe.columns]
    return dataframe.drop(columns=cols_to_drop)


def extract_true_labels(dataframe):
    """
    Extreu els labels reals dels ciclistes.

    Args:
        dataframe (pandas.DataFrame)

    Returns:
        tuple: (dataframe sense tipus, array de labels reals)
    """
    true_labels = dataframe["tipus"].values
    dataframe = dataframe.drop(columns=["tipus"])
    return dataframe, true_labels


def visualitzar_pairplot(dataframe):
    """
    Genera un pairplot per visualitzar possibles clústers.

    Args:
        dataframe (pandas.DataFrame)
    """
    Path("img").mkdir(exist_ok=True)
    sns.pairplot(dataframe)
    plt.savefig("img/pairplot.png")
    plt.close()


def clustering_kmeans(data, n_clusters=4):
    """
    Entrena un model KMeans.

    Args:
        data (pandas.DataFrame): dades de pujada i baixada
        n_clusters (int): nombre de clústers

    Returns:
        sklearn.cluster.KMeans
    """
    model = KMeans(n_clusters=n_clusters, random_state=42)
    model.fit(data)
    return model


def visualitzar_clusters(data, labels):
    """
    Visualitza els clústers trobats pel model.

    Args:
        data (pandas.DataFrame)
        labels (array): labels assignats pel model
    """
    Path("img").mkdir(exist_ok=True)

    plt.figure()
    plt.scatter(
        data["pujada_seg"],
        data["baixada_seg"],
        c=labels,
    )
    plt.xlabel("Temps pujada (seg)")
    plt.ylabel("Temps baixada (seg)")
    plt.title("Visualització dels clústers")
    plt.savefig("img/clusters.png")
    plt.close()


def associar_clusters_patrons(tipus_dict, model):
    """
    Associa els labels del model KMeans als tipus de ciclistes.

    Args:
        tipus_dict (list): llista de diccionaris amb tipus de ciclistes
        model (KMeans): model entrenat

    Returns:
        list: tipus actualitzats amb labels
    """
    centres = model.cluster_centers_

    sumes = [(i, centre[0] + centre[1]) for i, centre in enumerate(centres)]
    sumes.sort(key=lambda x: x[1])

    tipus_dict[0]["label"] = sumes[-1][0]  # BEBB (suma més gran)
    tipus_dict[3]["label"] = sumes[0][0]   # MEMB (suma més petita)

    restants = [sumes[1][0], sumes[2][0]]

    if centres[restants[0]][0] < centres[restants[1]][0]:
        tipus_dict[1]["label"] = restants[0]  # BEMB
        tipus_dict[2]["label"] = restants[1]  # MEBB
    else:
        tipus_dict[1]["label"] = restants[1]
        tipus_dict[2]["label"] = restants[0]

    return tipus_dict


def generar_informes(dataframe, tipus_dict):
    """
    Genera informes TXT per cada tipus de ciclista.

    Args:
        dataframe (pandas.DataFrame)
        tipus_dict (list)
    """
    Path("informes").mkdir(exist_ok=True)

    for tipus in tipus_dict:
        label = tipus["label"]
        nom = tipus["name"]
        df_tipus = dataframe[dataframe["label"] == label]

        output_path = Path(f"informes/{nom}.txt")
        df_tipus.to_csv(output_path, index=False)

    logging.info("S'han generat els informes a la carpeta informes/")


def nova_prediccio(dades, model):
    """
    Classifica nous ciclistes segons el model entrenat.

    Args:
        dades (list): nous ciclistes [id, tp, tb, tt]
        model (KMeans)

    Returns:
        tuple: (dataframe, prediccions)
    """
    df_nous = pd.DataFrame(
        dades,
        columns=["id", "pujada_seg", "baixada_seg", "tt"],
    )

    x_new = df_nous[["pujada_seg", "baixada_seg"]]
    prediccions = model.predict(x_new)

    return df_nous, prediccions


# Main
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    PATH_DATASET = "./data/ciclistes.csv"

    # Carrega i EDA
    dataframe = load_dataset(PATH_DATASET)
    exploratory_data_analysis(dataframe)

    # Neteja i labels
    dataframe = clean_data(dataframe)
    dataframe, true_labels = extract_true_labels(dataframe)

    # Visualització pairplot
    visualitzar_pairplot(dataframe)

    # Entrenament KMeans
    clustering_model = clustering_kmeans(dataframe[["pujada_seg", "baixada_seg"]])

    Path("model").mkdir(exist_ok=True)
    with open("model/clustering_model.pkl", "wb") as file:
        pickle.dump(clustering_model, file)


    # Scores
    HOMOGENEITY = homogeneity_score(true_labels, clustering_model.labels_)
    COMPLETENESS = completeness_score(true_labels, clustering_model.labels_)
    V_MEASURE = v_measure_score(true_labels, clustering_model.labels_)

    with open("model/scores.pkl", "wb") as file:
        pickle.dump(
            {
                "homogeneity": HOMOGENEITY,
                "completeness": COMPLETENESS,
                "v_measure": V_MEASURE,
            },
            file,
        )

    # Visualització clusters
    visualitzar_clusters(
        dataframe[["pujada_seg", "baixada_seg"]],
        clustering_model.labels_,
    )

    # Afegir columna label
    dataframe["label"] = clustering_model.labels_

    tipus = [
        {"name": "BEBB"},
        {"name": "BEMB"},
        {"name": "MEBB"},
        {"name": "MEMB"},
    ]

    tipus = associar_clusters_patrons(tipus, clustering_model)

    with open("model/tipus_dict.pkl", "wb") as file:
        pickle.dump(tipus, file)

    # Generar informes
    generar_informes(dataframe, tipus)

    # P8: Classificació nous ciclistes
    nous_ciclistes = [
        [500, 3230, 1430, 4670],  # BEBB
        [501, 3300, 2120, 5420],  # BEMB
        [502, 4010, 1510, 5520],  # MEBB
        [503, 4350, 2200, 6550],  # MEMB
    ]

    df_nous, prediccions = nova_prediccio(nous_ciclistes, clustering_model)

    print("\nClassificació de nous ciclistes")
    for i, pred in enumerate(prediccions):
        tipus_actual = [t for t in tipus if t["label"] == pred]
        print(
            f"Ciclista {df_nous.loc[i, 'id']} assignat al tipus {tipus_actual[0]['name']} (label {pred})"
        )
