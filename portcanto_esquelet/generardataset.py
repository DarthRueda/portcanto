import numpy as np
import os
import logging
import csv

def generar_dataset(num, ind, dicc):
    """
    Genera un dataset de ciclistes amb temps de pujada (tp), baixada (tb) i total (tt)
    """
    import numpy as np

    # Si dicc és un dict individual, el convertim en llista
    if isinstance(dicc, dict):
        dicc = [dicc]

    dataset = []
    for i in range(num):
        tipus = dicc[i % len(dicc)]  # ara sempre és una llista
        tp = np.random.normal(tipus["mu_p"], tipus["sigma"])
        tb = np.random.normal(tipus["mu_b"], tipus["sigma"])
        tt = tp + tb
        dataset.append([ind + i, tp, tb, tt])
    return dataset


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    str_ciclistes = "data/ciclistes.csv"

    mu_p_be = 3240
    mu_p_me = 4268
    mu_b_bb = 1440
    mu_b_mb = 2160
    sigma = 240

    dicc = [
        {"name": "BEBB", "mu_p": mu_p_be, "mu_b": mu_b_bb, "sigma": sigma},
        {"name": "BEMB", "mu_p": mu_p_be, "mu_b": mu_b_mb, "sigma": sigma},
        {"name": "MEBB", "mu_p": mu_p_me, "mu_b": mu_b_bb, "sigma": sigma},
        {"name": "MEMB", "mu_p": mu_p_me, "mu_b": mu_b_mb, "sigma": sigma},
    ]

    dataset_total = []
    dorsal_inicial = 1
    for tipus in dicc:
        dataset_total.extend(generar_dataset(50, dorsal_inicial, [tipus]))
        dorsal_inicial += 50

    # Guardem a CSV
    with open(str_ciclistes, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "pujada_seg", "baixada_seg", "tt"])
        writer.writerows(dataset_total)

    logging.info(f"S'ha generat {str_ciclistes}")
