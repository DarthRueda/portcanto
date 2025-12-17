"""
Test unitari per al projecte Port del Cantó
Inclou tests per generar_dataset i clustering de ciclistes
"""

import unittest
import os
import pickle

from generardataset import generar_dataset
from clustersciclistes import (
    load_dataset,
    clean_data,
    extract_true_labels,
    clustering_kmeans,
)


class TestGenerarDataset(unittest.TestCase):
    """
    Classe TestGenerarDataset
    """
    @classmethod
    def setUpClass(cls):
        # Constants per generar dataset
        cls.MU_P_BE = 3240
        cls.MU_P_ME = 4268
        cls.MU_B_BB = 1440
        cls.MU_B_MB = 2160
        cls.SIGMA = 240

        cls.dicc = [
            {"name": "BEBB", "mu_p": cls.MU_P_BE, "mu_b": cls.MU_B_BB, "sigma": cls.SIGMA},
            {"name": "BEMB", "mu_p": cls.MU_P_BE, "mu_b": cls.MU_B_MB, "sigma": cls.SIGMA},
            {"name": "MEBB", "mu_p": cls.MU_P_ME, "mu_b": cls.MU_B_BB, "sigma": cls.SIGMA},
            {"name": "MEMB", "mu_p": cls.MU_P_ME, "mu_b": cls.MU_B_MB, "sigma": cls.SIGMA},
        ]

    def test_longituddataset(self):
        """Comprova que el dataset generat té la longitud correcta"""
        arr = generar_dataset(200, 1, self.dicc[0])
        self.assertEqual(len(arr), 200)

    def test_valorsmitjatp(self):
        """Comprova que el temps mitjà de pujada (tp) és raonable"""
        arr = generar_dataset(100, 1, self.dicc[0])
        arr_tp = [row[1] for row in arr]  # tp és la segona columna
        tp_mig = sum(arr_tp) / len(arr_tp)
        self.assertLess(tp_mig, 3400)

    def test_valorsmitjatb(self):
        """Comprova que el temps mitjà de baixada (tb) és raonable"""
        arr = generar_dataset(100, 1, self.dicc[1])
        arr_tb = [row[2] for row in arr]  # tb és la tercera columna
        tb_mig = sum(arr_tb) / len(arr_tb)
        self.assertGreater(tb_mig, 2000)


class TestClustersCiclistes(unittest.TestCase):
    """
    Classe TestClustersCiclistes
    """

    @classmethod
    def setUpClass(cls):
        # Carreguem dataset i netegem dades
        cls.PATH_DATASET = "./data/ciclistes.csv"
        df = load_dataset(cls.PATH_DATASET)
        df_clean = clean_data(df)
        df_clean, cls.true_labels = extract_true_labels(df_clean)
        cls.df_clean = df_clean  # Guardem per tests

        # Entrenem model KMeans
        cls.clustering_model = clustering_kmeans(df_clean[["pujada_seg", "baixada_seg"]])

        # Guardem el model
        os.makedirs("model", exist_ok=True)
        with open("model/clustering_model.pkl", "wb") as f:
            pickle.dump(cls.clustering_model, f)

        cls.data_labels = cls.clustering_model.labels_

    def test_check_column(self):
        """Comprova que la columna 'pujada_seg' existeix"""
        self.assertIn("pujada_seg", self.df_clean.columns)

    def test_data_labels(self):
        """Comprova que els labels tenen la mateixa longitud que les dades"""
        self.assertEqual(len(self.data_labels), len(self.df_clean))

    def test_model_saved(self):
        """Comprova que el model clustering_model.pkl existeix"""
        check_file = os.path.isfile("model/clustering_model.pkl")
        self.assertTrue(check_file)


if __name__ == "__main__":
    unittest.main()
