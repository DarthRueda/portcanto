Aquest projecte té com a objectiu analitzar i agrupar ciclistes segons el seu temps de pujada i baixada al Port del Cantó utilitzant tècniques de Machine Learning (KMeans).


## Objectius del projecte

1. Analitzar les dades de ciclistes i netejar columnes innecessàries.

2. Aplicar clustering amb KMeans per agrupar els ciclistes en 4 tipus:

    - BEBB (bons pujadors i bons baixadors)

    - BEMB (bons pujadors i mals baixadors)

    - MEBB (mals pujadors i bons baixadors)

    - MEMB (mals pujadors i mals baixadors)

3. Visualitzar els clústers amb pairplot i gràfics de dispersió.

4. Generar informes TXT amb els ciclistes classificats per tipus.

5. Classificar nous ciclistes utilitzant el model entrenat.

6. Experimentar amb diferents valors de K amb MLflow i analitzar les mètriques homogeneity, completeness i v-measure.

7. Garantir la qualitat del codi amb tests unitaris i documentació amb docstrings.

## Instalar requirments.txt
```bash
pip install -r requirements.txt
```
## Generació del dataset sintètic
```bash
python generardataset.py
```
## Clustering i visualització
```bash
python clustersciclistes.py
```
## Tests unitaris
```bash
python -m unittest tests/testportcanto.py
```
## Experiments amb MLflow
```bash
python mlflowtracking-K.py
```