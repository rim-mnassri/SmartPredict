import numpy as np
import pandas as pd
from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\2Nm_Normal.mat"
contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
signal = contenu["Signal"]
mesures = signal.y_values.values
pas = signal.x_values.increment

taille = round(1 / pas)
nombre = mesures.shape[0] // taille
print("Taille d'une fenêtre :", taille, "| nombre de fenêtres :", nombre)

voie_1 = mesures[:nombre * taille, 0]
fenetres = voie_1.reshape(nombre, taille)
print("Forme du tableau de fenêtres :", fenetres.shape)

caracteristiques = pd.DataFrame({
    "ecart_type": fenetres.std(axis=1),
    "maximum_absolu": np.abs(fenetres).max(axis=1),
})

print(caracteristiques.head())
print(caracteristiques.describe())