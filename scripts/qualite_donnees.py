import pandas as pd
from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\2Nm_Normal.mat"
contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
mesures = contenu["Signal"].y_values.values

donnees = pd.DataFrame(mesures, columns=["voie_1", "voie_2", "voie_3", "voie_4"])

print(donnees.head())
print("Forme :", donnees.shape)
print("Valeurs manquantes par voie :")
print(donnees.isna().sum())
print("Lignes en double :", donnees.duplicated().sum())