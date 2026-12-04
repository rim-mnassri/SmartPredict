import pandas as pd

tout = pd.read_csv(r"C:\SmartPredict\resultats\caracteristiques_vibration.csv", dtype={"gravite": str})

print("Forme du tableau :", tout.shape)
print(tout["etat"].value_counts())
print("Valeurs manquantes au total :", int(tout.isna().sum().sum()))
print(tout.head(3).to_string())