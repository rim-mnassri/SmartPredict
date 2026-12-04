from pathlib import Path
import pandas as pd

dossier = Path(r"C:\SmartPredict\data\vibration")

lignes = []
for fichier in sorted(dossier.glob("*.mat")):
    morceaux = fichier.stem.split("_")
    charge = int(morceaux[0].replace("Nm", ""))
    etat = morceaux[1]
    if etat == "Unbalalnce":
        etat = "Unbalance"
    if len(morceaux) > 2:
        gravite = morceaux[2]
    else:
        gravite = "aucune"
    lignes.append({"fichier": fichier.name, "charge_Nm": charge, "etat": etat, "gravite": gravite})

catalogue = pd.DataFrame(lignes)

print(catalogue.head(10))
print("Forme :", catalogue.shape)
print(catalogue["etat"].value_counts())
print(catalogue["charge_Nm"].value_counts())