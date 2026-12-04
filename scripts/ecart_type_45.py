from pathlib import Path
import pandas as pd
from scipy.io import loadmat

dossier = Path(r"C:\SmartPredict\data\vibration")

lignes = []
for fichier in sorted(dossier.glob("*.mat")):
    print("Lecture de", fichier.name)
    morceaux = fichier.stem.split("_")
    charge = int(morceaux[0].replace("Nm", ""))
    etat = morceaux[1]
    if etat == "Unbalalnce":
        etat = "Unbalance"
    if len(morceaux) > 2:
        gravite = morceaux[2]
    else:
        gravite = "aucune"

    contenu = loadmat(fichier, squeeze_me=True, struct_as_record=False)
    mesures = contenu["Signal"].y_values.values
    ecart_type = float(mesures[:, 0].std())

    lignes.append({"fichier": fichier.name, "charge_Nm": charge, "etat": etat,
                   "gravite": gravite, "ecart_type_voie1": round(ecart_type, 3)})

catalogue = pd.DataFrame(lignes)
catalogue.to_csv(r"C:\SmartPredict\resultats\ecart_type_voie1.csv", index=False)

tri = catalogue.sort_values(["etat", "gravite", "charge_Nm"])
print(tri.to_string(index=False))