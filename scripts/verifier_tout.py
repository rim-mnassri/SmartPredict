from pathlib import Path
import pandas as pd
import joblib
from outils import lire_vibration, decrire_fichier, Surveillant

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")
paquet = joblib.load(racine / "modeles" / "smartpredict_v2.joblib")
noms = paquet["noms_defauts"]

lignes = []
for fichier in sorted((racine / "data" / "vibration").glob("*.mat")):
    charge, etat, gravite = decrire_fichier(fichier.name)
    mesures, pas = lire_vibration(fichier)
    taille = round(1 / pas)
    nombre = mesures.shape[0] // taille
    debut_test = round(nombre * 0.7)
    surveillant = Surveillant(paquet)
    alertes = justes = incertains = inconnus = 0
    for s in range(nombre):
        valeurs, jugement = surveillant.analyser(mesures[s * taille:(s + 1) * taille, :], pas)
        if s < debut_test:
            continue
        diagnostic = jugement["diagnostic"]
        if jugement["verdict"] != "normal":
            alertes += 1
        if diagnostic.startswith("Défaut probable : " + noms[etat]):
            justes += 1
        elif diagnostic.startswith("Diagnostic incertain"):
            incertains += 1
        elif diagnostic == "Anomalie de type inconnu":
            inconnus += 1
    secondes = nombre - debut_test
    lignes.append({"fichier": fichier.name, "charge_Nm": charge, "etat": etat, "secondes_test": secondes,
                   "alertes_%": round(alertes / secondes * 100, 1),
                   "bon_diagnostic_%": round(justes / secondes * 100, 1) if etat != "Normal" else None,
                   "incertain": incertains, "type_inconnu": inconnus})
    print("Fait :", fichier.name)

tableau = pd.DataFrame(lignes)
tableau.to_csv(racine / "resultats" / "validation_cascade.csv", index=False)
print()
print(tableau.to_string(index=False))
print()
print("Résumé par état (secondes de test seulement) :")
resume = tableau.groupby("etat").agg(fichiers=("fichier", "count"), secondes=("secondes_test", "sum"),
                                     alertes_moy_pct=("alertes_%", "mean"),
                                     bon_diag_moy_pct=("bon_diagnostic_%", "mean"),
                                     incertain=("incertain", "sum"), type_inconnu=("type_inconnu", "sum")).round(1)
print(resume.to_string())