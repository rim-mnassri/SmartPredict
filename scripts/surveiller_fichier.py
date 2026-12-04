import sys
from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import joblib
from outils import lire_vibration, caracteristiques_completes, juger_seconde

racine = Path(r"C:\SmartPredict")
nom_fichier = sys.argv[1] if len(sys.argv) > 1 else "2Nm_Unbalalnce_0583mg.mat"

paquet = joblib.load(racine / "modeles" / "smartpredict_v1.joblib")
besoin, fenetre = paquet["persistance"]

mesures, pas = lire_vibration(racine / "data" / "vibration" / nom_fichier)
taille = round(1 / pas)
nombre = mesures.shape[0] // taille
print("Surveillance de", nom_fichier, "|", nombre, "secondes |", paquet["nom"])
print()

historique_ia = deque(maxlen=fenetre)
historique_regle = deque(maxlen=fenetre)
lignes = []
verdict_precedent = None

for s in range(nombre):
    morceau = mesures[s * taille:(s + 1) * taille, :]
    valeurs = caracteristiques_completes(morceau, pas, paquet["f_rot"])
    jugement = juger_seconde(paquet, valeurs)

    historique_ia.append(jugement["alerte_ia"])
    historique_regle.append(jugement["alerte_regle"])
    confirme_ia = sum(historique_ia) >= besoin
    confirme_regle = sum(historique_regle) >= besoin

    if confirme_regle and confirme_ia:
        verdict = "ALERTE : anomalie + 1x élevé"
    elif confirme_regle:
        verdict = "ALERTE : déséquilibre probable"
    elif confirme_ia:
        verdict = "ALERTE : anomalie"
    else:
        verdict = "normal"

    if verdict != verdict_precedent or s % 10 == 0:
        print("Seconde", str(s).rjust(3), "| score :", format(jugement["score"], "+.3f"),
              "| 1x A_x :", format(jugement["amp_1x"], ".4f"), "g |", verdict)
    verdict_precedent = verdict
    lignes.append({"fenetre": s, "verdict": verdict, **valeurs})

journal = pd.DataFrame(lignes)
alertes = journal[journal["verdict"] != "normal"]
print()
print("Secondes en alerte :", len(alertes), "sur", nombre, "(" + str(round(len(alertes) / nombre * 100, 1)) + " %)")
if len(alertes) > 0:
    print("Première alerte à la seconde", int(alertes["fenetre"].iloc[0]))
print(journal["verdict"].value_counts().to_string())

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
reference = ancien.merge(fft.drop(columns=["charge_Nm", "etat", "gravite"]), on=["fichier", "fenetre"])
reference = reference[reference["fichier"] == nom_fichier].sort_values("fenetre")
if len(reference) == nombre:
    colonnes = [c for c in journal.columns if c not in ("fenetre", "verdict")]
    ecart = np.abs(journal[colonnes].values - reference[colonnes].values).max()
    print()
    print("Écart maximal avec les tableaux des Phases 3 et 5 :", ecart)