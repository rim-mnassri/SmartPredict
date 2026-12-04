from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")

ancien = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fft = pd.read_csv(racine / "resultats" / "caracteristiques_fft.csv", dtype={"gravite": str})
colonnes_fft = [c for c in fft.columns if c.startswith("amp_")]
tout = ancien.merge(fft[["fichier", "fenetre"] + colonnes_fft], on=["fichier", "fenetre"], how="left")
temporelles = [c for c in ancien.columns if c.startswith(("ecart_type_", "facteur_crete_", "kurtosis_"))]
colonnes = temporelles + colonnes_fft

nombre_secondes = tout.groupby("fichier")["fenetre"].transform("max") + 1
debut = tout["fenetre"] < (nombre_secondes * 0.7).round()
decoupages = {"test 1 (fin de fichier)": (debut, ~debut)}
for charge in [0, 2, 4]:
    sans = tout["charge_Nm"] != charge
    decoupages["test 2 (" + str(charge) + " Nm jamais vue)"] = (sans, ~sans)

lignes = []
for nom, (apprendre, tester) in decoupages.items():
    modele = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)
    modele.fit(tout.loc[apprendre, colonnes], tout.loc[apprendre, "etat"])
    probas = modele.predict_proba(tout.loc[tester, colonnes])
    prediction = modele.classes_[probas.argmax(axis=1)]
    confiance = probas.max(axis=1)
    juste = prediction == tout.loc[tester, "etat"].values

    ligne = {"decoupage": nom, "secondes": len(juste), "erreurs": int((~juste).sum()),
             "confiance_mediane_si_juste": round(float(np.median(confiance[juste])), 2) if juste.any() else None,
             "confiance_mediane_si_faux": round(float(np.median(confiance[~juste])), 2) if (~juste).any() else None}
    for seuil in [0.6, 0.7, 0.8]:
        incertain = confiance < seuil
        etiquette = str(int(seuil * 100))
        ligne["erreurs_signalees_" + etiquette + "%"] = round(float(incertain[~juste].mean() * 100), 1) if (~juste).any() else None
        ligne["justes_perdus_" + etiquette + "%"] = round(float(incertain[juste].mean() * 100), 1)
    lignes.append(ligne)

tableau = pd.DataFrame(lignes).set_index("decoupage")
print("Confiance = part des 300 arbres qui votent pour la classe choisie")
print()
print(tableau[["secondes", "erreurs", "confiance_mediane_si_juste", "confiance_mediane_si_faux"]].to_string())
print()
print("« Diagnostic incertain » si la confiance est sous le seuil :")
print("erreurs_signalees = erreurs rattrapées (on préfère 100 %) | justes_perdus = bons diagnostics marqués incertains (on préfère 0 %)")
print(tableau[[c for c in tableau.columns if c.startswith(("erreurs_signalees", "justes_perdus"))]].to_string())