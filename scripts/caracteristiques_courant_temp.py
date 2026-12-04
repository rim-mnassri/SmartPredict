from pathlib import Path
import numpy as np
import pandas as pd
from nptdms import TdmsFile
from outils import decrire_fichier

pd.set_option("display.width", 220)
racine = Path(r"C:\SmartPredict")
dossier = racine / "data" / "current,temp"

lignes = []
for fichier in sorted(dossier.glob("*.tdms")):
    charge, etat, gravite = decrire_fichier(fichier.stem)
    with TdmsFile.open(fichier) as tdms:
        voies = tdms["Log"].channels()
        temperatures = [v[:] for v in voies if v.properties["DAC~Channel~Type"] == "Temperature"]
        courants = [v[:] if len(v) > 0 else None
                    for v in voies if v.properties["DAC~Channel~Type"] == "Current"]
        pas = voies[0].properties["wf_increment"]
    taille = round(1 / pas)
    pleines = [v for v in temperatures + courants if v is not None]
    nombre = min(len(v) for v in pleines) // taille
    vides = sum(1 for v in courants if v is None)
    print(fichier.name, "|", nombre, "secondes",
          "| ATTENTION : " + str(vides) + " phase(s) de courant vide(s)" if vides else "")

    for s in range(nombre):
        ligne = {"fichier": fichier.stem.replace("2Nm_Unbalance", "2Nm_Unbalalnce") + ".mat",
                 "charge_Nm": charge, "etat": etat, "gravite": gravite, "fenetre": s}
        valeurs_rms = []
        for i, courant in enumerate(courants):
            if courant is None:
                ligne["courant_rms_" + str(i + 1)] = np.nan
                continue
            rms = float(np.std(courant[s * taille:(s + 1) * taille]))
            ligne["courant_rms_" + str(i + 1)] = rms
            valeurs_rms.append(rms)
        ligne["courant_rms_moyen"] = float(np.mean(valeurs_rms)) if vides == 0 else np.nan
        for i, temperature in enumerate(temperatures):
            ligne["temperature_" + str(i + 1)] = float(temperature[s * taille:(s + 1) * taille].mean())
        lignes.append(ligne)

tableau = pd.DataFrame(lignes)
tableau.to_csv(racine / "resultats" / "caracteristiques_courant_temp.csv", index=False)
print()
print("Forme du tableau :", tableau.shape)

vibration = pd.read_csv(racine / "resultats" / "caracteristiques_avec_ensemble.csv", dtype={"gravite": str})
fusion = vibration[["fichier", "fenetre"]].merge(tableau[["fichier", "fenetre"]], on=["fichier", "fenetre"],
                                                 how="outer", indicator=True)
print("Secondes présentes dans les deux tableaux :", int((fusion["_merge"] == "both").sum()))
print("Secondes seulement en vibration :", int((fusion["_merge"] == "left_only").sum()),
      "| seulement en courant/température :", int((fusion["_merge"] == "right_only").sum()))
print()

complet = tableau.dropna(subset=["courant_rms_moyen"])
rapport = complet["courant_rms_1"] / complet["courant_rms_moyen"]
print("Phase 1 comparée à la moyenne des 3 phases (fichiers complets) : rapport de",
      round(float(rapport.min()), 3), "à", round(float(rapport.max()), 3))
print()
print("Courant efficace de la phase 1 (A), médiane par état et par charge :")
print(tableau.pivot_table(index="etat", columns="charge_Nm", values="courant_rms_1", aggfunc="median").round(3).to_string())
print()
print("Plage du courant de la phase 1 par charge, tous états confondus (A) :")
print(tableau.groupby("charge_Nm")["courant_rms_1"].agg(["min", "median", "max"]).round(3).to_string())
print()
print("Température médiane (°C) par état et par charge, thermocouple 1 :")
print(tableau.pivot_table(index="etat", columns="charge_Nm", values="temperature_1", aggfunc="median").round(2).to_string())