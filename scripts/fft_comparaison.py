from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from outils import lire_vibration, spectre_une_seconde

racine = Path(r"C:\SmartPredict")
fichiers = {"Sain": "2Nm_Normal.mat", "Déséquilibre 3318 mg": "2Nm_Unbalalnce_3318mg.mat"}
nombre_secondes = 20
frequence_max = 200

spectres = {}
for etiquette, nom in fichiers.items():
    mesures, pas = lire_vibration(racine / "data" / "vibration" / nom)
    taille = round(1 / pas)
    for voie in range(4):
        somme = 0
        for s in range(nombre_secondes):
            morceau = mesures[s * taille:(s + 1) * taille, voie]
            frequences, amplitude = spectre_une_seconde(morceau, pas)
            somme = somme + amplitude
        spectres[(etiquette, voie + 1)] = somme / nombre_secondes
print("Résolution :", frequences[1] - frequences[0], "Hz | fréquence maximale visible :", frequences[-1], "Hz")

zone = (frequences >= 20) & (frequences <= 100)
for etiquette in fichiers:
    pic = frequences[zone][spectres[(etiquette, 1)][zone].argmax()]
    print(etiquette, "| plus grand pic entre 20 et 100 Hz (voie 1) :", pic, "Hz")

f_rot = frequences[zone][spectres[("Déséquilibre 3318 mg", 1)][zone].argmax()]
print("Fréquence de rotation retenue :", f_rot, "Hz, soit", round(f_rot * 60), "tours par minute")
print()


def amplitude_autour(spectre, f):
    proche = np.abs(frequences - f) <= 1
    return spectre[proche].max()


lignes = []
for voie in range(1, 5):
    ligne = {"voie": voie}
    for multiple, nom_col in [(1, "1x"), (2, "2x")]:
        sain = amplitude_autour(spectres[("Sain", voie)], multiple * f_rot)
        des = amplitude_autour(spectres[("Déséquilibre 3318 mg", voie)], multiple * f_rot)
        ligne["sain_" + nom_col] = sain
        ligne["deseq_" + nom_col] = des
        ligne["rapport_" + nom_col] = des / sain
    lignes.append(ligne)
print("Amplitude (g) à 1x et 2x la fréquence de rotation, et rapport déséquilibre / sain :")
print(pd.DataFrame(lignes).round(4).to_string(index=False))

visible = frequences <= frequence_max
fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
for i in range(4):
    for etiquette in fichiers:
        axes[i].plot(frequences[visible], spectres[(etiquette, i + 1)][visible], label=etiquette)
    axes[i].axvline(f_rot, linestyle=":", color="gray")
    axes[i].axvline(2 * f_rot, linestyle=":", color="gray")
    axes[i].set_title("Voie " + str(i + 1))
    axes[i].set_ylabel("Amplitude (g)")
    axes[i].grid(True)
axes[0].legend()
axes[3].set_xlabel("Fréquence (Hz) - pointillés : 1x et 2x la rotation")
plt.suptitle("Spectre moyen sur " + str(nombre_secondes) + " secondes, 2 Nm")
plt.tight_layout()
plt.savefig(racine / "graphiques" / "fft_sain_desequilibre.png")
plt.show()