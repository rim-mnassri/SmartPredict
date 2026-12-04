import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.io import loadmat

dossier = Path(r"C:\SmartPredict\data\vibration")
noms = ["2Nm_Normal", "2Nm_BPFI_30"]
duree_zoom = 0.1

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)

for i, nom in enumerate(noms):
    contenu = loadmat(dossier / (nom + ".mat"), squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    mesures = signal.y_values.values
    pas = signal.x_values.increment

    nombre = round(duree_zoom / pas)
    extrait = mesures[:nombre, 0]
    temps = np.arange(nombre) * pas

    axes[i].plot(temps, extrait)
    axes[i].set_title(nom + " - voie 1")
    axes[i].set_ylabel("Accélération (g)")
    axes[i].grid(True)

    voie_complete = mesures[:, 0]
    print(nom, "| écart-type voie 1 :", round(voie_complete.std(), 4),
          "| valeur absolue maximale :", round(np.abs(voie_complete).max(), 2))

axes[1].set_xlabel("Temps (s)")
plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\comparaison_normal_defaut.png")
plt.show()