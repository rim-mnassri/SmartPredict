import numpy as np
import matplotlib.pyplot as plt
from nptdms import TdmsFile

chemin = r"C:\SmartPredict\data\current,temp\2Nm_Normal.tdms"

with TdmsFile.open(chemin) as tdms:
    voies = tdms["Log"].channels()
    temperatures = [v for v in voies if v.properties["DAC~Channel~Type"] == "Temperature"]
    courants = [v for v in voies if v.properties["DAC~Channel~Type"] == "Current"]
    print("Voies de température :", len(temperatures), "| voies de courant :", len(courants))

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    for voie in temperatures:
        valeurs = voie[:]
        pas = voie.properties["wf_increment"]
        saut = 2560
        temps = np.arange(0, len(valeurs), saut) * pas
        axes[0].plot(temps, valeurs[::saut], label=voie.name)
        print(voie.name, "| début :", round(valeurs[0], 2), "| fin :", round(valeurs[-1], 2),
              "| valeurs différentes parmi les 25 608 premières :", len(np.unique(valeurs[:25608])))

    axes[0].set_title("Température sur toute la durée du fichier")
    axes[0].set_xlabel("Temps (s)")
    axes[0].set_ylabel("Température (°C)")
    axes[0].legend()
    axes[0].grid(True)

    for voie in courants:
        pas = voie.properties["wf_increment"]
        nombre = round(0.1 / pas)
        extrait = voie[:nombre]
        temps = np.arange(nombre) * pas
        axes[1].plot(temps, extrait, label=voie.name)

    axes[1].set_title("Courant : zoom sur 0,1 seconde")
    axes[1].set_xlabel("Temps (s)")
    axes[1].set_ylabel("Courant (A)")
    axes[1].legend()
    axes[1].grid(True)

plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\courant_temperature.png")
plt.show()