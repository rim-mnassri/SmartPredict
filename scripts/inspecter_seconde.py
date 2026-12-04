import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\0Nm_Normal.mat"
contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
signal = contenu["Signal"]
mesures = signal.y_values.values
pas = signal.x_values.increment
taille = round(1 / pas)

seconde = 125
voie_1 = mesures[:, 0]

for s in range(seconde - 3, seconde + 4):
    morceau = voie_1[s * taille:(s + 1) * taille]
    maxi = np.abs(morceau).max()
    rms = np.sqrt((morceau ** 2).mean())
    print("Seconde", s, "| écart-type :", round(morceau.std(), 3),
          "| max abs :", round(maxi, 2), "| facteur de crête :", round(maxi / rms, 2))

morceau = voie_1[seconde * taille:(seconde + 1) * taille]
position = int(np.abs(morceau).argmax())
print("Pointe maximale à", round(position * pas, 4), "s dans cette seconde | valeur :", round(morceau[position], 2))

debut = max(position - 1000, 0)
fin = min(position + 1000, taille)

fig, axes = plt.subplots(2, 1, figsize=(10, 7))
axes[0].plot(np.arange(taille) * pas, morceau)
axes[0].set_title("0Nm_Normal - voie 1 - seconde 125 entière")
axes[0].set_ylabel("Accélération (g)")
axes[0].grid(True)
axes[1].plot(np.arange(debut, fin) * pas, morceau[debut:fin])
axes[1].set_title("Zoom autour de la pointe maximale")
axes[1].set_xlabel("Temps dans la seconde (s)")
axes[1].set_ylabel("Accélération (g)")
axes[1].grid(True)
plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\seconde125.png")
plt.show()