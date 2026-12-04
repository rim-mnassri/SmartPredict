import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\2Nm_Normal.mat"
contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
signal = contenu["Signal"]
mesures = signal.y_values.values
pas = signal.x_values.increment

duree_zoom = 0.1
nombre = round(duree_zoom / pas)
voie_1 = mesures[:nombre, 0]
temps = np.arange(nombre) * pas

plt.figure(figsize=(10, 4))
plt.plot(temps, voie_1)
plt.xlabel("Temps (s)")
plt.ylabel("Accélération (g)")
plt.title("2Nm_Normal - voie 1 - zoom sur 0,1 seconde")
plt.grid(True)
plt.tight_layout()
plt.savefig(r"C:\SmartPredict\graphiques\vibration_normal_zoom.png")
plt.show()