from pathlib import Path
from scipy.io import loadmat

dossier = Path(r"C:\SmartPredict\data\vibration")

for fichier in sorted(dossier.glob("*.mat")):
    contenu = loadmat(fichier, squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    mesures = signal.y_values.values
    pas = signal.x_values.increment
    duree = mesures.shape[0] * pas
    print(fichier.name, "| forme :", mesures.shape, "| durée (s) :", round(duree, 1))