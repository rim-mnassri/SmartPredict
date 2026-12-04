from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\0Nm_Normal.mat"
contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
signal = contenu["Signal"]

mesures = signal.y_values.values
pas = signal.x_values.increment

print("Forme :", mesures.shape)
print("Unité :", signal.y_values.quantity)
print("Temps entre deux mesures (s) :", pas)
print("Mesures par seconde (Hz) :", 1 / pas)
print("Durée (s) :", mesures.shape[0] * pas)

for i in range(4):
    colonne = mesures[:, i]
    print("Voie", i + 1, "- moyenne :", round(colonne.mean(), 4),
          "- min :", round(colonne.min(), 4),
          "- max :", round(colonne.max(), 4))