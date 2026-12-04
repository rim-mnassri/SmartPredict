from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\0Nm_Normal.mat"
contenu = loadmat(chemin)
signal = contenu["Signal"]

print("Type :", type(signal))
print("Type des valeurs :", signal.dtype)
print("Forme :", signal.shape)
print("Trois premières lignes :")
print(signal[:3])