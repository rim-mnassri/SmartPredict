from scipy.io import loadmat

chemin = r"C:\SmartPredict\data\vibration\0Nm_Normal.mat"
contenu = loadmat(chemin)

for nom in contenu:
    print(nom)