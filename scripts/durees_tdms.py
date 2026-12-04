from pathlib import Path
from nptdms import TdmsFile

dossier = Path(r"C:\SmartPredict\data\current,temp")

for fichier in sorted(dossier.glob("*.tdms")):
    with TdmsFile.open(fichier) as tdms:
        voies = tdms["Log"].channels()
        nombre = len(voies[0])
        pas = voies[0].properties["wf_increment"]
        duree = nombre * pas
        print(fichier.name, "| voies :", len(voies), "| valeurs :", nombre, "| durée (s) :", round(duree, 1))