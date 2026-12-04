from nptdms import TdmsFile

chemin = r"C:\SmartPredict\data\current,temp\0Nm_Normal.tdms"

with TdmsFile.open(chemin) as fichier:
    for groupe in fichier.groups():
        print("Groupe :", groupe.name)
        for voie in groupe.channels():
            print("  Voie :", voie.name, "| nombre de valeurs :", len(voie))
            print("    Trois premières valeurs :", voie[:3])
            print("    Propriétés :", dict(voie.properties))