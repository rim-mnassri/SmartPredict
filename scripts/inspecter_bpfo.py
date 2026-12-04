from pathlib import Path
from nptdms import TdmsFile

racine = Path(r"C:\SmartPredict")
for nom in ["0Nm_BPFO_03.tdms", "0Nm_BPFI_03.tdms"]:
    print("=====", nom)
    with TdmsFile.open(racine / "data" / "current,temp" / nom) as tdms:
        for groupe in tdms.groups():
            print("Groupe :", groupe.name)
            for voie in groupe.channels():
                proprietes = voie.properties
                print("  ", voie.name, "| longueur :", len(voie),
                      "| type :", proprietes.get("DAC~Channel~Type"),
                      "| pas :", proprietes.get("wf_increment"))