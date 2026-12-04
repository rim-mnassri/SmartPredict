from collections import deque
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import kurtosis


def lire_vibration(chemin):
    contenu = loadmat(chemin, squeeze_me=True, struct_as_record=False)
    signal = contenu["Signal"]
    return signal.y_values.values, signal.x_values.increment


def caracteristiques_une_seconde(morceau):
    resultat = {}
    for voie in range(4):
        valeurs = morceau[:, voie]
        maximum_absolu = np.abs(valeurs).max()
        rms = np.sqrt((valeurs ** 2).mean())
        numero = str(voie + 1)
        resultat["ecart_type_v" + numero] = valeurs.std()
        resultat["facteur_crete_v" + numero] = maximum_absolu / rms
        resultat["kurtosis_v" + numero] = kurtosis(valeurs)
    return resultat


def spectre_une_seconde(valeurs, pas):
    fenetre_hann = np.hanning(len(valeurs))
    centre = valeurs - valeurs.mean()
    amplitude = 2 * np.abs(np.fft.rfft(centre * fenetre_hann)) / fenetre_hann.sum()
    frequences = np.fft.rfftfreq(len(valeurs), pas)
    return frequences, amplitude


def decrire_fichier(nom):
    parties = nom.replace(".mat", "").split("_")
    charge = int(parties[0].replace("Nm", ""))
    etat = parties[1]
    if etat == "Unbalalnce":
        etat = "Unbalance"
    if len(parties) > 2:
        gravite = parties[2]
    else:
        gravite = "aucune"
    return charge, etat, gravite


def amplitude_bande(frequences, amplitude, centre, largeur=2):
    proche = np.abs(frequences - centre) <= largeur
    return amplitude[proche].max()


def caracteristiques_completes(morceau, pas, f_rot=50.0):
    resultat = caracteristiques_une_seconde(morceau)
    for voie in range(4):
        frequences, amplitude = spectre_une_seconde(morceau[:, voie], pas)
        numero = str(voie + 1)
        resultat["amp_1x_v" + numero] = amplitude_bande(frequences, amplitude, f_rot)
        resultat["amp_2x_v" + numero] = amplitude_bande(frequences, amplitude, 2 * f_rot)
    return resultat


def juger_seconde(paquet, valeurs):
    ligne = pd.DataFrame([valeurs])
    score = paquet["modele"].decision_function(ligne[paquet["colonnes"]])[0]
    amplitude_1x = valeurs[paquet["regle_colonne"]]
    return {
        "score": float(score),
        "alerte_ia": bool(score < paquet["seuil"]),
        "amp_1x": float(amplitude_1x),
        "alerte_regle": bool(amplitude_1x > paquet["regle_seuil"]),
    }


class Surveillant:
    def __init__(self, paquet):
        self.paquet = paquet
        self.besoin, fenetre = paquet["persistance"]
        self.historique_ia = deque(maxlen=fenetre)
        self.historique_regle = deque(maxlen=fenetre)
        self.historique_probas = deque(maxlen=fenetre)

    def analyser(self, morceau, pas):
        valeurs = caracteristiques_completes(morceau, pas, self.paquet["f_rot"])
        jugement = juger_seconde(self.paquet, valeurs)
        self.historique_ia.append(jugement["alerte_ia"])
        self.historique_regle.append(jugement["alerte_regle"])
        confirme_ia = sum(self.historique_ia) >= self.besoin
        confirme_regle = sum(self.historique_regle) >= self.besoin

        if confirme_regle and confirme_ia:
            jugement["verdict"] = "ALERTE : anomalie + 1x élevé"
        elif confirme_regle:
            jugement["verdict"] = "ALERTE : déséquilibre probable"
        elif confirme_ia:
            jugement["verdict"] = "ALERTE : anomalie"
        else:
            jugement["verdict"] = "normal"

        jugement["diagnostic"] = ""
        if "classifieur" in self.paquet:
            ligne = pd.DataFrame([valeurs])[self.paquet["colonnes_classifieur"]]
            self.historique_probas.append(self.paquet["classifieur"].predict_proba(ligne)[0])
            if jugement["verdict"] != "normal":
                jugement["diagnostic"] = self.diagnostiquer()
        return valeurs, jugement

    def diagnostiquer(self):
        moyenne = np.mean(self.historique_probas, axis=0)
        classes = self.paquet["classifieur"].classes_
        noms = self.paquet["noms_defauts"]
        ordre = moyenne.argsort()[::-1]
        premiere = classes[ordre[0]]
        seconde = classes[ordre[1]]
        confiance = moyenne[ordre[0]]

        if confiance < self.paquet["seuil_confiance"]:
            return ("Diagnostic incertain : " + noms[premiere] + " (" + str(round(confiance * 100)) + " %) ou "
                    + noms[seconde] + " (" + str(round(moyenne[ordre[1]] * 100)) + " %)")
        if premiere == "Normal":
            return "Anomalie de type inconnu"
        return "Défaut probable : " + noms[premiere] + " (" + str(round(confiance * 100)) + " %)"


def lire_courant_temperature(chemin):
    from nptdms import TdmsFile
    with TdmsFile.open(chemin) as tdms:
        voies = tdms["Log"].channels()
        temperatures = [v[:] for v in voies if v.properties["DAC~Channel~Type"] == "Temperature"]
        courants = [v[:] for v in voies if v.properties["DAC~Channel~Type"] == "Current" and len(v) > 0]
        pas = voies[0].properties["wf_increment"]
    taille = round(1 / pas)
    phase_1 = courants[0]
    nombre = min(len(v) for v in temperatures + [phase_1]) // taille
    courant = np.array([np.std(phase_1[s * taille:(s + 1) * taille]) for s in range(nombre)])
    temperature = np.array([[t[s * taille:(s + 1) * taille].mean() for t in temperatures] for s in range(nombre)])
    return courant, temperature


def etat_domaine(paquet, courant):
    d = paquet["domaine"]
    if courant < d["courant_min"] - d["marge"] or courant > d["courant_max"] + d["marge"]:
        return False, None
    if courant < d["frontiere_0_2"]:
        return True, 0
    if courant < d["frontiere_2_4"]:
        return True, 2
    return True, 4


def alerte_temperature(paquet, historique_temperatures):
    t = paquet["temperature"]
    actuelle = max(historique_temperatures[-1])
    if actuelle > t["seuil_absolu"]:
        return "Température élevée : " + str(round(actuelle, 1)) + " °C"
    recentes = np.array([max(x) for x in historique_temperatures[-60:]])
    if len(recentes) >= 30:
        pente = np.polyfit(np.arange(len(recentes)), recentes, 1)[0] * 60
        if pente > t["seuil_pente_par_min"]:
            return "Échauffement rapide : +" + str(round(pente, 1)) + " °C/min"
    return ""