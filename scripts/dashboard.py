import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
from outils import (lire_vibration, spectre_une_seconde, Surveillant,
                    lire_courant_temperature, etat_domaine, alerte_temperature)

racine = Path(r"C:\SmartPredict")
SEUIL_ELEVE = -0.10
FOND = "#111217"
PANNEAU = "#181b1f"
JAUNE, BLEU, ORANGE, VERT, ROUGE = "#F2CC0C", "#6ED0E0", "#EF843C", "#73BF69", "#F2495C"

st.set_page_config(page_title="SmartPredict", layout="wide")
st.markdown("""
<style>
.stApp {background-color: #111217; color: #d8d9da;}
[data-testid="stSidebar"] {background-color: #181b1f;}
.panneau-titre {text-align:center; font-size:30px; color:#ffffff; margin:4px 0 0 0;}
.bandeau {padding:12px; border-radius:6px; text-align:center; font-size:22px; font-weight:bold; color:#111217;}
.entete {display:flex; justify-content:space-between; background:#181b1f; padding:10px 16px;
         border-radius:6px; color:#d8d9da; font-size:18px; margin-bottom:8px;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def charger_modele():
    return joblib.load(racine / "modeles" / "smartpredict_v3.joblib")


@st.cache_data
def charger_fichier(nom):
    return lire_vibration(racine / "data" / "vibration" / nom)


@st.cache_data
def charger_courant_temperature(nom):
    chemin = racine / "data" / "current,temp" / nom.replace(".mat", ".tdms").replace("Unbalalnce", "Unbalance")
    if not chemin.exists():
        return None, None
    return lire_courant_temperature(chemin)


def jauge(valeur, maximum, titre, couleur):
    figure = go.Figure(go.Indicator(
        mode="gauge+number", value=valeur,
        number={"font": {"size": 56, "color": couleur}},
        title={"text": titre, "font": {"size": 24, "color": "#ffffff"}},
        gauge={"axis": {"range": [0, max(maximum, 1)], "visible": False},
               "bar": {"color": couleur, "thickness": 1.0},
               "bgcolor": "#2a2d33", "borderwidth": 0}))
    figure.update_layout(paper_bgcolor=PANNEAU, height=260, margin=dict(l=30, r=30, t=60, b=10))
    return figure


def courbe(x, series, titre, titre_y, seuils=None):
    figure = go.Figure()
    for nom, valeurs, couleur in series:
        figure.add_trace(go.Scatter(x=x, y=valeurs, mode="lines", name=nom, line=dict(color=couleur, width=1.5)))
    for nom, valeur, couleur in (seuils or []):
        figure.add_hline(y=valeur, line=dict(color=couleur, dash="dash", width=1),
                         annotation_text=nom, annotation_font_color=couleur)
    figure.update_layout(title=dict(text=titre, x=0.5, xanchor="center", xref="paper",
                                    font=dict(size=17, color="#ffffff")),
                         paper_bgcolor=PANNEAU, plot_bgcolor=PANNEAU, height=300,
                         font=dict(color="#d8d9da"), margin=dict(l=60, r=20, t=50, b=40),
                         xaxis=dict(gridcolor="#2a2d33", title=titre_y[0]),
                         yaxis=dict(gridcolor="#2a2d33", title=titre_y[1]),
                         legend=dict(orientation="h", y=-0.25), showlegend=len(series) > 1)
    return figure


def niveau(jugement):
    if jugement["verdict"] == "normal":
        return "normal"
    if jugement["score"] < SEUIL_ELEVE:
        return "eleve"
    return "faible"


paquet = charger_modele()
fichiers = sorted(f.name for f in (racine / "data" / "vibration").glob("*.mat"))

st.sidebar.title("SmartPredict")
st.sidebar.caption(paquet["nom"])
nom_fichier = st.sidebar.selectbox("Fichier à rejouer", fichiers,
                                   index=fichiers.index("2Nm_Normal.mat") if "2Nm_Normal.mat" in fichiers else 0)
pause = st.sidebar.slider("Pause entre deux secondes (s)", 0.0, 1.0, 0.2, 0.1)
simuler = st.sidebar.checkbox("Simuler une surcharge (courant + 0,5 A)")
demarrer = st.sidebar.button("Démarrer la surveillance", type="primary")
st.sidebar.markdown("---")
st.sidebar.write("Seuil d'alerte IA :", round(paquet["seuil"], 3))
st.sidebar.write("Seuil anomalie élevée :", SEUIL_ELEVE)
st.sidebar.write("Seuil de la règle 1x :", round(paquet["regle_seuil"], 4), "g")
st.sidebar.write("Domaine validé :", paquet["domaine_valide"])
st.sidebar.write("Courant appris :", round(paquet["domaine"]["courant_min"], 2), "à",
                 round(paquet["domaine"]["courant_max"], 2), "A")
st.sidebar.write("Alerte température :", paquet["temperature"]["seuil_absolu"], "°C ou",
                 paquet["temperature"]["seuil_pente_par_min"], "°C/min")
st.sidebar.caption("Cliquer sur n'importe quel bouton arrête la lecture en cours.")

zone = st.empty()
if not demarrer:
    zone.info("Choisis un fichier à gauche, puis clique sur « Démarrer la surveillance ».")
    st.stop()

mesures, pas = charger_fichier(nom_fichier)
courants, temperatures = charger_courant_temperature(nom_fichier)
if courants is not None and simuler:
    courants = courants + 0.5
historique_temperatures = []
taille = round(1 / pas)
nombre = mesures.shape[0] // taille
surveillant = Surveillant(paquet)
historique = []
journal = []
precedent = None
compteurs = {"normal": 0, "faible": 0, "eleve": 0}

for s in range(nombre):
    morceau = mesures[s * taille:(s + 1) * taille, :]
    valeurs, jugement = surveillant.analyser(morceau, pas)
    etat = niveau(jugement)
    compteurs[etat] += 1
    historique.append({"seconde": s, "score": jugement["score"], "amp_1x": jugement["amp_1x"],
                       "vib_A": valeurs["ecart_type_v1"], "vib_B": valeurs["ecart_type_v3"]})
    if (jugement["verdict"], jugement["diagnostic"]) != precedent:
        journal.append({"seconde": s, "verdict": jugement["verdict"], "diagnostic": jugement["diagnostic"]})
    precedent = (jugement["verdict"], jugement["diagnostic"])

    texte_domaine = "courant non disponible"
    texte_temperature = ""
    if courants is not None and s < len(courants):
        dans_domaine, charge = etat_domaine(paquet, courants[s])
        if dans_domaine:
            texte_domaine = "charge estimée ≈ " + str(charge) + " Nm (" + format(courants[s], ".2f") + " A)"
        else:
            texte_domaine = "HORS DOMAINE (" + format(courants[s], ".2f") + " A)"
            if jugement["diagnostic"]:
                jugement["diagnostic"] += " — hors domaine, diagnostic non fiable"
        historique_temperatures.append(list(temperatures[s]))
        texte_temperature = alerte_temperature(paquet, historique_temperatures)
        historique[-1]["courant"] = courants[s]
        historique[-1]["temp_1"] = temperatures[s][0]
        historique[-1]["temp_2"] = temperatures[s][-1]

    h = pd.DataFrame(historique)
    frequences, amplitude = spectre_une_seconde(morceau[:, 0], pas)
    visible = frequences <= 200
    couleur_bandeau = {"normal": VERT, "faible": BLEU, "eleve": ORANGE}[etat]
    texte_bandeau = jugement["verdict"].upper()
    if jugement["diagnostic"]:
        texte_bandeau += " — " + jugement["diagnostic"]

    with zone.container():
        st.markdown("<div class='entete'><span>⚙️ SmartPredict — Surveillance du moteur</span>"
                    "<span>" + texte_domaine + "</span>"
                    "<span>" + nom_fichier + " | seconde " + str(s + 1) + " / " + str(nombre) + "</span></div>",
                    unsafe_allow_html=True)
        st.markdown("<div style='background:#181b1f;border-radius:6px;padding-top:6px'>"
                    "<p class='panneau-titre'>État de l'équipement (secondes)</p></div>", unsafe_allow_html=True)
        j1, j2, j3 = st.columns(3)
        j1.plotly_chart(jauge(compteurs["normal"], s + 1, "Normal", JAUNE), key="j1_" + str(s))
        j2.plotly_chart(jauge(compteurs["faible"], s + 1, "Anomalie faible", BLEU), key="j2_" + str(s))
        j3.plotly_chart(jauge(compteurs["eleve"], s + 1, "Anomalie élevée", ORANGE), key="j3_" + str(s))

        st.markdown("<div class='bandeau' style='background:" + couleur_bandeau + "'>" + texte_bandeau + "</div>",
                    unsafe_allow_html=True)
        if texte_temperature:
            st.markdown("<div class='bandeau' style='background:" + ROUGE + ";margin-top:6px'>"
                        + texte_temperature + "</div>", unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        g1.plotly_chart(courbe(h["seconde"], [("palier A, x", h["vib_A"], VERT)],
                               "Vibration palier A (axe x)", ("Temps (s)", "Niveau efficace (g)")), key="g1_" + str(s))
        g2.plotly_chart(courbe(h["seconde"], [("palier B, x", h["vib_B"], VERT)],
                               "Vibration palier B (axe x)", ("Temps (s)", "Niveau efficace (g)")), key="g2_" + str(s))

        g3, g4 = st.columns(2)
        g3.plotly_chart(courbe(h["seconde"], [("score IA", h["score"], VERT)], "Score IA (bas = anormal)",
                               ("Temps (s)", "Score"),
                               [("seuil d'alerte", paquet["seuil"], JAUNE), ("anomalie élevée", SEUIL_ELEVE, ORANGE)]),
                        key="g3_" + str(s))
        g4.plotly_chart(courbe(h["seconde"], [("1x palier A", h["amp_1x"], VERT)], "Amplitude à 1x (50 Hz), palier A",
                               ("Temps (s)", "Amplitude (g)"), [("seuil règle 1x", paquet["regle_seuil"], JAUNE)]),
                        key="g4_" + str(s))

        if "courant" in h.columns:
            d = paquet["domaine"]
            c1, c2 = st.columns(2)
            c1.plotly_chart(courbe(h["seconde"], [("phase U", h["courant"], VERT)], "Courant moteur, phase U",
                                   ("Temps (s)", "Courant efficace (A)"),
                                   [("min appris", d["courant_min"], JAUNE), ("max appris", d["courant_max"], JAUNE)]),
                            key="c1_" + str(s))
            c2.plotly_chart(courbe(h["seconde"], [("thermocouple 1", h["temp_1"], VERT), ("thermocouple 2", h["temp_2"], BLEU)],
                                   "Températures des paliers", ("Temps (s)", "Température (°C)")),
                            key="c2_" + str(s))

        g5, g6 = st.columns(2)
        g5.plotly_chart(courbe(frequences[visible], [("spectre", amplitude[visible], VERT)],
                               "Spectre de la seconde en cours, palier A", ("Fréquence (Hz)", "Amplitude (g)")),
                        key="g5_" + str(s))
        g6.markdown("<p class='panneau-titre' style='font-size:20px'>Journal des changements d'état</p>",
                    unsafe_allow_html=True)
        g6.dataframe(pd.DataFrame(journal), hide_index=True, key="journal_" + str(s))

    time.sleep(pause)

st.success("Lecture terminée.")