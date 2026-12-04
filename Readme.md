SmartPredict — Surveillance intelligente d'une machine tournante par IA

AI-based condition monitoring of a rotating machine: anomaly detection and fault diagnosis from vibration signals.

Projet semestriel — École Nationale d'Ingénieurs de Sousse (ENISo), filière Informatique appliquée, 2026/2027. Réalisé par Rim Mnassri, encadré par Mme Rim Ayari.

Objectif

Juger l'état d'une machine seconde par seconde à partir de ses vibrations :

Détecter une anomalie, sans avoir besoin d'exemples de pannes ;
Nommer le défaut : roulement (bague intérieure ou extérieure), désalignement, déséquilibre ;
Afficher l'état sur un tableau de bord lisible par un technicien ;
Signaler ses propres limites quand la machine sort des conditions apprises.
Fonctionnement
Étape	Méthode
Découpage	Fenêtres de 1 s (25 600 points) sur 4 accéléromètres
Caractéristiques	Écart-type, facteur de crête, kurtosis ; FFT (fenêtre de Hann) : amplitudes à 1x et 2x
Détection	Isolation Forest (300 arbres) entraîné sur le sain + règle physique sur l'amplitude 1x
Confirmation	Alerte si 3 des 5 dernières secondes sont anormales
Diagnostic	Random Forest (300 arbres), probabilités moyennées sur 5 s, seuil de confiance 0,8
Contrôle du domaine	Le courant moteur vérifie que la charge reste dans la plage apprise
Tableau de bord	Streamlit + Plotly
Résultats

Sur la partie test du dataset KAIST (fin de chaque enregistrement, jamais vue à l'entraînement) :

100 % des défauts détectés et correctement nommés ;
0 fausse alerte sur 162 secondes saines (taux réel estimé < 1,9 % par la règle de trois).
Limites
Machine à vitesse constante (3 010 tr/min) uniquement ;
Charge comprise entre 0 et 4 Nm : hors de cette plage, le diagnostic n'est pas fiable ;
Testé sur des enregistrements, pas encore sur une machine réelle.
Installation
bash
pip install -r requirements.txt
Données

Les données ne sont pas incluses (trop volumineuses). Elles proviennent du dataset public KAIST :

W. Jung et al., Vibration, acoustic, temperature, and motor current dataset of rotating machine under varying operating conditions for fault diagnosis, Data in Brief 48 (2023) 109049. Licence CC BY 4.0. Téléchargement : https://data.mendeley.com/datasets/ztmf3m7h5x

Placer les fichiers téléchargés dans le dossier de données attendu par les scripts.

Lancer le tableau de bord
bash
streamlit run scripts/dashboard.py
Technologies

Python · NumPy · pandas · SciPy · scikit-learn · Plotly · Streamlit · npTDMS