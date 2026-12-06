import streamlit as st  # Importe Streamlit pour créer l'interface graphique web interactive
import numpy as np  # Importe NumPy pour les calculs vectorisés et matriciels
import pandas as pd  # Importe Pandas pour la gestion des tableaux et l'export CSV
import yfinance as yf  # Importe yfinance pour récupérer les cours boursiers réels
import plotly.graph_objects as go  # Importe Plotly pour des graphiques interactifs modernes
from scipy.stats import norm, qmc  # Importe la loi normale et le générateur Quasi-MC de Sobol
from scipy.interpolate import CubicSpline  # Importe l'interpolation par splines cubiques C2

# ==========================================================
# CONFIGURATION DE LA PAGE ET DESIGN CSS (PALETTE ENSA)
# ==========================================================

st.set_page_config(page_title="Monte Carlo Lab - ENSA FID2", page_icon="📈", layout="wide")  # Configure la page web

CSS_STYLE = (  # Définit la feuille de style CSS personnalisée avec un fond doux reposant
    "<style>"  # Ouvre la balise CSS injectée dans Streamlit
    ".stApp {background: linear-gradient(180deg, #EEF3F8 0%, #E3ECF5 100%);}"  # Applique un fond bleu-gris doux à toute la page
    "[data-testid='stHeader'] {background-color: rgba(238, 243, 248, 0.9);}"  # Harmonise la barre supérieure avec le nouveau fond
    "[data-testid='stSidebar'] {background-color: #DFE7F1; border-right: 1px solid #C8D6E5;}"  # Donne un ton légèrement plus soutenu au panneau latéral
    ".hero-banner {background: linear-gradient(135deg, #003366 0%, #005599 100%); padding: 1.6rem 2rem; border-radius: 14px; color: white; margin-bottom: 1.4rem; box-shadow: 0 4px 14px rgba(0,51,102,0.18);}"  # Style de la bannière principale
    ".hero-title {font-size: 1.9rem; font-weight: 700; margin: 0; letter-spacing: 0.3px;}"  # Style du titre principal
    ".hero-sub {font-size: 0.98rem; opacity: 0.92; margin-top: 0.35rem;}"  # Style du sous-titre académique
    "div[data-testid='stMetric'] {background-color: #FFFFFF; border-left: 5px solid #003366; padding: 14px 16px; border-radius: 10px; box-shadow: 0 3px 10px rgba(0,51,102,0.08);}"  # Fait ressortir les cartes KPI en blanc sur le fond doux
    "div.stButton > button {background-color: #003366; color: white; border-radius: 8px; border: none; padding: 0.55rem 1.2rem; font-weight: 600; transition: 0.2s;}"  # Style des boutons d'action
    "div.stButton > button:hover {background-color: #990000; color: white;}"  # Couleur rouge ENSA au survol des boutons
    ".info-card {background-color: #FFFFFF; border-radius: 10px; padding: 1rem 1.2rem; border: 1px solid #CBD5E1; margin-bottom: 1rem;}"  # Style des encadrés pédagogiques
    "</style>"  # Ferme la balise CSS
)  # Clôture la définition du style CSS
st.markdown(CSS_STYLE, unsafe_allow_html=True)  # Applique le thème CSS personnalisé à l'interface

# ==========================================================
# FONCTIONS DE DONNÉES (AVEC CACHE POUR LA RAPIDITÉ)
# ==========================================================

@st.cache_data(ttl=3600)  # Met en cache les cours téléchargés pendant 1 heure pour fluidifier l'interface
def charger_action_unique(ticker, periode="1y"):  # Télécharge et nettoie l'historique d'une seule action
    brut = yf.download(ticker, period=periode, progress=False, auto_adjust=True)  # Récupère les données Yahoo Finance
    if brut.empty:  # Vérifie si la réponse de l'API est vide
        return pd.Series(dtype=float)  # Retourne une série vide si le symbole est invalide
    close_col = brut["Close"]  # Extrait la colonne des prix de clôture ajustés
    if isinstance(close_col, pd.DataFrame):  # Gère le format MultiIndex des versions récentes de yfinance
        close_col = close_col.iloc[:, 0]  # Sélectionne la première colonne comme série unidimensionnelle
    return close_col.interpolate(method="linear").dropna()  # Interpole les jours manquants et supprime les NaN

@st.cache_data(ttl=3600)  # Met en cache les cours du portefeuille pour éviter les téléchargements répétés
def charger_portefeuille(tickers_tuple, periode="2y"):  # Télécharge les historiques de plusieurs actions
    tickers_list = list(tickers_tuple)  # Convertit le tuple en liste pour yfinance
    brut = yf.download(tickers_list, period=periode, progress=False, auto_adjust=True)["Close"]  # Télécharge les clôtures
    if isinstance(brut, pd.Series):  # Vérifie le cas dégénéré d'un seul titre retourné
        brut = brut.to_frame(name=tickers_list[0])  # Convertit en DataFrame nommé
    data = brut[tickers_list].interpolate(method="linear").dropna()  # Aligne l'ordre des titres et interpole les trous
    return data  # Retourne le tableau propre des cours historiques

# ==========================================================
# MOTEUR MATHÉMATIQUE (GÉNÉRATEURS, PROJECTION, SOBOL, VAR)
# ==========================================================

def simuler_exponentielle_inversion(lam, n_samples, rng):  # Simule une loi exponentielle par transformée inverse
    U = rng.uniform(1e-10, 1.0, n_samples)  # Tire n_samples uniformes sur ]0, 1] sans la valeur 0
    X = -(1.0 / lam) * np.log(U)  # Applique l'inverse analytique F^-1(U) = -ln(U) / lambda
    return X  # Retourne l'échantillon suivant la loi exponentielle E(lambda)

def simuler_beta_rejet(n_samples, rng):  # Simule une loi Beta(2,2) sur [0,1] par acceptation-rejet de von Neumann
    acceptes = []  # Initialise la liste des échantillons acceptés
    total_essais = 0  # Initialise le compteur total de propositions pour mesurer le taux d'acceptation
    c = 1.5  # Fixe la constante de domination c = max f(x) = 1.5 avec enveloppe uniforme g(x) = 1
    while len(acceptes) < n_samples:  # Répète le tirage tant que la taille voulue n'est pas atteinte
        lot = max(n_samples - len(acceptes), 500) * 2  # Calcule une taille de lot vectorisée pour accélérer le rejet
        Y = rng.uniform(0.0, 1.0, lot)  # Génère les propositions Y selon la loi instrumentale uniforme g
        U = rng.uniform(0.0, 1.0, lot)  # Génère les seuils d'acceptation indépendants U ~ U(0,1)
        f_Y = 6.0 * Y * (1.0 - Y)  # Évalue la densité cible Beta(2,2) : f(y) = 6y(1-y)
        masque = U <= (f_Y / c)  # Vérifie la condition d'acceptation U <= f(Y) / (c * g(Y))
        acceptes.extend(Y[masque].tolist())  # Ajoute toutes les valeurs acceptées du lot
        total_essais += lot  # Incrémente le compteur d'essais réalisés
    echantillon = np.array(acceptes[:n_samples])  # Tronque exactement au nombre n_samples demandé
    taux_acceptation = len(acceptes) / total_essais  # Calcule le taux d'acceptation empirique (proche de 1/c = 66.7%)
    return echantillon, taux_acceptation  # Retourne l'échantillon simulé et son taux d'acceptation

def box_muller(n_samples, rng):  # Génère deux vecteurs gaussiens N(0,1) indépendants par Box-Muller
    U1 = rng.uniform(1e-10, 1.0, n_samples)  # Tire le premier vecteur uniforme sur ]0, 1]
    U2 = rng.uniform(0.0, 1.0, n_samples)  # Tire le second vecteur uniforme indépendant
    R = np.sqrt(-2.0 * np.log(U1))  # Calcule le rayon polaire R = sqrt(-2 ln(U1))
    Theta = 2.0 * np.pi * U2  # Calcule l'angle polaire uniforme sur [0, 2*pi]
    Z1 = R * np.cos(Theta)  # Projette sur l'axe des abscisses pour obtenir Z1 ~ N(0,1)
    Z2 = R * np.sin(Theta)  # Projette sur l'axe des ordonnées pour obtenir Z2 ~ N(0,1)
    return Z1, Z2  # Retourne le couple de variables normales centrées réduites

def simuler_mbg(S0, mu, sigma, T, n_steps, n_paths, rng):  # Simule un Mouvement Brownien Géométrique
    dt = T / n_steps  # Calcule le pas de temps élémentaire dt
    temps = np.linspace(0.0, T, n_steps + 1)  # Crée la grille temporelle de 0 à T
    trajectoires = np.zeros((n_paths, n_steps + 1))  # Alloue la matrice des trajectoires simulées
    trajectoires[:, 0] = S0  # Initialise chaque trajectoire au cours initial S0
    Z, _ = box_muller(n_paths * n_steps, rng)  # Génère tous les chocs aléatoires par Box-Muller
    Z = Z.reshape(n_paths, n_steps)  # Redimensionne les chocs sous forme matricielle
    facteurs = np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z)  # Applique la solution exacte d'Itô
    trajectoires[:, 1:] = S0 * np.cumprod(facteurs, axis=1)  # Cumule les rendements multiplicatifs dans le temps
    return temps, trajectoires  # Retourne l'axe temporel et les trajectoires simulées

def black_scholes_prix(S, K, T, r, sigma, type_opt="Call"):  # Calcule le prix exact Black-Scholes (Call ou Put)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))  # Calcule le paramètre d1
    d2 = d1 - sigma * np.sqrt(T)  # Calcule le paramètre d2
    if type_opt == "Call":  # Vérifie s'il s'agit d'une option d'achat
        return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))  # Retourne le prix exact du Call
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1))  # Retourne le prix exact du Put

def payoff_option(ST, K, type_opt="Call"):  # Calcule le flux terminal f(ST) d'un Call ou d'un Put européen
    if type_opt == "Call":  # Teste le type d'option choisi par l'utilisateur
        return np.maximum(ST - K, 0.0)  # Payoff du Call : max(ST - K, 0)
    return np.maximum(K - ST, 0.0)  # Payoff du Put : max(K - ST, 0)

def comparer_convergences(S0, K, T, r, sigma, type_opt, m_pow, rng):  # Compare MC, Antithétique et Sobol (N = 2^m)
    N = 2 ** m_pow  # Calcule la taille d'échantillon en puissance de 2 (optimale pour Sobol)
    Z_mc, _ = box_muller(N, rng)  # Tire N variables normales pour Monte Carlo classique
    ST_mc = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z_mc)  # Simule ST classique
    pay_mc = np.exp(-r * T) * payoff_option(ST_mc, K, type_opt)  # Calcule les payoffs actualisés
    prix_mc = float(np.mean(pay_mc))  # Estime le prix par moyenne empirique
    err_mc = float(1.96 * np.std(pay_mc) / np.sqrt(N))  # Calcule la demi-largeur de l'IC à 95%
    Z_half, _ = box_muller(N // 2, rng)  # Tire N/2 variables pour les trajectoires antithétiques
    ST_p = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z_half)  # Trajectoires positives (+Z)
    ST_m = S0 * np.exp((r - 0.5 * sigma**2) * T - sigma * np.sqrt(T) * Z_half)  # Trajectoires antithétiques (-Z)
    pay_anti = 0.5 * np.exp(-r * T) * (payoff_option(ST_p, K, type_opt) + payoff_option(ST_m, K, type_opt))  # Moyenne
    prix_anti = float(np.mean(pay_anti))  # Estime le prix avec réduction de variance
    err_anti = float(1.96 * np.std(pay_anti) / np.sqrt(N // 2))  # Calcule l'IC antithétique à 95%
    sobol = qmc.Sobol(d=1, scramble=True, seed=int(rng.integers(0, 10000)))  # Initialise la suite de Sobol
    U_sobol = np.clip(sobol.random_base2(m=m_pow).flatten(), 1e-10, 1.0 - 1e-10)  # Génère 2^m points équilibrés
    Z_sobol = norm.ppf(U_sobol)  # Convertit la suite quasi-aléatoire en loi normale par inversion
    ST_sobol = S0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z_sobol)  # Simule ST par Sobol
    prix_sobol = float(np.mean(np.exp(-r * T) * payoff_option(ST_sobol, K, type_opt)))  # Estime le prix QMC
    prix_bs = black_scholes_prix(S0, K, T, r, sigma, type_opt)  # Calcule la valeur exacte Black-Scholes
    return prix_bs, prix_mc, err_mc, prix_anti, err_anti, prix_sobol  # Retourne les résultats comparatifs

def courbe_convergence_loglog(S0, K, T, r, sigma, type_opt, rng):  # Calcule les erreurs absolues selon N
    puissances = list(range(7, 15))  # Parcourt N de 2^7 = 128 jusqu'à 2^14 = 16384
    n_vals = [2 ** m for m in puissances]  # Construit la liste des tailles d'échantillons N
    e_mc, e_anti, e_sobol = [], [], []  # Initialise les trois courbes d'erreurs absolues
    for m in puissances:  # Évalue la précision pour chaque taille d'échantillon
        bs, mc, _, anti, _, sobol = comparer_convergences(S0, K, T, r, sigma, type_opt, m, rng)  # Lance les 3 méthodes
        e_mc.append(abs(mc - bs) + 1e-8)  # Stocke l'erreur Monte Carlo classique
        e_anti.append(abs(anti - bs) + 1e-8)  # Stocke l'erreur par variables antithétiques
        e_sobol.append(abs(sobol - bs) + 1e-8)  # Stocke l'erreur Quasi-Monte Carlo Sobol
    return n_vals, e_mc, e_anti, e_sobol  # Retourne les coordonnées de la courbe log-log

def esperance_conditionnelle_projection(S0, K, t, T, r, sigma, type_opt, rng, N=40000, degre=3):  # Projette Ct dans L2
    Z1, Z2 = box_muller(N, rng)  # Génère deux vecteurs gaussiens indépendants pour [0, t] et [t, T]
    St = S0 * np.exp((r - 0.5 * sigma**2) * t + sigma * np.sqrt(t) * Z1)  # Simule le cours St à la date t
    dt = T - t  # Calcule l'échéance résiduelle entre t et T
    ST = St * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z2)  # Simule ST conditionnellement à St
    Y = np.exp(-r * dt) * payoff_option(ST, K, type_opt)  # Calcule les payoffs actualisés à la date t
    A = np.vander(St, N=degre + 1, increasing=True)  # Construit la matrice de base polynomiale [1, St, St^2, ...]
    beta, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)  # Calcule la projection orthogonale L2 par moindres carrés
    grille_S = np.linspace(np.percentile(St, 5), np.percentile(St, 95), 25)  # Définit 25 nœuds d'évaluation
    A_grille = np.vander(grille_S, N=degre + 1, increasing=True)  # Évalue la base sur la grille de prix
    valeurs_Ct = np.maximum(A_grille @ beta, 0.0)  # Calcule l'espérance conditionnelle projetée sur chaque nœud
    spline_Ct = CubicSpline(grille_S, valeurs_Ct)  # Construit l'interpolation par spline cubique C2
    return beta, grille_S, valeurs_Ct, spline_Ct  # Retourne les coefficients, nœuds et spline d'interpolation

def monte_carlo_var_es(data, weights, capital, horizon, alpha_var, alpha_es, N, rng):  # Calcule VaR et ES via Cholesky
    returns = np.log(data / data.shift(1)).dropna()  # Calcule les rendements logarithmiques journaliers
    mu_h = returns.mean().values * horizon  # Met à l'échelle le vecteur moyen sur l'horizon choisi (ex: 1 ou 10 jours)
    cov_h = returns.cov().values * horizon  # Met à l'échelle la matrice de covariance sur l'horizon réglementaire
    L = np.linalg.cholesky(cov_h + 1e-12 * np.eye(len(weights)))  # Factorise Sigma = L L^T avec stabilité numérique
    Z = rng.normal(size=(N, len(weights)))  # Génère N vecteurs gaussiens indépendants
    sim_returns = mu_h + Z @ L.T  # Applique la transformation de Cholesky pour restaurer les corrélations
    port_returns = np.sum(sim_returns * weights, axis=1)  # Calcule le rendement simulé du portefeuille pondéré
    pnl_simules = capital * port_returns  # Exprime chaque scénario en gain ou perte monétaire (P&L)
    pnl_tries = np.sort(pnl_simules)  # Trie les scénarios de la pire perte au meilleur profit
    var_index = max(1, int(alpha_var * N))  # Détermine l'indice du quantile VaR
    es_index = max(1, int(alpha_es * N))  # Détermine l'indice du seuil Expected Shortfall (FRTB)
    var_montant = float(abs(pnl_tries[var_index]))  # Extrait la Value at Risk en montant positif
    es_montant = float(abs(np.mean(pnl_tries[:es_index])))  # Calcule la moyenne des pertes extrêmes (ES)
    return var_montant, es_montant, pnl_simules, returns.corr()  # Retourne VaR, ES, distribution et corrélations

# ==========================================================
# PANNEAU LATÉRAL (SIDEBAR) DE PARAMÉTRAGE GLOBAL
# ==========================================================

with st.sidebar:  # Ouvre la barre latérale gauche pour une navigation claire et ergonomique
    st.markdown("### 🎓 ENSA Agadir — FID2")  # Affiche l'identification de l'école et de la filière
    st.markdown("**Étudiante :** Sapha Deqqaq  \n**Encadrant :** Pr. Brahim El Asri  \n**Module :** Simulation Monte Carlo")  # Crédits
    st.divider()  # Trace une ligne de séparation visuelle propre
    st.markdown("### ⚙️ Paramètres Globaux")  # Titre des réglages partagés par toute l'application
    devise = st.selectbox("Devise d'affichage du portefeuille", ["MAD", "EUR", "USD"], index=0, help="Unité monétaire utilisée dans l'onglet Gestion des Risques.")  # Choix devise
    fixer_graine = st.toggle("Fixer la graine aléatoire (reproductible)", value=True, help="Permet d'obtenir exactement les mêmes chiffres lors d'une soutenance.")  # Option seed
    seed_val = st.number_input("Valeur de la graine (Seed)", value=42, step=1, disabled=not fixer_graine)  # Valeur de la graine
    rng_global = np.random.default_rng(int(seed_val) if fixer_graine else None)  # Initialise le générateur NumPy moderne
    st.divider()  # Ajoute un séparateur visuel
    with st.expander("📖 Guide rapide d'utilisation", expanded=False):  # Crée un encadré pliable d'aide utilisateur
        st.write("1. **Onglet 1 :** Testez Inversion, Rejet et Box-Muller.")  # Étape 1 du guide
        st.write("2. **Onglet 2 :** Visualisez le drift et la volatilité du MBG.")  # Étape 2 du guide
        st.write("3. **Onglet 3 :** Pricez une action réelle, projetez Ct et comparez Sobol.")  # Étape 3 du guide
        st.write("4. **Onglet 4 :** Composez un portefeuille et estimez VaR & ES.")  # Étape 4 du guide

# ==========================================================
# BANNIÈRE PRINCIPALE ET ONGLETS DE NAVIGATION
# ==========================================================

BANNER_HTML = (  # Construit le code HTML de la bannière d'en-tête institutionnelle
    "<div class='hero-banner'>"  # Ouvre le conteneur de la bannière dégradée
    "<div class='hero-title'>Plateforme Interactive de Simulation de Monte Carlo</div>"  # Titre principal
    "<div class='hero-sub'>Génération d'aléatoire • Mouvement Brownien • Espérance Conditionnelle par Projection L² & Splines • Convergence Sobol • Risque Bâle III (VaR & ES)</div>"  # Résumé des modules
    "</div>"  # Ferme le conteneur HTML
)  # Clôture la variable HTML
st.markdown(BANNER_HTML, unsafe_allow_html=True)  # Affiche la bannière en haut de l'application

tab1, tab2, tab3, tab4 = st.tabs([  # Crée quatre onglets bien distincts et lisibles
    "🎲 1. Générateurs d'Aléatoire",  # Onglet des méthodes théoriques de base
    "📈 2. Mouvement Brownien",  # Onglet sur la séparation déterministe / stochastique
    "💼 3. Pricing, Ct (Projection) & Convergence",  # Onglet sur les actions réelles et Sobol
    "🛡️ 4. Risque de Portefeuille (VaR & ES)"  # Onglet sur l'application personnelle Bâle III
])  # Ferme la liste des onglets

# ==========================================================
# ONGLET 1 : INVERSION, REJET ET BOX-MULLER
# ==========================================================

with tab1:  # Ouvre le premier onglet consacré aux générateurs de variables aléatoires
    st.subheader("Validation empirique des trois méthodes fondamentales du cours")  # Affiche le titre de section
    c1, c2, c3 = st.columns([2, 1, 1])  # Organise les commandes sur trois colonnes équilibrées
    methode_gen = c1.selectbox("Méthode à illustrer", ["Box-Muller — Loi Normale N(0,1)", "Méthode d'Inversion — Loi Exponentielle E(λ)", "Acceptation-Rejet — Loi Bêta(2,2)"], help="Sélectionnez l'algorithme théorique à comparer avec sa densité exacte.")  # Choix algorithme
    n_gen = c2.slider("Taille de l'échantillon N", 1000, 50000, 10000, step=1000)  # Choix du nombre de tirages
    lam_exp = c3.slider("Paramètre λ (Exponentielle)", 0.5, 5.0, 2.0, step=0.5, disabled=("Inversion" not in methode_gen))  # Paramètre lambda
    if "Box-Muller" in methode_gen:  # Exécute la simulation normale de Box-Muller
        ech, _ = box_muller(n_gen, rng_global)  # Génère N variables normales centrées réduites
        x_th = np.linspace(-4.0, 4.0, 300)  # Crée la grille de tracé de la densité gaussienne
        y_th = norm.pdf(x_th)  # Calcule la densité théorique N(0,1)
        titre_g = "Box-Muller : Histogramme simulé vs Densité théorique N(0,1)"  # Définit le titre du graphique
        note_m = f"Moyenne empirique = **{np.mean(ech):.4f}** (cible : 0) | Écart-type = **{np.std(ech):.4f}** (cible : 1)"  # Métrique
    elif "Inversion" in methode_gen:  # Exécute la méthode d'inversion pour la loi exponentielle
        ech = simuler_exponentielle_inversion(lam_exp, n_gen, rng_global)  # Simule par F^-1(U) = -ln(U)/lambda
        x_th = np.linspace(0.0, float(np.percentile(ech, 99)), 300)  # Crée la grille positive de tracé
        y_th = lam_exp * np.exp(-lam_exp * x_th)  # Calcule la densité théorique de la loi exponentielle
        titre_g = f"Inversion : Loi Exponentielle E(λ={lam_exp}) simulée vs Théorie"  # Titre du graphique
        note_m = f"Espérance empirique = **{np.mean(ech):.4f}** (théorique 1/λ = **{1.0/lam_exp:.4f}**)"  # Comparaison moyenne
    else:  # Exécute la méthode d'acceptation-rejet de von Neumann sur Beta(2,2)
        ech, taux = simuler_beta_rejet(n_gen, rng_global)  # Simule Beta(2,2) avec enveloppe uniforme c=1.5
        x_th = np.linspace(0.0, 1.0, 300)  # Crée la grille sur le support [0,1]
        y_th = 6.0 * x_th * (1.0 - x_th)  # Calcule la densité exacte f(x) = 6x(1-x)
        titre_g = "Acceptation-Rejet (von Neumann) : Loi Bêta(2,2) vs Densité exacte"  # Titre du graphique
        note_m = f"Taux d'acceptation observé = **{taux*100:.2f}%** (théorique 1/c = **66.67%**)"  # Contrôle de 1/c
    st.info(note_m)  # Affiche le bandeau de validation statistique
    fig1 = go.Figure()  # Initialise une figure Plotly interactive
    fig1.add_trace(go.Histogram(x=ech, histnorm="probability density", nbinsx=55, name="Simulation empirique", marker_color="#3B7EA1", opacity=0.72))  # Ajoute l'histogramme
    fig1.add_trace(go.Scatter(x=x_th, y=y_th, mode="lines", name="Densité théorique exacte", line=dict(color="#990000", width=3)))  # Superpose la courbe théorique
    fig1.update_layout(title=titre_g, xaxis_title="Valeur simulée X", yaxis_title="Densité de probabilité", template="plotly_white", height=430)  # Mise en page propre
    st.plotly_chart(fig1, use_container_width=True)  # Affiche le graphique interactif sur toute la largeur

# ==========================================================
# ONGLET 2 : MOUVEMENT BROWNIEN (DÉTERMINISTE VS STOCHASTIQUE)
# ==========================================================

with tab2:  # Ouvre le second onglet consacré au Mouvement Brownien Géométrique
    st.subheader("Dynamique d'un actif : séparation entre tendance déterministe et bruit stochastique")  # Sous-titre
    b1, b2, b3, b4 = st.columns(4)  # Crée quatre colonnes pour les paramètres du MBG
    s0_mbg = b1.number_input("Prix initial S0", value=100.0, step=5.0, help="Cours de départ de l'actif à t = 0.")  # Cours initial
    mu_mbg = b2.slider("Drift déterministe (μ)", -0.15, 0.35, 0.08, step=0.01, help="Rendement annuel espéré hors aléa.")  # Drift
    sig_mbg = b3.slider("Volatilité stochastique (σ)", 0.05, 0.65, 0.22, step=0.01, help="Intensité des chocs browniens.")  # Volatilité
    n_traj = b4.slider("Nombre de trajectoires", 5, 40, 15, step=5, help="Nombre de scénarios boursiers tracés.")  # Trajectoires
    temps, traj = simuler_mbg(s0_mbg, mu_mbg, sig_mbg, 1.0, 252, n_traj, rng_global)  # Simule le MBG sur 252 séances
    tendance_det = s0_mbg * np.exp(mu_mbg * temps)  # Calcule la courbe purement déterministe (sigma = 0)
    borne_sup = s0_mbg * np.exp((mu_mbg - 0.5 * sig_mbg**2) * temps + 1.96 * sig_mbg * np.sqrt(temps))  # Borne haute IC 95%
    borne_inf = s0_mbg * np.exp((mu_mbg - 0.5 * sig_mbg**2) * temps - 1.96 * sig_mbg * np.sqrt(temps))  # Borne basse IC 95%
    fig2 = go.Figure()  # Initialise le graphique Plotly du Mouvement Brownien
    fig2.add_trace(go.Scatter(x=temps, y=borne_sup, mode="lines", line=dict(width=0), showlegend=False))  # Trace la borne haute invisible
    fig2.add_trace(go.Scatter(x=temps, y=borne_inf, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(0, 51, 102, 0.09)", name="Cône de confiance à 95%"))  # Remplit le cône de confiance
    for i in range(n_traj):  # Ajoute chaque trajectoire simulée au graphique
        fig2.add_trace(go.Scatter(x=temps, y=traj[i], mode="lines", line=dict(width=1.3), opacity=0.65, showlegend=False, hovertemplate="t=%{x:.2f} an<br>Prix=%{y:.2f}<extra></extra>"))  # Trajectoire
    fig2.add_trace(go.Scatter(x=temps, y=tendance_det, mode="lines", name="Partie déterministe : S0·exp(μt)", line=dict(color="#990000", width=3, dash="dash")))  # Ajoute le drift pur
    fig2.update_layout(title="Mouvement Brownien Géométrique sur 1 an (252 jours de bourse)", xaxis_title="Temps (années)", yaxis_title="Cours simulé St", template="plotly_white", height=460)  # Mise en page
    st.plotly_chart(fig2, use_container_width=True)  # Affiche le graphique interactif
    k1, k2, k3 = st.columns(3)  # Affiche trois indicateurs synthétiques en bas de l'onglet
    k1.metric("Valeur déterministe à T=1 an", f"{tendance_det[-1]:.2f}")  # Affiche le prix théorique sans volatilité
    k2.metric("Moyenne finale des trajectoires", f"{np.mean(traj[:, -1]):.2f}")  # Affiche la moyenne finale simulée
    k3.metric("Dispersion finale (Écart-type)", f"{np.std(traj[:, -1]):.2f}")  # Affiche la dispersion finale

# ==========================================================
# ONGLET 3 : PRICING BOURSIER, ESPÉRANCE CONDITIONNELLE & SOBOL
# ==========================================================

with tab3:  # Ouvre le troisième onglet dédié aux données boursières réelles, à Ct et à la convergence
    st.subheader("Pricing sur action réelle, projection L² de Ct et accélération Quasi-Monte Carlo (Sobol)")  # Titre
    ACTIONS_PRESET = {  # Dictionnaire de titres réels prêts à l'emploi pour simplifier la démonstration
        "TotalEnergies (Paris) — TTE.PA": "TTE.PA",  # Action française CAC 40
        "LVMH (Paris) — MC.PA": "MC.PA",  # Action luxe CAC 40
        "BNP Paribas (Paris) — BNP.PA": "BNP.PA",  # Action bancaire européenne
        "Apple (NASDAQ) — AAPL": "AAPL",  # Action technologique américaine
        "Microsoft (NASDAQ) — MSFT": "MSFT",  # Action technologique américaine
        "Saisie personnalisée...": "CUSTOM"  # Option permettant de saisir n'importe quel autre ticker
    }  # Clôture le dictionnaire des presets boursiers
    p1, p2, p3, p4, p5 = st.columns([2, 1, 1, 1, 1])  # Organise la barre de contrôle en cinq colonnes
    choix_action = p1.selectbox("Action boursière réelle", list(ACTIONS_PRESET.keys()))  # Menu déroulant lisible
    if ACTIONS_PRESET[choix_action] == "CUSTOM":  # Vérifie si l'utilisateur veut taper un ticker libre
        ticker = st.text_input("Entrez un symbole Yahoo Finance valide (ex: OR.PA, TSLA)", value="OR.PA").strip().upper()  # Saisie libre
    else:  # Sinon récupère directement le ticker associé au nom choisi
        ticker = ACTIONS_PRESET[choix_action]  # Extrait le code boursier
    type_opt = p2.radio("Option", ["Call", "Put"], horizontal=True)  # Sélecteur Call ou Put européen
    T_opt = p3.slider("Maturité T (ans)", 0.25, 2.0, 1.0, step=0.25)  # Choix de la maturité de l'option
    t_inter = p4.slider("Date t (pour Ct)", 0.10, float(T_opt - 0.05), float(T_opt / 2.0), step=0.05)  # Choix de t
    r_opt = p5.number_input("Taux sans risque r", value=0.03, step=0.005, format="%.3f")  # Saisie du taux sans risque
    degre_l2 = st.slider("Degré du polynôme pour la projection orthogonale L²", 2, 4, 3, help="Degré K de la base [1, St, ..., St^K] utilisée dans Longstaff-Schwartz.")  # Choix degré K
    if st.button("🚀 Lancer la calibration boursière, la projection L² et l'étude de convergence"):  # Bouton principal
        with st.spinner(f"Téléchargement des cotations réelles de {ticker} et calcul des simulations..."):  # Indicateur de chargement
            hist = charger_action_unique(ticker, periode="1y")  # Charge 1 an d'historique via cache
            if hist.empty or len(hist) < 20:  # Vérifie la disponibilité des données boursières
                st.error(f"Impossible de récupérer le titre '{ticker}'. Vérifiez le symbole ou votre connexion Internet.")  # Alerte erreur
            else:  # Lance les calculs si la série boursière est complète
                S0 = float(hist.iloc[-1])  # Prend le dernier cours de clôture comme prix spot initial S0
                log_ret = np.log(hist / hist.shift(1)).dropna()  # Calcule les rendements logarithmiques journaliers
                sigma_hist = float(log_ret.std() * np.sqrt(252))  # Annualise la volatilité historique sur 252 séances
                K_opt = round(S0, 2)  # Fixe le strike K à la monnaie (K = S0)
                st.success(f"Calibration réussie pour **{ticker}** : Dernier cours **S0 = {S0:.2f}** | Strike **K = {K_opt:.2f}** | Volatilité historique annualisée **σ = {sigma_hist*100:.2f}%**")  # Résumé
                bs, mc, err_mc, anti, err_anti, sobol = comparer_convergences(S0, K_opt, T_opt, r_opt, sigma_hist, type_opt, 14, rng_global)  # Lance les 3 méthodes (N=16384)
                m1, m2, m3, m4 = st.columns(4)  # Crée quatre cartes de résultats comparatifs
                m1.metric(f"Black-Scholes ({type_opt} Exact)", f"{bs:.4f}")  # Affiche la référence analytique
                m2.metric("Monte Carlo Classique", f"{mc:.4f}", f"IC 95% : ±{err_mc:.4f}")  # Affiche MC classique
                m3.metric("Variables Antithétiques", f"{anti:.4f}", f"IC 95% : ±{err_anti:.4f}")  # Affiche Antithétique
                m4.metric("Quasi-MC (Sobol)", f"{sobol:.4f}", f"Écart BS : {abs(sobol - bs):.4f}")  # Affiche Sobol
                _, grille_S, val_Ct, spline_Ct = esperance_conditionnelle_projection(S0, K_opt, t_inter, T_opt, r_opt, sigma_hist, type_opt, rng_global, degre=degre_l2)  # Projette Ct
                S_fin = np.linspace(grille_S[0], grille_S[-1], 200)  # Construit une grille fine pour la spline cubique
                bs_t = [black_scholes_prix(s, K_opt, T_opt - t_inter, r_opt, sigma_hist, type_opt) for s in S_fin]  # Calcule BS exact à t
                delta_est = float(spline_Ct.derivative(1)(np.clip(S0, grille_S[0], grille_S[-1])))  # Calcule le Delta par dérivation de la spline
                st.info(f"**Interprétation financière (Spline C²) :** À la date intermédiaire t = {t_inter:.2f} an, si le titre cote {S0:.2f}, la valeur conditionnelle estimée vaut **{float(spline_Ct(np.clip(S0, grille_S[0], grille_S[-1]))):.2f}** et la sensibilité (Delta = ∂Ct/∂St) vaut **{delta_est:.3f}**.")  # Interprétation
                n_vals, e_mc, e_anti, e_sobol = courbe_convergence_loglog(S0, K_opt, T_opt, r_opt, sigma_hist, type_opt, rng_global)  # Calcule la convergence
                g_left, g_right = st.columns(2)  # Affiche les deux graphiques clés côte à côte
                fig_ct = go.Figure()  # Crée la figure interactive de l'espérance conditionnelle
                fig_ct.add_trace(go.Scatter(x=grille_S, y=val_Ct, mode="markers", name="Nœuds projetés (L²)", marker=dict(color="#003366", size=7)))  # Points projetés
                fig_ct.add_trace(go.Scatter(x=S_fin, y=spline_Ct(S_fin), mode="lines", name="Interpolation Spline Cubique", line=dict(color="#990000", width=3)))  # Spline
                fig_ct.add_trace(go.Scatter(x=S_fin, y=bs_t, mode="lines", name="Référence Black-Scholes à t", line=dict(color="#008040", width=2, dash="dash")))  # Exact
                fig_ct.update_layout(title=f"Espérance conditionnelle Ct = E[f(ST)|Ft] ({ticker})", xaxis_title="Cours intermédiaire St", yaxis_title="Valeur conditionnelle Ct", template="plotly_white", height=420)  # Style
                g_left.plotly_chart(fig_ct, use_container_width=True)  # Affiche le graphique gauche
                fig_cv = go.Figure()  # Crée la figure interactive log-log des vitesses de convergence
                fig_cv.add_trace(go.Scatter(x=n_vals, y=e_mc, mode="lines+markers", name="Monte Carlo Classique O(N⁻¹/²)", line=dict(color="#7F8C8D", width=2)))  # Courbe MC
                fig_cv.add_trace(go.Scatter(x=n_vals, y=e_anti, mode="lines+markers", name="Variables Antithétiques", line=dict(color="#005599", width=2)))  # Courbe Antithétique
                fig_cv.add_trace(go.Scatter(x=n_vals, y=e_sobol, mode="lines+markers", name="Quasi-MC Sobol O((ln N)/N)", line=dict(color="#990000", width=3)))  # Courbe Sobol
                fig_cv.update_layout(title="Étude de Convergence (Échelle Log-Log)", xaxis_title="Nombre de simulations N", yaxis_title="Erreur absolue |Est. - BS|", xaxis_type="log", yaxis_type="log", template="plotly_white", height=420)  # Axes log-log
                g_right.plotly_chart(fig_cv, use_container_width=True)  # Affiche le graphique droit

# ==========================================================
# ONGLET 4 : APPLICATION PERSONNELLE (VaR & EXPECTED SHORTFALL)
# ==========================================================

with tab4:  # Ouvre le quatrième onglet dédié à la gestion réglementaire du risque de marché
    st.subheader("Quantification du Risque Multi-Actifs (Bâle III / FRTB / Bank Al-Maghrib)")  # Sous-titre réglementaire
    UNIVERS_ACTIFS = ["AAPL", "MSFT", "JPM", "TTE.PA", "BNP.PA", "MC.PA", "GOOGL"]  # Liste d'actifs internationaux et européens
    v1, v2, v3 = st.columns([2, 1, 1])  # Organise la configuration du portefeuille sur trois colonnes
    actifs_sel = v1.multiselect("Sélectionnez les actifs du portefeuille (minimum 2)", UNIVERS_ACTIFS, default=["AAPL", "MSFT", "JPM"], help="La corrélation historique entre ces actifs sera injectée par Cholesky.")  # Choix titres
    capital_val = v2.number_input(f"Capital investi ({devise})", value=100000, step=10000, min_value=1000)  # Montant du portefeuille
    horizon_j = v3.selectbox("Horizon réglementaire", [1, 5, 10], index=0, format_func=lambda x: f"{x} jour(s)" + (" — Bâle III" if x == 10 else ""), help="1 jour pour le suivi quotidien, 10 jours pour les fonds propres Bâle III.")  # Horizon
    if len(actifs_sel) < 2:  # Vérifie que le portefeuille contient au moins deux titres corrélés
        st.warning("Veuillez sélectionner au moins 2 actifs pour calculer une matrice de corrélation de Cholesky.")  # Message d'aide
    else:  # Affiche les curseurs de pondération dynamiques si au moins 2 titres sont choisis
        st.markdown("**Répartition du capital (normalisée automatiquement à 100%) :**")  # Titre des pondérations
        cols_w = st.columns(len(actifs_sel))  # Crée une colonne par actif sélectionné
        poids_bruts = [cols_w[i].slider(f"Poids {actifs_sel[i]}", 1, 10, 5, key=f"w_{actifs_sel[i]}") for i in range(len(actifs_sel))]  # Curseurs poids
        poids_norm = np.array(poids_bruts, dtype=float) / sum(poids_bruts)  # Normalise les poids pour que leur somme vaille 1
        resume_poids = " | ".join([f"**{actifs_sel[i]}** : {poids_norm[i]*100:.1f}%" for i in range(len(actifs_sel))])  # Formate le résumé
        st.caption(f"Pondérations effectives : {resume_poids}")  # Affiche les pourcentages normalisés
        if st.button("🛡️ Calculer la VaR (99%) et l'Expected Shortfall (FRTB 97.5%)"):  # Bouton de calcul du risque
            with st.spinner("Téléchargement des cours, décomposition de Cholesky et simulation de 100 000 scénarios..."):  # Spinner
                data_port = charger_portefeuille(tuple(actifs_sel), periode="2y")  # Charge 2 ans d'historique alignés
                var_m, es_m, pnl, corr = monte_carlo_var_es(data_port, poids_norm, capital_val, horizon_j, 0.01, 0.025, 100000, rng_global)  # Calcule VaR/ES
                r1, r2, r3 = st.columns(3)  # Crée trois cartes KPI de risque financier
                r1.metric(f"Value at Risk 99% ({horizon_j} j)", f"{var_m:,.2f} {devise}", f"-{(var_m/capital_val)*100:.2f}% du capital", delta_color="inverse")  # Carte VaR
                r2.metric(f"Expected Shortfall 97.5% ({horizon_j} j)", f"{es_m:,.2f} {devise}", f"-{(es_m/capital_val)*100:.2f}% (FRTB)", delta_color="inverse")  # Carte ES
                r3.metric("Pire scénario extrême simulé", f"{abs(np.min(pnl)):,.2f} {devise}", "Sur 100 000 trajectoires", delta_color="off")  # Carte pire cas
                st.success(f"**Lecture décisionnelle :** Sur un horizon de **{horizon_j} jour(s)**, il y a **99% de chances** que votre perte ne dépasse pas **{var_m:,.0f} {devise}**. En cas de crise extrême (queue des 2,5% pires cas — norme FRTB), la perte moyenne attendue s'élève à **{es_m:,.0f} {devise}**.")  # Interprétation
                c_hist, c_corr = st.columns([3, 2])  # Crée deux colonnes pour la distribution et la heatmap
                fig_v = go.Figure()  # Initialise l'histogramme interactif des Pertes & Profits
                fig_v.add_trace(go.Histogram(x=pnl, nbinsx=90, name="Scénarios P&L", marker_color="#3B7EA1", opacity=0.78))  # Distribution P&L
                fig_v.add_vline(x=-var_m, line_width=2.5, line_dash="dash", line_color="#E67E22", annotation_text="VaR 99%", annotation_position="top left")  # Seuil VaR
                fig_v.add_vline(x=-es_m, line_width=3, line_dash="dot", line_color="#990000", annotation_text="ES 97.5%", annotation_position="top left")  # Seuil ES
                fig_v.update_layout(title=f"Distribution Monte Carlo des P&L sur {horizon_j} jour(s)", xaxis_title=f"P&L ({devise})", yaxis_title="Nombre de scénarios", template="plotly_white", height=420)  # Mise en page
                c_hist.plotly_chart(fig_v, use_container_width=True)  # Affiche la distribution des pertes
                fig_c = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, colorscale="Blues", zmin=-1, zmax=1, text=np.round(corr.values, 2), texttemplate="%{text}"))  # Crée la heatmap de corrélation
                fig_c.update_layout(title="Matrice de Corrélation (Cholesky)", template="plotly_white", height=420)  # Style heatmap
                c_corr.plotly_chart(fig_c, use_container_width=True)  # Affiche la matrice de corrélation colorée
                df_export = pd.DataFrame({"Scenario": np.arange(1, 1001), f"PnL_Simule_{devise}": np.round(pnl[:1000], 2)})  # Prépare un extrait exportable
                st.download_button("📥 Télécharger un échantillon des scénarios (CSV)", df_export.to_csv(index=False).encode("utf-8"), file_name="simulation_var_montecarlo.csv", mime="text/csv")  # Bouton export CSV
