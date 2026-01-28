# =============================================================================
# SCORER AI PRO - STREAMLIT WEB APP
# =============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

# --- CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="Scorer AI 2026",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS para que se vea como una app moderna
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stButton>button {width: 100%; border-radius: 5px; height: 3em; background-color: #ff4b4b; color: white;}
    .metric-card {background-color: white; padding: 15px; border-radius: 10px; box-shadow: 2px 2px 10px rgba(0,0,0,0.1); text-align: center;}
    h1 {color: #2c3e50;}
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 1. BASE DE DATOS (ARSENAL LÍDER 21 PTS)
# ==========================================
datos_respaldo = [
    {"Team": "Arsenal",        "League": "Premier League", "GF": 20, "GA": 2,  "Played": 7, "Form_Pts": 21, "Elo_Tier": 1.40, "xG": 18.4, "xGA": 3.1, "Possession": 0.62},
    {"Team": "Real Madrid",    "League": "La Liga",        "GF": 19, "GA": 8,  "Played": 7, "Form_Pts": 15, "Elo_Tier": 1.30, "xG": 17.1, "xGA": 7.5, "Possession": 0.58},
    {"Team": "Bayern Munich",  "League": "Bundesliga",     "GF": 18, "GA": 7,  "Played": 6, "Form_Pts": 15, "Elo_Tier": 1.30, "xG": 16.5, "xGA": 6.2, "Possession": 0.64},
    {"Team": "Tottenham",      "League": "Premier League", "GF": 15, "GA": 7,  "Played": 7, "Form_Pts": 14, "Elo_Tier": 1.25, "xG": 14.2, "xGA": 8.0, "Possession": 0.55},
    {"Team": "PSG",            "League": "Ligue 1",        "GF": 20, "GA": 10, "Played": 7, "Form_Pts": 13, "Elo_Tier": 1.25, "xG": 18.8, "xGA": 9.4, "Possession": 0.60},
    {"Team": "Sporting CP",    "League": "Primeira Liga",  "GF": 14, "GA": 9,  "Played": 7, "Form_Pts": 13, "Elo_Tier": 1.20, "xG": 13.1, "xGA": 8.5, "Possession": 0.52},
    {"Team": "Man City",       "League": "Premier League", "GF": 13, "GA": 9,  "Played": 7, "Form_Pts": 13, "Elo_Tier": 1.30, "xG": 14.5, "xGA": 7.2, "Possession": 0.66},
    {"Team": "Atalanta",       "League": "Serie A",        "GF": 8,  "GA": 6,  "Played": 6, "Form_Pts": 13, "Elo_Tier": 1.18, "xG": 7.5,  "xGA": 5.8, "Possession": 0.48},
    {"Team": "Inter",          "League": "Serie A",        "GF": 13, "GA": 7,  "Played": 7, "Form_Pts": 12, "Elo_Tier": 1.25, "xG": 12.8, "xGA": 6.9, "Possession": 0.54},
    {"Team": "Atlético Madrid","League": "La Liga",        "GF": 15, "GA": 12, "Played": 6, "Form_Pts": 12, "Elo_Tier": 1.20, "xG": 11.2, "xGA": 10.5,"Possession": 0.49},
    {"Team": "Liverpool",      "League": "Premier League", "GF": 11, "GA": 8,  "Played": 6, "Form_Pts": 12, "Elo_Tier": 1.25, "xG": 12.4, "xGA": 7.1, "Possession": 0.57},
    {"Team": "Dortmund",       "League": "Bundesliga",     "GF": 19, "GA": 15, "Played": 7, "Form_Pts": 11, "Elo_Tier": 1.20, "xG": 16.8, "xGA": 14.2,"Possession": 0.53},
    {"Team": "Newcastle",      "League": "Premier League", "GF": 13, "GA": 6,  "Played": 6, "Form_Pts": 10, "Elo_Tier": 1.15, "xG": 11.5, "xGA": 6.5, "Possession": 0.47},
    {"Team": "Chelsea",        "League": "Premier League", "GF": 13, "GA": 8,  "Played": 6, "Form_Pts": 10, "Elo_Tier": 1.18, "xG": 10.9, "xGA": 7.8, "Possession": 0.56},
    {"Team": "Barcelona",      "League": "La Liga",        "GF": 14, "GA": 11, "Played": 6, "Form_Pts": 10, "Elo_Tier": 1.28, "xG": 13.5, "xGA": 9.5, "Possession": 0.61},
    {"Team": "Marsella",       "League": "Ligue 1",        "GF": 11, "GA": 8,  "Played": 6, "Form_Pts": 9,  "Elo_Tier": 1.10, "xG": 9.8,  "xGA": 7.5, "Possession": 0.50},
    {"Team": "Juventus",       "League": "Serie A",        "GF": 12, "GA": 10, "Played": 6, "Form_Pts": 9,  "Elo_Tier": 1.20, "xG": 10.5, "xGA": 9.2, "Possession": 0.51},
    {"Team": "Galatasaray",    "League": "Other",          "GF": 8,  "GA": 8,  "Played": 6, "Form_Pts": 9,  "Elo_Tier": 1.05, "xG": 7.2,  "xGA": 8.9, "Possession": 0.48},
    {"Team": "Leverkusen",     "League": "Bundesliga",     "GF": 10, "GA": 14, "Played": 7, "Form_Pts": 9,  "Elo_Tier": 1.20, "xG": 11.5, "xGA": 12.8,"Possession": 0.58},
    {"Team": "Mónaco",         "League": "Ligue 1",        "GF": 8,  "GA": 14, "Played": 7, "Form_Pts": 9,  "Elo_Tier": 1.10, "xG": 9.1,  "xGA": 13.5,"Possession": 0.46},
    {"Team": "PSV",            "League": "Eredivisie",     "GF": 15, "GA": 11, "Played": 6, "Form_Pts": 8,  "Elo_Tier": 1.05, "xG": 13.2, "xGA": 10.8,"Possession": 0.55},
    {"Team": "Olympiacos",     "League": "Other",          "GF": 8,  "GA": 13, "Played": 7, "Form_Pts": 8,  "Elo_Tier": 1.00, "xG": 7.5,  "xGA": 14.1,"Possession": 0.42},
    {"Team": "Napoli",         "League": "Serie A",        "GF": 7,  "GA": 12, "Played": 7, "Form_Pts": 8,  "Elo_Tier": 1.15, "xG": 8.8,  "xGA": 11.2,"Possession": 0.53},
    {"Team": "Copenhague",     "League": "Other",          "GF": 11, "GA": 17, "Played": 7, "Form_Pts": 8,  "Elo_Tier": 0.95, "xG": 9.5,  "xGA": 15.8,"Possession": 0.44},
    {"Team": "Qarabag",        "League": "Other",          "GF": 10, "GA": 13, "Played": 6, "Form_Pts": 7,  "Elo_Tier": 0.90, "xG": 8.2,  "xGA": 12.5,"Possession": 0.40},
    {"Team": "Club Brujas",    "League": "Other",          "GF": 12, "GA": 17, "Played": 7, "Form_Pts": 7,  "Elo_Tier": 1.00, "xG": 10.5, "xGA": 16.2,"Possession": 0.45},
    {"Team": "Bodo/Glimt",     "League": "Other",          "GF": 12, "GA": 14, "Played": 7, "Form_Pts": 6,  "Elo_Tier": 0.90, "xG": 10.1, "xGA": 14.8,"Possession": 0.43},
    {"Team": "Benfica",        "League": "Primeira Liga",  "GF": 6,  "GA": 8,  "Played": 6, "Form_Pts": 6,  "Elo_Tier": 1.15, "xG": 7.5,  "xGA": 8.5, "Possession": 0.51},
    {"Team": "Pafos FC",       "League": "Other",          "GF": 4,  "GA": 9,  "Played": 6, "Form_Pts": 6,  "Elo_Tier": 0.85, "xG": 3.8,  "xGA": 10.1,"Possession": 0.38},
    {"Team": "Union SG",       "League": "Other",          "GF": 7,  "GA": 15, "Played": 6, "Form_Pts": 6,  "Elo_Tier": 0.95, "xG": 6.2,  "xGA": 13.5,"Possession": 0.41},
    {"Team": "Ajax",           "League": "Eredivisie",     "GF": 7,  "GA": 19, "Played": 7, "Form_Pts": 6,  "Elo_Tier": 1.10, "xG": 8.5,  "xGA": 17.8,"Possession": 0.54},
    {"Team": "Athletic Club",  "League": "La Liga",        "GF": 3,  "GA": 4,  "Played": 6, "Form_Pts": 5,  "Elo_Tier": 1.10, "xG": 5.5,  "xGA": 8.2, "Possession": 0.47},
    {"Team": "Eintracht",      "League": "Bundesliga",     "GF": 8,  "GA": 16, "Played": 6, "Form_Pts": 4,  "Elo_Tier": 1.05, "xG": 7.8,  "xGA": 14.5,"Possession": 0.46},
    {"Team": "Slavia Praga",   "League": "Other",          "GF": 2,  "GA": 11, "Played": 6, "Form_Pts": 3,  "Elo_Tier": 0.90, "xG": 3.5,  "xGA": 12.1,"Possession": 0.39},
    {"Team": "Villarreal",     "League": "La Liga",        "GF": 5,  "GA": 15, "Played": 7, "Form_Pts": 1,  "Elo_Tier": 1.10, "xG": 6.8,  "xGA": 14.5,"Possession": 0.49},
    {"Team": "Kairat Almaty",  "League": "Other",          "GF": 5,  "GA": 19, "Played": 7, "Form_Pts": 1,  "Elo_Tier": 0.80, "xG": 4.2,  "xGA": 18.5,"Possession": 0.35}
]
df_db = pd.DataFrame(datos_respaldo)

# ==========================================
# 2. MOTOR MATEMÁTICO (DIXON-COLES)
# ==========================================
LEAGUE_COEFF = {"Premier League": 1.25, "La Liga": 1.15, "Bundesliga": 1.10, "Serie A": 1.10, "Ligue 1": 0.95, "Other": 0.80}
AVG_GOALS_HOME = 1.65
AVG_GOALS_AWAY = 1.25

def calcular_prediccion(home_team, away_team, miss_h, miss_a, motiv_h, motiv_a):
    h_row = df_db[df_db['Team'] == home_team]
    a_row = df_db[df_db['Team'] == away_team]
    if h_row.empty or a_row.empty: return None

    h_stats = h_row.iloc[0]
    a_stats = a_row.iloc[0]

    # Medias de liga
    l_avg_gf = df_db['GF'].mean() / df_db['Played'].mean()
    l_avg_ga = df_db['GA'].mean() / df_db['Played'].mean()

    # Cálculo Potencia
    h_att = ((h_stats['GF'] + h_stats['xG'])/2) / h_stats['Played'] / l_avg_gf
    a_att = ((a_stats['GF'] + a_stats['xG'])/2) / a_stats['Played'] / l_avg_gf
    h_def = ((h_stats['GA'] + h_stats['xGA'])/2) / h_stats['Played'] / l_avg_ga
    a_def = ((a_stats['GA'] + a_stats['xGA'])/2) / a_stats['Played'] / l_avg_ga

    # Factores
    league_adj_h = LEAGUE_COEFF.get(h_stats['League'], 0.8) / LEAGUE_COEFF.get(a_stats['League'], 0.8)
    league_adj_a = LEAGUE_COEFF.get(a_stats['League'], 0.8) / LEAGUE_COEFF.get(h_stats['League'], 0.8)
    
    # Penalizaciones y Motivación
    pen_h = 0.8 if miss_h else 1.0
    pen_a = 0.8 if miss_a else 1.0
    mot_vals = {"Baja": 0.85, "Normal": 1.0, "Alta": 1.15}
    mot_h = mot_vals[motiv_h]
    mot_a = mot_vals[motiv_a]

    # xG Final
    xg_home = (h_att * a_def * AVG_GOALS_HOME) * league_adj_h * (h_stats['Elo_Tier']/a_stats['Elo_Tier']) * pen_h * mot_h
    xg_away = (a_att * h_def * AVG_GOALS_AWAY) * league_adj_a * (a_stats['Elo_Tier']/h_stats['Elo_Tier']) * pen_a * mot_a

    # Matriz
    matrix = np.zeros((6, 6))
    rho = -0.13
    for h in range(6):
        for a in range(6):
            prob = poisson.pmf(h, xg_home) * poisson.pmf(a, xg_away)
            if h <= 1 and a <= 1:
                if h==0 and a==0: prob *= (1.0 - (xg_home * xg_away * rho))
                elif h==0 and a==1: prob *= (1.0 + (xg_home * rho))
                elif h==1 and a==0: prob *= (1.0 + (xg_away * rho))
                elif h==1 and a==1: prob *= (1.0 - rho)
            matrix[h, a] = prob
            
    return xg_home, xg_away, matrix / matrix.sum()

# ==========================================
# 3. INTERFAZ DE USUARIO (SIDEBAR + MAIN)
# ==========================================

# --- SIDEBAR (CONTROLES) ---
st.sidebar.header("⚙️ Configuración del Partido")
equipos = sorted(df_db['Team'].unique())

col1, col2 = st.sidebar.columns(2)
local = col1.selectbox("🏠 Local", equipos, index=0)
visita = col2.selectbox("✈️ Visita", equipos, index=1)

st.sidebar.divider()

st.sidebar.subheader("🏥 Estado de Plantilla")
miss_h = st.sidebar.checkbox(f"Bajas Clave en {local}")
miss_a = st.sidebar.checkbox(f"Bajas Clave en {visita}")

st.sidebar.divider()

st.sidebar.subheader("🔥 Motivación")
mot_h = st.sidebar.select_slider(f"Motivación {local}", options=["Baja", "Normal", "Alta"], value="Normal")
mot_a = st.sidebar.select_slider(f"Motivación {visita}", options=["Baja", "Normal", "Alta"], value="Normal")

btn_calc = st.sidebar.button("🔮 Calcular Predicción", type="primary")

# --- MAIN AREA (RESULTADOS) ---
st.title("🏆 Scorer AI 2026")
st.markdown("### Predicción Inteligente de Champions League")

if btn_calc:
    if local == visita:
        st.error("⚠️ Por favor, selecciona dos equipos diferentes.")
    else:
        xg_h, xg_a, matrix = calcular_prediccion(local, visita, miss_h, miss_a, mot_h, mot_a)
        
        prob_home = np.tril(matrix, -1).sum()
        prob_draw = np.trace(matrix)
        prob_away = np.triu(matrix, 1).sum()
        
        best_h, best_a = np.unravel_index(matrix.argmax(), matrix.shape)
        confianza = matrix[best_h, best_a]
        
        # COLUMNAS DE RESULTADOS
        c1, c2, c3 = st.columns(3)
        c1.metric("Probabilidad Local", f"{prob_home:.1%}", delta_color="normal")
        c2.metric("Probabilidad Empate", f"{prob_draw:.1%}", delta_color="off")
        c3.metric("Probabilidad Visita", f"{prob_away:.1%}", delta_color="normal")
        
        st.divider()
        
        # SCOREBOARD
        c_score, c_chart = st.columns([1, 2])
        
        with c_score:
            st.markdown(f"""
            <div class="metric-card">
                <h3 style='margin-bottom:0px; color:gray;'>MARCADOR MÁS PROBABLE</h3>
                <h1 style='font-size: 80px; margin:0px; color:#2c3e50;'>{best_h} - {best_a}</h1>
                <p style='color:#7f8c8d;'>Confianza: {confianza:.1%}</p>
                <p><b>xG Estimado:</b> {xg_h:.2f} vs {xg_a:.2f}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Top 3 scores
            flat_indices = np.argsort(matrix.ravel())[::-1]
            st.write("---")
            st.write("**Otras opciones probables:**")
            for i in range(1, 4):
                idx = flat_indices[i]
                h, a = np.unravel_index(idx, matrix.shape)
                st.write(f"Opción {i+1}: **{h}-{a}** ({matrix[h,a]:.1%})")

        with c_chart:
            # Gráfico de Torta
            fig, ax = plt.subplots(figsize=(6,3))
            colors = ['#27ae60', '#f1c40f', '#c0392b']
            ax.pie([prob_home, prob_draw, prob_away], labels=[local, 'X', visita], 
                   colors=colors, autopct='%1.1f%%', startangle=90, explode=(0.05, 0, 0.05))
            ax.axis('equal') 
            st.pyplot(fig)
            
            # Aviso de Bajas
            if miss_h or miss_a:
                st.warning(f"⚠️ Nota: Se aplicó penalización por bajas a: {local if miss_h else ''} {visita if miss_a else ''}")

else:
    st.info("👈 Selecciona los equipos en la barra lateral y presiona 'Calcular' para ver la magia.")
    
    # Mostrar tabla de posiciones previa
    with st.expander("Ver Tabla de Datos (Jornada 7)"):
        st.dataframe(df_db[['Team', 'League', 'Played', 'Form_Pts', 'GF', 'GA']].sort_values(by='Form_Pts', ascending=False))