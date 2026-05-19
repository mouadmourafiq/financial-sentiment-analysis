"""
app.py — Dashboard Streamlit : Analyse de sentiment financier
TextBlob vs VADER vs FinBERT sur données réelles (yfinance) + benchmarks
"""

import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(str(Path("src").resolve()))

# ── Configuration ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSentiment Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
    .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

RESULTS = Path("data/results")

SENTIMENT_COLORS = {
    "positive": "#22c55e",
    "negative": "#ef4444",
    "neutral" : "#94a3b8",
}

# ── Chargement des données ───────────────────────────────────────────────────
@st.cache_data
def load_data():
    df_live, df_cmp, bm = None, None, None

    if (RESULTS / "live_news_sentiment.csv").exists():
        df_live = pd.read_csv(RESULTS / "live_news_sentiment.csv")

    if (RESULTS / "comparison_table.csv").exists():
        df_cmp = pd.read_csv(RESULTS / "comparison_table.csv")

    if (RESULTS / "benchmark.json").exists():
        import json
        with open(RESULTS / "benchmark_updated.json") as f:
            bm = json.load(f)

    return df_live, df_cmp, bm

df_live, df_cmp, bm = load_data()

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 FinSentiment")
    st.markdown("**TextBlob · VADER · FinBERT**")
    st.divider()

    if df_live is not None:
        available = sorted(df_live["ticker"].unique())
        selected  = st.multiselect("Filtrer par ticker", available, default=available)
    else:
        selected = []

    st.divider()
    st.caption("Projet : TextBlob vs VADER vs FinBERT")

# ── ONGLETS ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📰 Actualités & Sentiment",
    "🔍 Comparaison des modèles",
    "📊 Métriques (datasets)",
    "⚡ Benchmark",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Actualités & Sentiment
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Sentiment des actualités par ticker")

    if df_live is None or df_live.empty:
        st.info("Aucune donnée. Lancez `05_yfinance.ipynb` d'abord.")
    else:
        df_view = df_live[df_live["ticker"].isin(selected)] if selected else df_live

        # KPIs
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Articles", len(df_view))
        c2.metric("Tickers",  df_view["ticker"].nunique())
        if "finbert_sentiment" in df_view.columns:
            c3.metric("% Positif (FinBERT)", f"{(df_view['finbert_sentiment']=='positive').mean()*100:.1f}%")
            c4.metric("% Négatif (FinBERT)", f"{(df_view['finbert_sentiment']=='negative').mean()*100:.1f}%")

        st.divider()

        # Bar chart sentiment par ticker
        if "finbert_sentiment" in df_view.columns:
            cnt = (
                df_view.groupby(["ticker", "finbert_sentiment"])
                .size().reset_index(name="count")
            )
            fig = px.bar(
                cnt, x="ticker", y="count", color="finbert_sentiment",
                color_discrete_map=SENTIMENT_COLORS, barmode="group",
                title="Distribution FinBERT par ticker",
                labels={"count": "Articles", "ticker": "Ticker", "finbert_sentiment": "Sentiment"},
            )
            fig.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0")
            st.plotly_chart(fig, use_container_width=True)

        # Table des articles
        st.markdown("#### Articles")
        cols_show = ["ticker", "title", "textblob_sentiment", "vader_sentiment", "finbert_sentiment"]
        cols_show = [c for c in cols_show if c in df_view.columns]
        st.dataframe(df_view[cols_show].reset_index(drop=True), use_container_width=True, height=400)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — Comparaison des modèles (sur données yfinance)
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Comparaison des modèles sur données réelles")

    if df_live is None or df_live.empty:
        st.info("Aucune donnée. Lancez `05_yfinance.ipynb` d'abord.")
    else:
        df_view = df_live[df_live["ticker"].isin(selected)] if selected else df_live

        models = {
            "TextBlob": "textblob_sentiment",
            "VADER":    "vader_sentiment",
            "FinBERT":  "finbert_sentiment",
        }

        # ── Distribution par modèle ──────────────────────────────────────
        st.markdown("#### Distribution par modèle (%)")

        dist_rows = []
        for model, col in models.items():
            if col in df_view.columns:
                for sentiment, pct in df_view[col].value_counts(normalize=True).mul(100).round(1).items():
                    dist_rows.append({"Modèle": model, "Sentiment": sentiment, "%": pct})

        df_dist = pd.DataFrame(dist_rows)
        fig2 = px.bar(
            df_dist, x="Modèle", y="%", color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS, barmode="group",
            title="Distribution du sentiment par modèle",
        )
        fig2.update_layout(plot_bgcolor="#0f1117", paper_bgcolor="#0f1117", font_color="#e2e8f0")
        st.plotly_chart(fig2, use_container_width=True)

        st.divider()

        # ── Taux d'accord ────────────────────────────────────────────────
        st.markdown("#### Taux d'accord entre modèles")

        cols_sent = [c for c in models.values() if c in df_view.columns]
        if len(cols_sent) == 3:
            tb, vd, fb = cols_sent

            accord_total = (
                (df_view[tb] == df_view[vd]) &
                (df_view[vd] == df_view[fb])
            ).mean() * 100

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Accord unanime (3/3)",      f"{accord_total:.1f}%")
            a2.metric("TextBlob vs VADER",          f"{(df_view[tb]==df_view[vd]).mean()*100:.1f}%")
            a3.metric("TextBlob vs FinBERT",        f"{(df_view[tb]==df_view[fb]).mean()*100:.1f}%")
            a4.metric("VADER vs FinBERT",           f"{(df_view[vd]==df_view[fb]).mean()*100:.1f}%")

        st.divider()

        # ── Matrices de croisement ───────────────────────────────────────
        st.markdown("#### Matrices de croisement")

        col_left, col_right = st.columns(2)

        with col_left:
            if "vader_sentiment" in df_view.columns and "finbert_sentiment" in df_view.columns:
                cross_vf = pd.crosstab(df_view["vader_sentiment"], df_view["finbert_sentiment"])
                fig3 = px.imshow(
                    cross_vf, text_auto=True, color_continuous_scale="Blues",
                    title="VADER vs FinBERT",
                    labels={"x": "FinBERT", "y": "VADER", "color": "Articles"},
                )
                fig3.update_layout(paper_bgcolor="#0f1117", font_color="#e2e8f0")
                st.plotly_chart(fig3, use_container_width=True)

        with col_right:
            if "textblob_sentiment" in df_view.columns and "finbert_sentiment" in df_view.columns:
                cross_tf = pd.crosstab(df_view["textblob_sentiment"], df_view["finbert_sentiment"])
                fig4 = px.imshow(
                    cross_tf, text_auto=True, color_continuous_scale="Greens",
                    title="TextBlob vs FinBERT",
                    labels={"x": "FinBERT", "y": "TextBlob", "color": "Articles"},
                )
                fig4.update_layout(paper_bgcolor="#0f1117", font_color="#e2e8f0")
                st.plotly_chart(fig4, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — Métriques sur datasets labellisés
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Tableau comparatif — PhraseBank & Twitter")

    if df_cmp is None:
        st.info("Fichier `comparison_table.csv` introuvable. Lancez `04_evaluation.ipynb`.")
    else:
        st.dataframe(df_cmp, use_container_width=True)
        st.divider()

        fig5 = px.bar(
            df_cmp, x="Modèle", y="Accuracy", color="Dataset",
            barmode="group", text_auto=".3f",
            color_discrete_sequence=["#3b82f6", "#f59e0b"],
            title="Accuracy par modèle et dataset",
        )
        fig5.update_traces(textposition="outside")
        fig5.update_layout(
            plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
            font_color="#e2e8f0", yaxis_range=[0, 1.1],
        )
        st.plotly_chart(fig5, use_container_width=True)

        fig6 = px.bar(
            df_cmp, x="Modèle", y="F1 macro", color="Dataset",
            barmode="group", text_auto=".3f",
            color_discrete_sequence=["#3b82f6", "#f59e0b"],
            title="F1 macro par modèle et dataset",
        )
        fig6.update_traces(textposition="outside")
        fig6.update_layout(
            plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
            font_color="#e2e8f0", yaxis_range=[0, 1.1],
        )
        st.plotly_chart(fig6, use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — Benchmark
# ════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Benchmark de vitesse d'inférence")

    if bm is None:
        st.info("Fichier `benchmark.json` introuvable. Lancez `03_models.ipynb`.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("TextBlob (CPU)", f"{bm['textblob_seconds']}s")
        c2.metric("VADER (CPU)",    f"{bm['vader_seconds']}s")
        c3.metric("FinBERT (CPU)",  f"{bm['finbert_cpu_seconds']}s")

        if bm.get("finbert_gpu_seconds"):
            speedup = round(bm["finbert_cpu_seconds"] / bm["finbert_gpu_seconds"], 1)
            st.metric("FinBERT (GPU)", f"{bm['finbert_gpu_seconds']}s", delta=f"×{speedup} vs CPU")

        modeles = ["TextBlob", "VADER", "FinBERT CPU"]
        temps   = [bm["textblob_seconds"], bm["vader_seconds"], bm["finbert_cpu_seconds"]]
        colors  = ["#22c55e", "#f59e0b", "#3b82f6"]

        if bm.get("finbert_gpu_seconds"):
            modeles.append("FinBERT GPU")
            temps.append(bm["finbert_gpu_seconds"])
            colors.append("#a855f7")

        fig7 = go.Figure(go.Bar(
            x=modeles, y=temps,
            marker_color=colors,
            text=[f"{t:.1f}s" for t in temps],
            textposition="outside",
        ))
        fig7.update_layout(
            title="Temps total d'inférence (PhraseBank + Twitter)",
            yaxis_title="Secondes",
            plot_bgcolor="#0f1117", paper_bgcolor="#0f1117",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig7, use_container_width=True)

        if bm.get("finbert_gpu_seconds"):
            st.success(f"🚀 Accélération GPU : ×{speedup} vs CPU pour FinBERT")
        else:
            st.info("GPU non renseigné. Remplissez `finbert_gpu_seconds` dans `benchmark.json` après Colab.")