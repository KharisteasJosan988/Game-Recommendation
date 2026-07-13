import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="Game Recommendation System", page_icon="🎮", layout="centered")


@st.cache_data
def load_data():
    df = pd.read_csv("games_sample.csv")
    return df


@st.cache_resource
def build_model(df):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["combined"])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df["name"]).drop_duplicates()
    return cosine_sim, indices


def recommend(game_title, df, cosine_sim, indices, n=5):
    if game_title not in indices:
        return None
    idx = indices[game_title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : n + 1]
    game_indices = [i[0] for i in sim_scores]
    scores = [i[1] for i in sim_scores]
    result = df.iloc[game_indices].copy()
    result["similarity"] = scores
    return result


df = load_data()
cosine_sim, indices = build_model(df)

st.title("🎮 Game Recommendation System")
st.markdown(
    "Sistem rekomendasi game berbasis **content-based filtering** — "
    "menggunakan **TF-IDF Vectorization** dan **Cosine Similarity** "
    "untuk mencari game dengan genre & kategori paling mirip."
)

st.divider()

game_list = sorted(df["name"].unique().tolist())
selected_game = st.selectbox("Pilih game favoritmu:", game_list, index=game_list.index("Counter-Strike") if "Counter-Strike" in game_list else 0)

n_recs = st.slider("Jumlah rekomendasi:", min_value=3, max_value=10, value=5)

if st.button("Cari rekomendasi", type="primary"):
    with st.spinner("Menghitung kemiripan..."):
        result = recommend(selected_game, df, cosine_sim, indices, n=n_recs)

    if result is None:
        st.error("Game tidak ditemukan di dataset sample.")
    else:
        st.subheader(f"Game mirip dengan '{selected_game}'")

        selected_row = df[df["name"] == selected_game].iloc[0]
        with st.expander("Detail game yang dipilih"):
            st.write(f"**Genre:** {selected_row['genres']}")
            st.write(f"**Kategori:** {selected_row['categories']}")
            st.write(f"**Tags:** {selected_row['steamspy_tags']}")

        for _, row in result.iterrows():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{row['name']}**")
                st.caption(f"Genre: {row['genres']}")
                st.caption(f"Kategori: {row['categories']}")
            with col2:
                st.metric("Kemiripan", f"{row['similarity']:.2f}")
            st.divider()

st.caption(
    "Dataset: Steam Store Games (27,000+ game, disampling menjadi 2,000 untuk demo). "
    "Model: TF-IDF + Cosine Similarity dari kolom genre & kategori."
)
