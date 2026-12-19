# ============================================
# 🎬 IMDB MOVIE RECOMMENDATION SYSTEM
# Application frontend avec Streamlit
# ============================================

import streamlit as st
import pandas as pd
import numpy as np

from io import BytesIO

from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import KNNImputer
from sklearn.neighbors import NearestNeighbors


# ============================================
# 1. CONFIGURATION DE L'APPLICATION
# ============================================

st.set_page_config(
    page_title="IMDB Movie Recommendation",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 IMDB Movie Recommendation System")

st.write(
    "Découvre des films similaires à tes films préférés "
    "grâce à un système de recommandation intelligent."
)

st.divider()


# ============================================
# 2. CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================

@st.cache_resource
def prepare_recommendation_system(file_bytes):
    """
    Charge le dataset, prépare les variables et construit
    le modèle de recommandation NearestNeighbors.
    """

    # Lire le fichier CSV
    df = pd.read_csv(BytesIO(file_bytes))

    # Vérifier les colonnes indispensables
    required_columns = [
        "Series_Title",
        "Director",
        "Star1",
        "Star2",
        "Star3",
        "Star4"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Colonnes manquantes : " + ", ".join(missing_columns)
        )

    # Supprimer les lignes sans titre de film
    df = df.dropna(subset=["Series_Title"]).copy()

    # Nettoyer les titres
    df["Series_Title"] = df["Series_Title"].astype(str).str.strip()

    # Remplacer les valeurs manquantes des variables catégorielles
    categorical_columns = [
        "Director", "Star1", "Star2", "Star3", "Star4"
    ]

    for col in categorical_columns:
        df[col] = df[col].fillna("Inconnu").astype(str)

    # ========================================
    # 3. FEATURE ENGINEERING
    # ========================================

    # Sélectionner les caractéristiques utilisées
    # pour comparer les films
    features = df[categorical_columns].copy()

    # One-Hot Encoding des réalisateurs et acteurs
    features_encoded = pd.get_dummies(
        features,
        dtype=int
    )

    # Imputation des éventuelles valeurs manquantes
    imputer = KNNImputer(
        n_neighbors=min(10, len(features_encoded))
    )

    features_imputed = imputer.fit_transform(
        features_encoded
    )

    # Normalisation des variables
    scaler = MinMaxScaler()

    features_scaled = scaler.fit_transform(
        features_imputed
    )

    # ========================================
    # 4. CONSTRUCTION DU MODÈLE
    # ========================================

    # Nombre de voisins à rechercher
    n_neighbors = min(10, len(df))

    model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="euclidean"
    )

    # Entraînement du modèle
    model.fit(features_scaled)

    return df, features_scaled, model


# ============================================
# 5. FONCTION DE RECOMMANDATION
# ============================================

def recommend_movies(movie_index, df, features, model):
    """
    Recherche les films les plus similaires au film choisi.

    La similarité est calculée à partir de la distance
    entre les caractéristiques des films.
    """

    # Récupérer les caractéristiques du film sélectionné
    selected_movie = features[movie_index].reshape(1, -1)

    # Rechercher les films les plus proches
    distances, indices = model.kneighbors(
        selected_movie,
        n_neighbors=min(6, len(df))
    )

    recommendations = []

    # Ignorer le premier résultat : le film sélectionné lui-même
    for distance, index in zip(distances[0], indices[0]):

        if index == movie_index:
            continue

        # Calcul de la similarité estimée
        similarity = 100 / (1 + distance)

        recommendations.append({
            "index": int(index),
            "similarity": similarity
        })

        # Limiter à 5 recommandations
        if len(recommendations) == 5:
            break

    return recommendations


# ============================================
# 6. AFFICHAGE DES INFORMATIONS D'UN FILM
# ============================================

def display_movie_details(movie):
    """
    Affiche les informations disponibles sur un film.
    """

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"**Année :** {movie.get('Released_Year', 'Non disponible')}")
        st.write(f"**Genre :** {movie.get('Genre', 'Non disponible')}")
        st.write(f"**Réalisateur :** {movie.get('Director', 'Non disponible')}")
        st.write(f"**Durée :** {movie.get('Runtime', 'Non disponible')}")

    with col2:
        st.write(f"**Note IMDb :** {movie.get('IMDB_Rating', 'Non disponible')}")
        st.write(f"**Acteur principal :** {movie.get('Star1', 'Non disponible')}")
        st.write(f"**Votes :** {movie.get('No_of_Votes', 'Non disponible')}")
        st.write(f"**Certification :** {movie.get('Certificate', 'Non disponible')}")


# ============================================
# 7. SIDEBAR : IMPORTER LE DATASET
# ============================================

st.sidebar.header("⚙️ Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Importer le dataset IMDB",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "👈 Importe le fichier `imdb_top_1000.csv` "
        "dans la barre latérale pour commencer."
    )

    st.stop()


# ============================================
# 8. CONSTRUIRE LE SYSTÈME
# ============================================

try:

    with st.spinner("Préparation du système de recommandation..."):

        df, features, model = prepare_recommendation_system(
            uploaded_file.getvalue()
        )

    st.sidebar.success("Dataset chargé avec succès !")

except Exception as e:

    st.error(f"Une erreur est survenue : {e}")
    st.stop()


# Vérifier qu'il existe suffisamment de films
if len(df) < 2:
    st.error("Le dataset doit contenir au moins deux films.")
    st.stop()


# ============================================
# 9. TABLEAU DE BORD
# ============================================

st.subheader("📊 Aperçu du dataset")

col1, col2, col3 = st.columns(3)

col1.metric("Nombre de films", len(df))

if "IMDB_Rating" in df.columns:
    average_rating = pd.to_numeric(
        df["IMDB_Rating"],
        errors="coerce"
    ).mean()

    col2.metric(
        "Note IMDb moyenne",
        f"{average_rating:.2f}/10" if pd.notna(average_rating) else "N/A"
    )
else:
    col2.metric("Note IMDb moyenne", "N/A")

if "Released_Year" in df.columns:
    col3.metric(
        "Années de sortie renseignées",
        df["Released_Year"].notna().sum()
    )
else:
    col3.metric("Années de sortie renseignées", "N/A")


# ============================================
# 10. EXPLORER LES FILMS
# ============================================

st.divider()

st.subheader("🍿 Explorer les films")

search = st.text_input(
    "Rechercher un film par son titre",
    placeholder="Exemple : The Dark Knight"
)

# Filtrer les films selon la recherche
if search:

    filtered_df = df[
        df["Series_Title"].str.contains(
            search,
            case=False,
            na=False
        )
    ]

else:
    filtered_df = df


st.write(f"**{len(filtered_df)} film(s) trouvé(s)**")

# Afficher quelques informations sur les films
display_columns = [
    col for col in [
        "Series_Title",
        "Released_Year",
        "Genre",
        "Director",
        "IMDB_Rating"
    ]
    if col in filtered_df.columns
]

st.dataframe(
    filtered_df[display_columns].head(20),
    use_container_width=True,
    hide_index=True
)


# ============================================
# 11. SÉLECTIONNER UN FILM
# ============================================

st.divider()

st.subheader("🎯 Obtenir des recommandations")

# Utiliser les index du dataset pour identifier chaque film
movie_options = filtered_df.index.tolist()

if len(movie_options) == 0:

    st.warning("Aucun film ne correspond à ta recherche.")

    st.stop()


selected_index = st.selectbox(
    "Choisis un film :",
    options=movie_options,
    format_func=lambda i: (
        f"{df.loc[i, 'Series_Title']}"
        + (
            f" ({df.loc[i, 'Released_Year']})"
            if "Released_Year" in df.columns
            and pd.notna(df.loc[i, "Released_Year"])
            else ""
        )
    )
)


# ============================================
# 12. AFFICHER LE FILM SÉLECTIONNÉ
# ============================================

selected_movie = df.loc[selected_index]

st.markdown("### 🎬 Film sélectionné")

st.write(f"## {selected_movie['Series_Title']}")

display_movie_details(selected_movie)


# ============================================
# 13. GÉNÉRER LES RECOMMANDATIONS
# ============================================

if st.button("✨ Trouver des films similaires", type="primary"):

    recommendations = recommend_movies(
        selected_index,
        df,
        features,
        model
    )

    st.divider()

    st.subheader("🍿 Films recommandés")

    if not recommendations:

        st.warning("Aucune recommandation disponible.")

    else:

        for i, recommendation in enumerate(recommendations, start=1):

            movie = df.loc[recommendation["index"]]

            with st.container(border=True):

                st.markdown(
                    f"### {i}. {movie['Series_Title']}"
                )

                # Afficher le niveau de similarité estimé
                st.progress(
                    min(
                        max(recommendation["similarity"] / 100, 0),
                        1
                    )
                )

                st.write(
                    f"**Similarité estimée : "
                    f"{recommendation['similarity']:.2f} %**"
                )

                display_movie_details(movie)


# ============================================
# 14. INFORMATIONS SUR LE PROJET
# ============================================

with st.expander("ℹ️ À propos du projet"):

    st.write("""
    **IMDB Movie Recommendation System**

    Ce projet utilise un système de recommandation basé
    sur le contenu (*Content-Based Filtering*).

    **Algorithmes et techniques utilisés :**

    - One-Hot Encoding
    - KNN Imputer
    - MinMaxScaler
    - NearestNeighbors

    Les films sont comparés selon leur réalisateur et
    leurs quatre acteurs principaux.

    La similarité affichée est une estimation calculée
    à partir de la distance entre les films.
    """)