# 🎬 IMDB Movie Recommendation System

### Système de recommandation *content-based* sur le Top 1000 IMDB

Ce projet construit un moteur de recommandation de films **sans aucune donnée
utilisateur** : chaque film est décrit par un profil multi-blocs (genres, équipe,
intrigue, métadonnées, popularité) et les recommandations sont produites par
**similarité cosinus** dans cet espace.

Le livrable principal est le notebook
**[`imdb-recommender-system.ipynb`](imdb-recommender-system.ipynb)**, entièrement
exécuté : 109 cellules, 44 blocs de code, 14 figures, chaque résultat suivi de
son interprétation.

---

## 📌 Chiffres clés

| | |
|---|---|
| Films dans le catalogue | **1 000** (1920 → 2020) |
| Genres distincts | **21** |
| Réalisateurs / acteurs | **548** / **2 709** |
| Variables créées (feature engineering) | **9** |
| Blocs de features | **6** |
| Dimensions de la matrice finale | **3 359** (1,97 % de densité) |
| Configurations évaluées | **5** |
| Métriques d'évaluation | **5** (+ 2 indicateurs) |
| Temps de réponse | **0,06 ms** par film (batch 1 000 films) |

**Résultat central** : l'hybride est le seul modèle bon sur tous les axes à la
fois — **0,822** de cohérence de genre (94 % du meilleur score), **0,819** de
fidélité au réalisateur et **0,503** de diversité, là où chaque bloc isolé
excelle sur un axe et s'effondre sur les autres.

---

## 📂 Dataset

**Source** : [IMDB Dataset of Top 1000 Movies and TV Shows](https://www.kaggle.com/datasets/harshitshankhdhar/imdb-dataset-of-top-1000-movies-and-tv-shows) (Kaggle) — fichier `imdb_top_1000.csv`.

| Colonne | Description | Traitement appliqué |
|---|---|---|
| `Series_Title` | Titre | clé de recherche (non unique : 2 « Drishyam ») |
| `Released_Year` | Année | conversion en `int`, anomalie `"PG"` → 1995 (*Apollo 13*) |
| `Certificate` | Classification | harmonisation (`U/A`→`UA`, `GP`→`PG`, `16`→`R`, …), 101 manquants → `Inconnu` |
| `Runtime` | `"142 min"` | extraction de l'entier → `Runtime_min` |
| `Genre` | `"Crime, Drama"` | liste → multi-hot (21 genres) |
| `IMDB_Rating` | Note spectateurs | conservée + version bayésienne |
| `Meta_score` | Note critiques | conservée pour l'analyse (157 manquants, non imputés) |
| `No_of_Votes` | Nombre de votes | transformé en `log10` |
| `Gross` | Recettes | virgules retirées → `float`, 169 manquants imputés + indicateur |
| `Director`, `Star1`–`Star4` | Équipe | jetons one-hot (`dir:`, `act:`) normalisés par film |
| `Overview` | Résumé (~25 mots) | TF-IDF → SVD 50 dimensions |

> ⚠️ **Le dataset ne contient aucune interaction utilisateur.** Un *collaborative
> filtering* est donc impossible et l'évaluation se fait par **métriques proxy**
> de cohérence, pas par une précision de prédiction de note.

---

## 🧹 Prétraitement

1. **Typage** : `Runtime` → `int`, `Gross` → `float`, `Released_Year` → `int`
   (avec correction documentée de l'anomalie `"PG"`).
2. **Harmonisation** de la classification et des libellés de genres.
3. **Dérivés immédiats** : `Primary_genre`, `N_genres`, `Decade`.
4. **Contrôles** : `assert` sur l'absence d'année manquante et sur l'index
   positionnel, vérification qu'aucune variable de la matrice ne contient de
   valeur manquante.

---

## 🛠️ Feature engineering

| Variable | Construction | Rôle |
|---|---|---|
| `Film_age` | 2020 − année (année de référence du catalogue) | situer le film dans le temps, sans dérive |
| `Gross_missing` | indicateur binaire | distinguer une recette inconnue d'une recette nulle |
| `Gross_filled` | médiane **genre principal × décennie** (155 cas), puis médiane globale (14 cas) | recettes exploitables sans faux blockbusters |
| `Bayes_rating` | formule IMDB : `(v·R + m·C) / (v + m)`, `m` = 75ᵉ percentile des votes | corriger les notes à faible volume (σ 0,275 → 0,148) |
| `Log_votes` | `log10(No_of_Votes)` | compresser une distribution log-normale |
| `Log_gross` | `log10(Gross_filled)` | idem |
| `Stature` | moyenne des rangs percentile note / votes / recettes | rapprocher des films de même envergure |
| `Director_films` | nombre de films du réalisateur dans le catalogue | densité de carrière |
| `Cast_experience` | expérience moyenne des 4 acteurs principaux | fiabilité du signal « casting » |

**Blocs de features et pondérations** (poids = part d'influence réelle, car chaque
bloc est normalisé par ligne avant pondération) :

| Bloc | Dimensions | Poids |
|---|---|---|
| Genres (multi-hot) | 21 | **1,00** |
| Réalisateur (one-hot) | 548 | 0,70 |
| Intrigue (SVD du TF-IDF) | 50 | 0,60 |
| Numérique (calibre) | 7 | 0,50 |
| Casting (one-hot) | 2 709 | 0,40 |
| Époque + classification | 24 | 0,15 |

---

## 🤖 Modèle

Chaque film devient un vecteur creux de **3 359 dimensions**, normalisé en L2.
Les recommandations sont les plus proches voisins en **similarité cosinus**
(`NearestNeighbors(metric="cosine")`), avec :

* **justification lisible** de chaque reco : même réalisation, casting commun,
  genres partagés, intrigue proche ;
* **désambiguïsation par année** et suggestion de titres proches en cas de faute
  de frappe ;
* **score borné** : `similarité = 1 − distance cosinus`.

```python
rec = ContentRecommender(HYBRID, movies, "hybride complet")

rec.recommend("Inception", n=5)          # titre seul
rec.recommend("Drishyam", year=2015)     # titre homonyme
```

---

## 📊 Évaluation

Protocole *leave-one-out* sur les 1 000 films, `k = 10` : le film requête est
retiré de ses propres voisins, puis on mesure la cohérence des 10 recos.

| Configuration | Genres (Jaccard) | Même genre principal | Même réalisateur | Casting commun | Diversité intra-liste |
|---|---|---|---|---|---|
| Genres seuls | **0,875** | **0,870** | 0,603 | 0,071 | 0,096 |
| Équipe seuls | 0,263 | 0,244 | **1,000** | **0,404** | **0,893** |
| Texte seul | 0,271 | 0,218 | 0,094 | 0,014 | 0,529 |
| Métadonnées seules | 0,315 | 0,290 | 0,231 | 0,040 | 0,045 |
| **Hybride complet** | 0,822 | 0,827 | 0,819 | 0,069 | 0,503 |

![Comparaison des configurations](figures/fig10_evaluation.png)

**Lecture.** « Genres seuls » gagne sur les métriques de genre *par construction*
(métrique auto-réalisatrice) mais ses listes sont des quasi-doublons (diversité
0,096, similarité moyenne 0,927, et des scores de 100 % pour des films sans
rapport). « Équipe seuls » est le miroir inverse. L'**hybride** conserve 94 % de
la cohérence de genre du premier, multiplie la diversité par 5,2 et fait passer
la fidélité au réalisateur de 0,603 à 0,819 : c'est le seul compromis acceptable.

*Nuance honnête* : le casting commun a un taux de base de ~6 % pour 10 recos
aléatoires ; les 0,069 de l'hybride valent ~7 fois le hasard, mais ce bloc reste
un départageur, pas un moteur.

---

## 🎯 Exemple de recommandation

Pour *Inception* (2010) :

| # | Film | Année | Similarité |
|---|---|---|---|
| 1 | Batman Begins | 2005 | 70,6 % |
| 2 | The Dark Knight Rises | 2012 | 70,0 % |
| 3 | Interstellar | 2014 | 64,3 % |
| 4 | Captain America: The Winter Soldier | 2014 | 59,5 % |
| 5 | Mad Max: Fury Road | 2015 | 58,6 % |

![Recommandations pour Inception](figures/fig14_recommandations_inception.png)

Les trois premiers résultats sont **spécifiques** (même réalisateur, même
univers), les suivants **génériques** (blockbusters SF/Action) : le score
décroissant permet de faire la différence entre les deux.

---

## 📈 Visualisations (extraits)

| Figure | Ce qu'elle montre |
|---|---|
| `fig02` | notes IMDB écrasées (7,6–9,3, σ 0,28) vs Metascore étalé |
| `fig03` | 63 % des films après 1990 ; durée moyenne +48 % depuis 1920 |
| `fig05` | Drama dans 72 % des films ; notes moyennes identiques entre genres |
| `fig06` | évolution des genres par décennie (Drama, Action, Comedy, Animation…) |
| `fig07` | corrélations : votes ↔ recettes 0,57 ; note ↔ votes 0,49 |
| `fig09` | dimensions et poids des 6 blocs |
| `fig10` | comparaison des 5 configurations |
| `fig11` | robustesse par décennie (0,741 en 1920 → 0,866 en 2010) |
| `fig12` / `fig13` | PCA et t-SNE : Animation isolée, Action et Crime en amas distincts |

![Distribution des notes](figures/fig02_distribution_notes.png)

![Projection t-SNE de l'espace hybride](figures/fig13_tsne.png)

---

## ▶️ Lancer le projet

```bash
# 1. Environnement
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# 2. Notebook
jupyter notebook imdb-recommender-system.ipynb
```

Le notebook se lit de haut en bas et s'exécute intégralement en quelques
secondes (aucune donnée externe, aucun entraînement long). Il régénère les
figures dans `figures/`.

**Dépendances** : Python 3.12, pandas, numpy, scikit-learn, matplotlib, seaborn,
scipy (via scikit-learn).

---

## 📁 Structure du dépôt

```
imdb-recommender-system/
├── LICENSE.md
├── README.md
├── data/
│   └── imdb_top_1000.csv
├── figures/
│   ├── fig01_valeurs_manquantes.png
│   ├── fig02_distribution_notes.png
│   ├── fig03_temps.png
│   ├── fig04_popularite.png
│   ├── fig05_genres.png
│   ├── fig06_genres_decennies.png
│   ├── fig07_correlations.png
│   ├── fig08_realisateurs.png
│   ├── fig09_blocs.png
│   ├── fig10_evaluation.png
│   ├── fig11_jaccard_decennies.png
│   ├── fig12_pca.png
│   ├── fig13_tsne.png
│   └── fig14_recommandations_inception.png
├── imdb-recommender-system.ipynb
├── imdb-recommender-system.pdf
└── original/
    ├── app.py
    ├── imdb-recommender-system.ipynb
    └── requirements.txt

```

---

## ⚠️ Limites assumées

| Limite | Conséquence |
|---|---|
| **Pas de personnalisation** | deux utilisateurs reçoivent les mêmes recos pour un même film |
| **Biais de sélection** | notes toutes ≥ 7,6 : la note ne peut pas être un signal principal |
| **Suites et remakes** | *The Godfather Part III* sort devant *Part II* pour *The Godfather* : pertinent, mais redondant |
| **Déséquilibre de genres** | 72 % de drames : les genres rares ont des voisinages plus pauvres |
| **Poids choisis à la main** | aucune optimisation supervisée possible sans vérité terrain |
| **Résumés de 25 mots** | la SVD capte 18,5 % de variance : signal thématique grossier |
| **Métriques proxy** | on mesure la cohérence, pas la satisfaction |

---

## 🚀 Pistes d'amélioration

1. **Hybride contenu + collaboratif** (MovieLens, Letterboxd) : seule voie vers la personnalisation.
2. **Diversification MMR** : pénaliser les voisins trop proches entre eux.
3. **Filtres métier** : exclure les suites, filtrer par note, décennie ou durée.
4. **Poids appris** à partir de paires aimées / non aimées.
5. **Enrichissement textuel** : mots-clés TMDB, synopsis longs, embeddings de bandes-annonces.
6. **Recherche approximative** (FAISS, HNSW) au-delà de quelques millions de films.

---

## 👤 Auteur

**Alex Alkhatib**
*Projet Machine Learning — Système de recommandation IMDB*

## 📄 Licence

MIT License — Copyright (c) 2025 Alex Alkhatib (voir [`LICENSE.md`](LICENSE.md)).
