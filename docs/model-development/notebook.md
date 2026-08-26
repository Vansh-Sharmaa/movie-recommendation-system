# Jupyter Notebook

## Overview

The `movie_recommender.ipynb` notebook contains the complete exploratory data analysis, feature engineering, model development, and evaluation workflow.

## Notebook Structure

### 1. Data Loading & Exploration
```python
# Load raw data
df = pd.read_csv('dataset/tmdb_movies.csv')

# Basic info
df.info()
df.describe()

# Missing values
df.isnull().sum()

# Sample rows
df.head()
```

### 2. Feature Exploration
```python
# Genre distribution
genres = df['genres'].apply(parse_json_column).explode()
genres.value_counts().head(20).plot(kind='bar')

# Keyword frequency
keywords = df['keywords'].apply(parse_json_column).explode()
keywords.value_counts().head(30)

# Cast analysis
cast = df['cast'].apply(lambda x: parse_json_column(x)[:3]).explode()
cast.value_counts().head(20)

# Director analysis
directors = df['crew'].apply(extract_director)
directors.value_counts().head(20)

# Overview length distribution
df['overview'].str.len().hist(bins=50)
```

### 3. Feature Engineering Pipeline
```python
# Step-by-step transformation with verification at each stage
df_clean = clean_data(df)
df_clean['genres_parsed'] = df_clean['genres'].apply(parse_json_column)
df_clean['keywords_parsed'] = df_clean['keywords'].apply(parse_json_column)
df_clean['cast_parsed'] = df_clean['cast'].apply(lambda x: parse_json_column(x)[:3])
df_clean['director'] = df_clean['crew'].apply(extract_director)

# Entity unification
for col in ['genres_parsed', 'keywords_parsed', 'cast_parsed', 'director']:
    df_clean[col] = df_clean[col].apply(unify_entities)

# Create tags
df_clean['tags'] = df_clean.apply(create_tags, axis=1)

# Verify
df_clean['tags'].head()
df_clean['tags'].str.len().describe()
```

### 4. TF-IDF Vectorization
```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

tfidf_matrix = tfidf.fit_transform(df_clean['tags'])

# Vocabulary inspection
vocab = tfidf.vocabulary_
print(f"Vocabulary size: {len(vocab)}")
print(f"Top terms by IDF: {sorted(vocab.items(), key=lambda x: tfidf.idf_[x[1]], reverse=True)[:20]}")

# Matrix properties
print(f"Matrix shape: {tfidf_matrix.shape}")
print(f"Sparsity: {1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]):.4f}")
```

### 5. Similarity Computation
```python
from sklearn.metrics.pairwise import cosine_similarity

similarity_matrix = cosine_similarity(tfidf_matrix)

# Verify properties
print(f"Shape: {similarity_matrix.shape}")
print(f"Diagonal (self-similarity): {np.diag(similarity_matrix)[:5]}")
print(f"Symmetric: {np.allclose(similarity_matrix, similarity_matrix.T)}")
print(f"Range: [{similarity_matrix.min():.4f}, {similarity_matrix.max():.4f}]")

# Sample similarities
idx = df_clean[df_clean['title'] == 'The Dark Knight'].index[0]
sim_scores = list(enumerate(similarity_matrix[idx]))
sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
for i, score in sim_scores:
    print(f"{df_clean.iloc[i]['title']}: {score:.4f}")
```

### 6. Recommendation Function
```python
def recommend(movie_title, df, similarity, top_k=5):
    idx = df[df['title'] == movie_title].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_k+1]
    
    results = []
    for i, score in sim_scores:
        results.append({
            'title': df.iloc[i]['title'],
            'genres': df.iloc[i]['genres_parsed'],
            'director': df.iloc[i]['director'],
            'similarity': score
        })
    return results

# Test multiple queries
test_movies = ['The Dark Knight', 'Inception', 'Titanic', 'Toy Story', 'Pulp Fiction']
for movie in test_movies:
    print(f"\n=== {movie} ===")
    for r in recommend(movie, df_clean, similarity_matrix):
        print(f"  {r['title']} ({r['similarity']:.4f})")
```

### 7. Evaluation & Visualization
```python
import matplotlib.pyplot as plt
import seaborn as sns

# Similarity distribution
plt.figure(figsize=(10, 6))
plt.hist(similarity_matrix.flatten(), bins=50, alpha=0.7)
plt.axvline(similarity_matrix.mean(), color='red', linestyle='--', label=f'Mean: {similarity_matrix.mean():.3f}')
plt.xlabel('Cosine Similarity')
plt.ylabel('Frequency')
plt.title('Pairwise Movie Similarity Distribution')
plt.legend()
plt.show()

# Top-K similarity heatmap for sample movies
sample_movies = ['The Dark Knight', 'Inception', 'Titanic', 'Toy Story', 'Pulp Fiction']
sample_idx = [df_clean[df_clean['title'] == m].index[0] for m in sample_movies]
sample_sim = similarity_matrix[np.ix_(sample_idx, sample_idx)]

plt.figure(figsize=(8, 6))
sns.heatmap(sample_sim, annot=True, xticklabels=sample_movies, yticklabels=sample_movies, cmap='YlOrRd')
plt.title('Sample Movie Similarities')
plt.show()

# Genre-based similarity analysis
def avg_similarity_by_genre(df, similarity, genre):
    genre_movies = df[df['genres_parsed'].apply(lambda x: genre in x)].index.tolist()
    if len(genre_movies) < 2:
        return 0
    genre_sim = similarity[np.ix_(genre_movies, genre_movies)]
    # Upper triangle (excluding diagonal)
    upper = genre_sim[np.triu_indices_from(genre_sim, k=1)]
    return upper.mean()

genres = ['Action', 'Comedy', 'Drama', 'Sci-Fi', 'Horror', 'Romance']
genre_sims = {g: avg_similarity_by_genre(df_clean, similarity_matrix, g) for g in genres}
pd.Series(genre_sims).sort_values(ascending=False).plot(kind='bar')
plt.title('Average Intra-Genre Similarity')
plt.ylabel('Cosine Similarity')
plt.show()
```

### 8. Model Persistence
```python
import pickle

# Save models
with open('models/tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf, f)

with open('models/similarity_matrix.pkl', 'wb') as f:
    pickle.dump(similarity_matrix, f)

df_clean.to_pickle('models/movies_processed.pkl')

# Verify loading
with open('models/tfidf_vectorizer.pkl', 'rb') as f:
    tfidf_loaded = pickle.load(f)

with open('models/similarity_matrix.pkl', 'rb') as f:
    sim_loaded = pickle.load(f)

df_loaded = pd.read_pickle('models/movies_processed.pkl')

# Test loaded models
print("Models loaded successfully!")
print(recommend('The Dark Knight', df_loaded, sim_loaded))
```

## Running the Notebook

```bash
# Start Jupyter
jupyter notebook movie_recommender.ipynb

# Or JupyterLab
jupyter lab movie_recommender.ipynb

# Execute all cells
# Kernel → Restart & Run All
```

## Converting to Script

```bash
# Export to Python script
jupyter nbconvert --to script movie_recommender.ipynb

# Export to HTML (for sharing)
jupyter nbconvert --to html movie_recommender.ipynb

# Export to PDF (requires LaTeX)
jupyter nbconvert --to pdf movie_recommender.ipynb
```

## Key Insights from Notebook

1. **Genre dominance**: Action, Drama, Comedy are most frequent
2. **Director signal**: Christopher Nolan, Steven Spielberg create strong similarity clusters
3. **Keyword specificity**: Unique keywords (e.g., "batman", "time travel") drive high similarity
4. **Sparsity**: TF-IDF matrix is ~99% sparse, efficient for computation
5. **Similarity distribution**: Bimodal - high for franchises/sequels, low for unrelated movies