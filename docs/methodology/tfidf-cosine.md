# TF-IDF + Cosine Similarity

## Overview

The recommendation engine uses **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization combined with **Cosine Similarity** to find movies with similar content profiles.

## TF-IDF Vectorization

### Why TF-IDF over Count Vectorization?

| Aspect | Count Vectorizer | TF-IDF Vectorizer |
|--------|------------------|-------------------|
| Common words | High weight | Low weight (IDF penalty) |
| Rare/distinctive words | Low weight | High weight (IDF boost) |
| "the", "and", "a" | Dominate vectors | Suppressed |
| "Batman", "Inception" | Equal to common words | Boosted |

### Formula

```
TF-IDF(t, d) = TF(t, d) × IDF(t)

TF(t, d) = count(t in d) / total_terms(d)
IDF(t) = log(N / df(t)) + 1  (smooth IDF)
```

Where:
- `t` = term
- `d` = document (movie tags)
- `N` = total documents (5000 movies)
- `df(t)` = documents containing term `t`

### Implementation

```python
# build_models.py
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=5000,      # Vocabulary size
    stop_words='english',   # Remove English stop words
    ngram_range=(1, 2),     # Unigrams + bigrams
    min_df=2,               # Ignore terms in <2 docs
    max_df=0.95,            # Ignore terms in >95% docs
    sublinear_tf=True       # Use log(1+TF) instead of TF
)

tfidf_matrix = tfidf.fit_transform(df['tags'])
```

### Parameters Explained

| Parameter | Value | Reason |
|-----------|-------|--------|
| `max_features` | 5000 | Balance detail vs performance |
| `stop_words` | 'english' | Remove "the", "and", etc. |
| `ngram_range` | (1, 2) | Capture "science fiction" as phrase |
| `min_df` | 2 | Remove typos/unique noise |
| `max_df` | 0.95 | Remove near-universal terms |
| `sublinear_tf` | True | Dampen high frequency impact |

## Cosine Similarity

### Why Cosine Similarity?

- **Magnitude invariant**: Longer documents don't dominate
- **Angle-based**: Measures direction, not length
- **Range [0, 1]**: 1 = identical, 0 = orthogonal
- **Efficient**: Optimized in scikit-learn

### Formula

```
cosine_sim(A, B) = (A · B) / (||A|| × ||B||)

= Σ(A_i × B_i) / √(ΣA_i²) × √(ΣB_i²)
```

### Implementation

```python
# build_models.py
from sklearn.metrics.pairwise import cosine_similarity

# Compute full similarity matrix (5000 × 5000)
similarity_matrix = cosine_similarity(tfidf_matrix)

# Result: similarity_matrix[i][j] = similarity between movie i and j
# Diagonal = 1.0 (self-similarity)
# Symmetric: similarity[i][j] == similarity[j][i]
```

### Memory Considerations

| Matrix | Shape | Size (float32) |
|--------|-------|----------------|
| TF-IDF | 5000 × 5000 | ~100 MB |
| Similarity | 5000 × 5000 | ~100 MB |
| **Total** | | **~200 MB** |

For production, consider:
- **Sparse storage** for TF-IDF (already sparse)
- **Approximate Nearest Neighbors** (FAISS, Annoy) for similarity
- **Sharding** by genre clusters

## Recommendation Function

```python
def recommend(movie_title: str, df: pd.DataFrame, similarity: np.ndarray, top_k: int = 5) -> List[dict]:
    # 1. Find movie index
    idx = df[df['title'] == movie_title].index[0]
    
    # 2. Get similarity scores for this movie
    sim_scores = list(enumerate(similarity[idx]))
    
    # 3. Sort by similarity (descending), exclude self
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_k+1]
    
    # 4. Return movie details
    recommendations = []
    for i, score in sim_scores:
        recommendations.append({
            'title': df.iloc[i]['title'],
            'genres': df.iloc[i]['genres'],
            'similarity_score': round(score, 4),
            'overview': df.iloc[i]['overview'][:200] + '...'
        })
    
    return recommendations
```

## Example Output

**Query:** `The Dark Knight`

| Rank | Movie | Score | Shared Features |
|------|-------|-------|-----------------|
| 1 | The Dark Knight Rises | 0.89 | Batman, ChristopherNolan, Action, Superhero |
| 2 | Batman Begins | 0.87 | Batman, ChristopherNolan, Action, ChristianBale |
| 3 | Inception | 0.76 | ChristopherNolan, ScienceFiction, Thriller |
| 4 | The Avengers | 0.72 | Superhero, Action, Marvel |
| 5 | Iron Man | 0.69 | Superhero, Action, RobertDowneyJr |

## Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **Vocabulary mismatch** | "car" vs "automobile" = different | Use embeddings (BERT, Sentence-BERT) |
| **No semantic understanding** | "funny" ≠ "comedy" genre | Hybrid with genre metadata |
| **Popularity bias** | Popular movies match more | Add popularity penalty |
| **Cold start** | New movies need retraining | Incremental updates |
| **Single vector per movie** | Can't capture multiple aspects | Multi-vector (per feature) |

## Extensions

### Weighted Cosine Similarity
```python
# Boost genre match importance
genre_weight = 2.0
keyword_weight = 1.5
cast_weight = 1.0

# Compute per-feature similarity and combine
```

### Hybrid with Collaborative Filtering
```python
# Combine content-based + user-based CF
final_score = α × content_sim + (1-α) × cf_sim
```

### Embedding-Based Similarity
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(df['tags'].tolist())
similarity = cosine_similarity(embeddings)
```