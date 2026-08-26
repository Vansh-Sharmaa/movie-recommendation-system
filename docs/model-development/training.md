# Model Training

## Overview

The training process builds two serialized artifacts:
1. **TF-IDF Vectorizer** — Fitted on movie tags
2. **Cosine Similarity Matrix** — Precomputed pairwise similarities

## Training Script

```bash
python build_models.py
```

## Step-by-Step Process

```python
# build_models.py
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train():
    # 1. Load data
    df = pd.read_csv('dataset/tmdb_movies.csv')
    
    # 2. Feature engineering (see methodology)
    df = clean_data(df)
    df['genres'] = df['genres'].apply(parse_json_column)
    df['keywords'] = df['keywords'].apply(parse_json_column)
    df['cast'] = df['cast'].apply(lambda x: parse_json_column(x)[:3])
    df['crew'] = df['crew'].apply(extract_director)
    
    # Entity unification
    for col in ['genres', 'keywords', 'cast', 'crew']:
        df[col] = df[col].apply(unify_entities)
    
    # Create tags
    df['tags'] = df.apply(create_tags, axis=1)
    
    # 3. TF-IDF Vectorization
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )
    
    tfidf_matrix = tfidf.fit_transform(df['tags'])
    
    # 4. Cosine Similarity
    similarity_matrix = cosine_similarity(tfidf_matrix)
    
    # 5. Save artifacts
    save_artifacts(tfidf, similarity_matrix, df)
    
    return tfidf, similarity_matrix, df

def save_artifacts(tfidf, similarity, df):
    # Create models directory
    import os
    os.makedirs('models', exist_ok=True)
    
    # Save vectorizer
    with open('models/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    
    # Save similarity matrix
    with open('models/similarity_matrix.pkl', 'wb') as f:
        pickle.dump(similarity, f)
    
    # Save processed dataframe (for recommendations)
    df.to_pickle('models/movies_processed.pkl')
    
    print("Models saved to models/")

def load_models():
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('models/similarity_matrix.pkl', 'rb') as f:
        similarity = pickle.load(f)
    df = pd.read_pickle('models/movies_processed.pkl')
    return tfidf, similarity, df
```

## Artifacts

| File | Description | Size |
|------|-------------|------|
| `tfidf_vectorizer.pkl` | Fitted TF-IDF vectorizer | ~5 MB |
| `similarity_matrix.pkl` | 5000×5000 similarity matrix | ~100 MB |
| `movies_processed.pkl` | Processed DataFrame with tags | ~10 MB |

## Incremental Updates

For adding new movies without full retrain:

```python
def update_with_new_movies(new_movies: pd.DataFrame):
    tfidf, similarity, df = load_models()
    
    # Process new movies
    new_movies = process_new_movies(new_movies)
    
    # Transform with existing vectorizer
    new_tfidf = tfidf.transform(new_movies['tags'])
    
    # Compute similarity with existing
    new_similarity = cosine_similarity(new_tfidf, tfidf.transform(df['tags']))
    
    # Append to matrices (requires sparse matrix operations)
    # For simplicity, full retrain recommended for <100 new movies
```

## Performance

| Step | Time (5000 movies) |
|------|-------------------|
| Data loading & cleaning | ~2 sec |
| Feature engineering | ~3 sec |
| TF-IDF fit_transform | ~8 sec |
| Cosine similarity | ~15 sec |
| Serialization | ~3 sec |
| **Total** | **~31 sec** |

## Verification

```python
# Quick test after training
tfidf, similarity, df = load_models()

# Test recommendation
recs = recommend('The Dark Knight', df, similarity, top_k=5)
for r in recs:
    print(f"{r['title']}: {r['similarity_score']}")
```