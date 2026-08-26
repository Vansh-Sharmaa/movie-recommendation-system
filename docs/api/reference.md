# API Reference

## Main Entry Points

### `app.py` — Streamlit Web Application
```bash
streamlit run app.py [--server.port PORT] [--server.address ADDR]
```

### `build_models.py` — Model Training Script
```bash
python build_models.py
```

### `movie_recommender.ipynb` — Jupyter Notebook
```bash
jupyter notebook movie_recommender.ipynb
```

## Core Functions

### `build_models.py`

#### `clean_data(df: pd.DataFrame) -> pd.DataFrame`
Handle missing values in DataFrame.

#### `parse_json_column(text: str) -> List[str]`
Parse stringified JSON array to list of names.

#### `extract_director(text: str) -> str`
Extract director name from crew JSON.

#### `unify_entities(names: List[str]) -> List[str]`
Remove spaces from multi-word entities.

#### `create_tags(row: pd.Series) -> str`
Combine features into weighted tags string.

#### `train() -> Tuple[tfidf, similarity, df]`
Full training pipeline.

#### `save_artifacts(tfidf, similarity, df)`
Save model artifacts to `models/`.

#### `load_models() -> Tuple[tfidf, similarity, df]`
Load model artifacts from `models/`.

### `app.py`

#### `recommend(movie_title: str, df, similarity, top_k: int = 5) -> List[dict]`
Get top-K similar movies.

**Returns:** List of dicts with `title`, `genres`, `similarity_score`, `overview`

#### `main()`
Streamlit app entry point.

## Data Classes

### Movie DataFrame Columns

| Column | Type | Description |
|--------|------|-------------|
| `title` | str | Movie title |
| `genres` | List[str] | Genre names (unified) |
| `keywords` | List[str] | Keyword names (unified) |
| `cast` | List[str] | Top 3 actor names (unified) |
| `director` | str | Director name (unified) |
| `overview` | str | Plot summary |
| `tags` | str | Combined weighted features |

### Model Artifacts

#### `tfidf_vectorizer.pkl`
```python
# Fitted TfidfVectorizer
tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
tfidf.vocabulary_  # term -> index
tfidf.idf_  # IDF values
tfidf.transform(["text"])  # Transform new text
```

#### `similarity_matrix.pkl`
```python
# Dense numpy array (5000, 5000)
similarity = pickle.load(open('models/similarity_matrix.pkl', 'rb'))
similarity[i][j]  # Cosine similarity between movie i and j
similarity.shape  # (5000, 5000)
```

#### `movies_processed.pkl`
```python
# Processed DataFrame with all features
df = pd.read_pickle('models/movies_processed.pkl')
```

## Recommendation Function

```python
def recommend(movie_title: str, df: pd.DataFrame, similarity: np.ndarray, top_k: int = 5) -> List[dict]:
    """
    Get top-K similar movies.
    
    Args:
        movie_title: Exact movie title from dataset
        df: Processed movies DataFrame
        similarity: Cosine similarity matrix
        top_k: Number of recommendations
    
    Returns:
        List of dicts with keys:
        - title: Movie title
        - genres: List of genres
        - similarity_score: Cosine similarity (0-1)
        - overview: Plot summary (truncated)
    """
    idx = df[df['title'] == movie_title].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_k+1]
    
    return [{
        'title': df.iloc[i]['title'],
        'genres': df.iloc[i]['genres'],
        'similarity_score': round(score, 4),
        'overview': df.iloc[i]['overview'][:200] + '...'
    } for i, score in sim_scores]
```

## Configuration

### TF-IDF Parameters (in `build_models.py`)
```python
TFIDF_CONFIG = {
    'max_features': 5000,
    'stop_words': 'english',
    'ngram_range': (1, 2),
    'min_df': 2,
    'max_df': 0.95,
    'sublinear_tf': True
}
```

### Recommendation Parameters (in `app.py`)
```python
RECOMMENDATION_CONFIG = {
    'top_k': 5,
    'similarity_threshold': 0.0
}
```

## Environment Variables (`.env`)

```env
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
LOG_LEVEL=INFO
```

## Error Handling

| Error | Cause | Handling |
|-------|-------|----------|
| `KeyError: movie_title` | Movie not in dataset | Return empty list + log warning |
| `FileNotFoundError: models/` | Models not built | Auto-run `build_models.py` |
| `MemoryError` | Similarity matrix too large | Use sparse/ANN index |