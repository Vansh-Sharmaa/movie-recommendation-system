# Architecture Overview

## System Design

The Movie Recommendation System follows a **batch-offline, serve-online** architecture:

```mermaid
graph TD
    A[TMDB Dataset] --> B[Data Pipeline]
    B --> C[Feature Engineering]
    C --> D[TF-IDF Vectorization]
    D --> E[Similarity Matrix]
    E --> F[Model Artifacts]
    F --> G[Streamlit App]
    G --> H[User Query]
    H --> I[Recommendation Lookup]
    I --> J[Top-K Results]
    
    style A fill:#e3f2fd
    style F fill:#f3e5f5
    style G fill:#e8f5e9
    style J fill:#e0f2f1
```

## Components

### Offline Pipeline (Build Time)

| Stage | Input | Output | Time |
|-------|-------|--------|------|
| Data Loading | `tmdb_movies.csv` | Raw DataFrame | 2s |
| Cleaning | Raw DataFrame | Clean DataFrame | 2s |
| Feature Engineering | Clean DataFrame | Tags column | 3s |
| TF-IDF Fit/Transform | Tags | TF-IDF Matrix (5000×5000) | 8s |
| Cosine Similarity | TF-IDF Matrix | Similarity Matrix (5000×5000) | 15s |
| Serialization | Models | `.pkl` files | 3s |

### Online Serving (Runtime)

| Component | Responsibility |
|-----------|----------------|
| **Model Loader** | Load pickled artifacts at startup |
| **Recommendation Engine** | Index lookup + similarity ranking |
| **Streamlit UI** | User interaction, display |
| **Cache** | Streamlit `@st.cache_data` for models |

## Data Flow

```python
# Startup (app.py)
@st.cache_data
def load_models():
    with open('models/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    with open('models/similarity_matrix.pkl', 'rb') as f:
        similarity = pickle.load(f)
    df = pd.read_pickle('models/movies_processed.pkl')
    return tfidf, similarity, df

# Query time
def recommend(movie_title, df, similarity, top_k=5):
    idx = df[df['title'] == movie_title].index[0]
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_k+1]
    return format_results(sim_scores, df)
```

## Scalability Considerations

### Current Limits
- **Movies**: 5,000 (TMDB 5000)
- **Similarity Matrix**: 5000×5000 = 25M entries (~100 MB)
- **Query Latency**: < 50 ms (pure NumPy indexing)
- **Memory**: ~200 MB total (models + DataFrame)

### Scaling Strategies

| Scale | Strategy | Complexity |
|-------|----------|------------|
| 10K movies | Full matrix (200 MB) | Low |
| 50K movies | FAISS/Annoy index | Medium |
| 100K+ movies | Approximate NN + sharding | High |
| Real-time updates | Incremental TF-IDF + ANN | High |

### Approximate Nearest Neighbors (Future)

```python
# For 100K+ movies, replace full matrix with FAISS
import faiss

# Build index
index = faiss.IndexFlatIP(dimension)  # Inner product (cosine on normalized)
index.add(tfidf_matrix.toarray().astype('float32'))

# Query
scores, indices = index.search(query_vector, k=10)
```

## Deployment Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Load Balancer                        │
└─────────────────────┬───────────────────────────────────┘
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
   ┌─────────┐   ┌─────────┐   ┌─────────┐
   │ Pod 1   │   │ Pod 2   │   │ Pod 3   │
   │ Streamlit│   │ Streamlit│   │ Streamlit│
   │ + Models │   │ + Models │   │ + Models │
   └─────────┘   └─────────┘   └─────────┘
```

- **Stateless**: Each pod loads models at startup
- **Horizontal scaling**: Add pods for throughput
- **Health checks**: `/_stcore/health` endpoint
- **Rolling updates**: Zero-downtime deployments

## Monitoring Points

| Metric | Target | Alert Threshold |
|--------|--------|-----------------|
| Startup time | < 10s | > 30s |
| Query latency (p95) | < 100ms | > 500ms |
| Memory usage | < 500MB | > 1GB |
| Error rate | 0% | > 1% |
| Uptime | 99.9% | < 99% |