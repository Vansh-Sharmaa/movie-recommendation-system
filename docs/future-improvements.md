# Future Improvements

## Roadmap

### Phase 1: Algorithm Enhancements (High Priority)

#### Hybrid Recommendation System
Combine content-based with collaborative filtering:
```python
# User-Item matrix for collaborative filtering
user_item_matrix = build_user_item_matrix(ratings_data)
cf_model = AlternatingLeastSquares(factors=64)
cf_model.fit(user_item_matrix)

# Hybrid scoring
def hybrid_recommend(user_id, movie_title, alpha=0.7):
    content_recs = content_model.recommend(movie_title)
    cf_recs = cf_model.recommend(user_id)
    return blend_recommendations(content_recs, cf_recs, alpha)
```

#### Embedding-Based Similarity
Replace TF-IDF with semantic embeddings:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
# Or fine-tuned on movie plots
embeddings = model.encode(df['overview'].tolist())
similarity = cosine_similarity(embeddings)
```

**Benefits**: Captures semantic meaning, handles synonyms, better for plot-based similarity.

#### Multi-Vector Representation
Separate vectors per feature type:
```python
# Separate similarity matrices
genre_sim = cosine_similarity(tfidf.fit_transform(df['genres_tags']))
cast_sim = cosine_similarity(tfidf.fit_transform(df['cast_tags']))
director_sim = cosine_similarity(tfidf.fit_transform(df['director_tags']))
overview_sim = cosine_similarity(tfidf.fit_transform(df['overview']))

# Weighted combination
final_sim = 0.3*genre_sim + 0.2*cast_sim + 0.2*director_sim + 0.3*overview_sim
```

### Phase 2: User Experience (Medium Priority)

#### User Profiles & History
```python
# Track user interactions
class UserProfile:
    def __init__(self, user_id):
        self.user_id = user_id
        self.watched = []
        self.liked = []
        self.disliked = []
        self.preferences = {}

# Personalized recommendations
def personalized_recommend(user_profile, candidate_movies):
    # Boost genres user likes
    # Penalize genres user dislikes
    # Consider watched history
    pass
```

#### Advanced Filtering UI
- Filter by: Year range, Genre, Rating, Runtime, Language
- Sort by: Similarity, Popularity, Release Date, Rating
- "More like this" → iterative refinement

#### Explainable Recommendations
```python
def explain_recommendation(query_movie, recommended_movie, df, tfidf):
    # Feature contribution analysis
    query_vec = tfidf.transform([df.loc[query_movie, 'tags']])
    rec_vec = tfidf.transform([df.loc[recommended_movie, 'tags']])
    
    # Top contributing features
    feature_names = tfidf.get_feature_names_out()
    contributions = query_vec.multiply(rec_vec).toarray()[0]
    top_features = feature_names[contributions.argsort()[-10:]]
    
    return {
        'shared_genres': set(query_genres) & set(rec_genres),
        'shared_cast': set(query_cast) & set(rec_cast),
        'shared_keywords': top_features.tolist()
    }
```

### Phase 3: Data & Scale (Medium Priority)

#### Live TMDB Integration
```python
import tmdbsimple as tmdb

tmdb.API_KEY = os.getenv('TMDB_API_KEY')

def fetch_latest_movies():
    discover = tmdb.Discover()
    movies = discover.movie(
        sort_by='popularity.desc',
        page=1
    )
    return process_tmdb_response(movies)

# Scheduled retraining
@schedule.every().week.do
def retrain_with_new_movies():
    new_movies = fetch_latest_movies()
    incremental_update(new_movies)
```

#### Richer Metadata
- Posters/backdrops (TMDB images API)
- Trailers (YouTube/TMDB videos)
- Credits (full cast/crew)
- Keywords (TMDB keyword API)
- Watch providers (JustWatch/TMDB)

### Phase 4: MLOps & Production (Lower Priority)

#### A/B Testing Framework
```python
class ABTest:
    def __init__(self, model_a, model_b, traffic_split=0.5):
        self.model_a = model_a
        self.model_b = model_b
        self.split = traffic_split
    
    def recommend(self, user_id, movie_title):
        if hash(user_id) % 100 < self.split * 100:
            return self.model_a.recommend(movie_title), 'A'
        return self.model_b.recommend(movie_title), 'B'
    
    def log_outcome(self, user_id, variant, clicked_movie):
        # Log to analytics DB
        pass
```

#### Model Monitoring
```python
# Drift detection
def detect_drift(current_predictions, baseline_distribution):
    # KL divergence on recommendation distributions
    # Alert if significant shift
    pass

# Performance monitoring
def monitor_metrics():
    metrics = {
        'latency_p99': get_latency_p99(),
        'recommendation_diversity': compute_diversity(),
        'click_through_rate': get_ctr(),
        'coverage': compute_coverage()
    }
    push_to_prometheus(metrics)
```

#### Automated Retraining Pipeline
```yaml
# .github/workflows/retrain.yml
on:
  schedule:
    - cron: '0 2 * * 0'  # Weekly Sunday 2AM
  workflow_dispatch:

jobs:
  retrain:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Fetch new data
        run: python scripts/fetch_tmdb.py
      - name: Retrain models
        run: python build_models.py
      - name: Evaluate
        run: python evaluate.py --compare-previous
      - name: Deploy if better
        if: ${{ steps.eval.outputs.improved == 'true' }}
        run: ./deploy.sh
```

### Phase 5: Advanced Features (Research)

#### Session-Based Recommendations
- Track current session behavior
- Adapt recommendations in real-time
- "Because you're looking at X..."

#### Multi-Modal Recommendations
- Combine text + image (movie posters)
- CLIP embeddings for visual similarity
- Audio features (soundtrack analysis)

#### Context-Aware Recommendations
- Time of day (morning vs evening mood)
- Season/holiday (Christmas movies in December)
- Trending/popular now
- Social signals (what friends watch)

#### Diversity & Serendipity
```python
def diversified_recommend(query_movie, candidates, k=5, lambda_div=0.5):
    # Maximal Marginal Relevance (MMR)
    selected = []
    for _ in range(k):
        best = None
        best_score = -1
        for cand in candidates:
            relevance = similarity(query_movie, cand)
            diversity = min(similarity(cand, s) for s in selected) if selected else 1
            score = lambda_div * relevance - (1 - lambda_div) * diversity
            if score > best_score:
                best_score = score
                best = cand
        selected.append(best)
        candidates.remove(best)
    return selected
```

## Implementation Priority Matrix

| Improvement | Impact | Effort | Priority |
|-------------|--------|--------|----------|
| Embedding-based similarity | High | Medium | 🔴 P1 |
| Hybrid CF + CB | High | High | 🔴 P1 |
| User profiles | High | Medium | 🟠 P2 |
| Explainable recs | Medium | Low | 🟠 P2 |
| Live TMDB sync | Medium | Medium | 🟠 P2 |
| A/B testing | Medium | High | 🟡 P3 |
| Auto-retrain pipeline | Medium | High | 🟡 P3 |
| Multi-modal (posters) | Low | High | 🟢 P4 |
| Context-aware | Low | High | 🟢 P4 |

## Quick Wins (Do This Week)

1. ✅ Add genre/year filters to Streamlit UI
2. ✅ Show similarity score breakdown
3. ✅ Add "Surprise me" random recommendation
4. ✅ Cache model loading with `@st.cache_resource`
5. ✅ Add loading spinners for better UX
6. ✅ Mobile-responsive layout improvements