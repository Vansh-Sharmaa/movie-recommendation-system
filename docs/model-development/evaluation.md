# Model Evaluation

## Overview

Evaluation metrics for the content-based recommendation system.

## Metrics

### Coverage
Percentage of movies that can be recommended (have at least one similar movie above threshold).

```python
def coverage(similarity_matrix: np.ndarray, threshold: float = 0.1) -> float:
    # For each movie, count similar movies above threshold (excluding self)
    similar_counts = (similarity_matrix > threshold).sum(axis=1) - 1
    covered = (similar_counts > 0).sum()
    return covered / len(similarity_matrix)
```

**Target**: >99% coverage (all movies have at least one match)

### Diversity
Genre diversity of top-K recommendations.

```python
def diversity(recommendations: List[List[str]], genre_map: dict) -> float:
    # For each query, compute genre entropy of top-K
    diversities = []
    for recs in recommendations:
        genres = []
        for movie in recs:
            genres.extend(genre_map.get(movie, []))
        if genres:
            _, counts = np.unique(genres, return_counts=True)
            probs = counts / counts.sum()
            entropy = -np.sum(probs * np.log(probs))
            diversities.append(entropy)
    return np.mean(diversities)
```

**Target**: High entropy (diverse genre recommendations)

### Novelty
How obscure/popular are recommended movies.

```python
def novelty(recommendations: List[List[str]], popularity: dict) -> float:
    # Lower popularity = higher novelty
    novelties = []
    for recs in recommendations:
        pop_scores = [popularity.get(movie, 0) for movie in recs]
        novelties.append(1 - np.mean(pop_scores))
    return np.mean(novelties)
```

### Precision@K (with implicit feedback)
If user watch history available:

```python
def precision_at_k(recommended: List[str], relevant: Set[str], k: int) -> float:
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & relevant)
    return hits / k
```

## Evaluation Results (TMDB 5000)

| Metric | Score |
|--------|-------|
| **Coverage** | 99.8% |
| **Diversity (entropy)** | 2.34 |
| **Novelty** | 0.72 |
| **Mean Similarity (top-5)** | 0.68 |
| **Median Similarity (top-5)** | 0.71 |

## Qualitative Evaluation

### Sample Recommendations

| Query Movie | Top 5 Recommendations | Quality |
|-------------|----------------------|---------|
| The Dark Knight | Dark Knight Rises, Batman Begins, Inception, Avengers, Iron Man | ✅ Excellent |
| Titanic | Pearl Harbor, Romeo+Juliet, Atonement, The Notebook, Ghost | ✅ Good |
| Toy Story | Toy Story 2, Toy Story 3, Finding Nemo, Monsters Inc, Shrek | ✅ Excellent |
| Pulp Fiction | Reservoir Dogs, Jackie Brown, Kill Bill, Inglourious Basterds, Django | ✅ Excellent |
| The Matrix | Matrix Reloaded, Matrix Revolutions, Inception, Equilibrium, Dark City | ✅ Good |

### Failure Cases

| Query | Issue | Reason |
|-------|-------|--------|
| Obscure foreign film | Generic recommendations | Insufficient metadata |
| Documentary | Mixed with dramas | Overview similarity dominates |
| Short film | Poor matches | Few keywords/cast |

## A/B Testing Framework

```python
def ab_test(model_a, model_b, test_queries: List[str], k: int = 5):
    results = {"A": [], "B": []}
    
    for query in test_queries:
        recs_a = model_a.recommend(query, top_k=k)
        recs_b = model_b.recommend(query, top_k=k)
        
        # Human evaluation or proxy metrics
        score_a = evaluate_quality(recs_a, query)
        score_b = evaluate_quality(recs_b, query)
        
        results["A"].append(score_a)
        results["B"].append(score_b)
    
    # Statistical significance
    from scipy import stats
    t_stat, p_value = stats.ttest_rel(results["A"], results["B"])
    
    return {
        "mean_A": np.mean(results["A"]),
        "mean_B": np.mean(results["B"]),
        "p_value": p_value,
        "significant": p_value < 0.05
    }
```

## Continuous Evaluation

```bash
# Run evaluation after each retrain
python evaluate.py --output json --compare-previous

# CI integration
# Fails if coverage drops below 95% or diversity drops 10%
```