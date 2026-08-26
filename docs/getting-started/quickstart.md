# Quick Start

## Run the Web App

```bash
# Start Streamlit app
streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Use the Recommender

1. **Select** a movie from the dropdown (or type to search)
2. **Click** "Get Recommendations"
3. **View** top 5 similar movies with similarity scores

## Example Queries

Try these movies:
- `The Dark Knight` → Batman, superhero, action recommendations
- `Inception` → Sci-fi, thriller, Nolan films
- `Titanic` → Romance, drama, historical
- `The Matrix` → Sci-fi, action, cyberpunk
- `Forrest Gump` → Drama, historical, life journey

## Jupyter Notebook (Analysis)

```bash
jupyter notebook movie_recommender.ipynb
```

Explore:
- Data loading & exploration
- Feature engineering steps
- TF-IDF vectorization
- Similarity matrix computation
- Recommendation examples
- Evaluation visualizations

## CLI Usage

```bash
# Get recommendations programmatically
python -c "
from build_models import load_models, recommend
vectorizer, similarity, df = load_models()
print(recommend('The Dark Knight', df, similarity, top_k=5))
"
```

## Next Steps

- [Feature Engineering](../methodology/feature-engineering.md) — How movie features are processed
- [TF-IDF + Cosine Similarity](../methodology/tfidf-cosine.md) — Algorithm details
- [Model Training](../model-development/training.md) — Building the models
- [Deployment](../deployment/streamlit.md) — Production deployment