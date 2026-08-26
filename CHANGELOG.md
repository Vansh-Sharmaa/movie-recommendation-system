# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-08-27

### Added
- Initial release of Content-Based Movie Recommendation System
- TF-IDF vectorization + Cosine Similarity recommendation engine
- TMDB 5000 Movies Dataset integration
- Feature engineering: JSON parsing, entity unification, tag combination
- Streamlit web application with interactive movie selection
- Jupyter Notebook for EDA and model development
- Model serialization (TF-IDF vectorizer + similarity matrix)
- Synthetic data generator for demo purposes
- Docker support for containerized deployment

### Technical Details
- **Algorithm**: Content-Based Filtering (TF-IDF + Cosine Similarity)
- **Dataset**: TMDB 5000 Movies (5,000 movies)
- **Features**: Genres, Keywords, Cast, Director, Overview
- **Vectorization**: TfidfVectorizer (max_features=5000)
- **Similarity**: Cosine Similarity (sklearn)
- **UI**: Streamlit
- **Python**: 3.11+

---

## [Unreleased]

### Planned
- [ ] Hybrid recommendation (Content-Based + Collaborative Filtering)
- [ ] Embedding-based similarity (Sentence-BERT, OpenAI embeddings)
- [ ] User profiles & watch history tracking
- [ ] Real-time incremental model updates
- [ ] Explainable recommendations (feature contribution)
- [ ] A/B testing framework for recommendation strategies
- [ ] Integration with TMDB API for live data
- [ ] Mobile-responsive UI improvements
- [ ] Movie poster/image display in recommendations
- [ ] Filter by year, genre, rating, runtime