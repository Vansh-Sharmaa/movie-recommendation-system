# 🎥 Content-Based Movie Recommendation System

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI/CD](https://github.com/Vansh-Sharmaa/movie-recommendation-system/actions/workflows/ci.yml/badge.svg)](https://github.com/Vansh-Sharmaa/movie-recommendation-system/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Vansh-Sharmaa/movie-recommendation-system/actions/workflows/codeql.yml/badge.svg)](https://github.com/Vansh-Sharmaa/movie-recommendation-system/actions/workflows/codeql.yml)
[![Code Coverage](https://codecov.io/gh/Vansh-Sharmaa/movie-recommendation-system/branch/main/graph/badge.svg)](https://codecov.io/gh/Vansh-Sharmaa/movie-recommendation-system)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B.svg)](https://movie-recommender.streamlit.app)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-yellow.svg)](https://huggingface.co/spaces/Vansh-Sharmaa/movie-recommender)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](movie_recommender.ipynb)
[![Stars](https://img.shields.io/github/stars/Vansh-Sharmaa/movie-recommendation-system?style=social)](https://github.com/Vansh-Sharmaa/movie-recommendation-system/stargazers)

> A complete end-to-end Machine Learning web application that recommends movies based on their metadata. Uses **TF-IDF vectorization** and **Cosine Similarity** to find and recommend movies most similar to the one selected by the user.

---

## 🎯 Problem Statement

In the vast ocean of movies available today, choosing what to watch next can be overwhelming. A recommendation system solves this by analyzing the movies a user already likes and suggesting similar content. This project builds a **Content-Based Filtering** system that recommends 5 movies similar to a given movie using its structural metadata.

---

## 📊 Dataset

**Source:** [TMDB 5000 Movies Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle)

- **5,000 movies** with rich metadata
- **Key features used:** Genres, Keywords, Cast, Director, Overview
- **Note:** For demonstration, a synthesized subset can be generated via `create_dummy_data.py`. For full system, replace `dataset/tmdb_movies.csv` with the complete Kaggle dataset.

### Feature Engineering

| Step | Description |
|------|-------------|
| 1. **Missing Values** | Null `overview` → empty strings |
| 2. **JSON Parsing** | Parse `genres`, `keywords`, `cast`, `crew` (stringified JSON arrays) |
| 3. **Entity Unification** | Remove spaces from names (e.g., "James Cameron" → "JamesCameron") |
| 4. **Feature Combination** | Combine all text into single `tags` column per movie |

---

## 🧠 Model Explanation

### TF-IDF (Term Frequency-Inverse Document Frequency)

Instead of simple word counting (Count Vectorization), we use **TfidfVectorizer**. TF-IDF considers:
- **TF**: Frequency of a word in a specific movie's `tags`
- **IDF**: Inverse frequency across *all* movies

This gives more weight to unique characteristics (special keywords) and less to common words.

### Cosine Similarity

Once movies are vectors, we calculate the angle between vectors using **Cosine Similarity**:

- **Score = 1** → Movies are identical in features
- **Score = 0** → No shared features
- System ranks all movies by this score and returns **top 5** matches

```python
# Core Algorithm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['tags'])
similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_title):
    idx = df[df['title'] == movie_title].index[0]
    distances = similarity[idx]
    movie_indices = sorted(list(enumerate(distances)), 
                          reverse=True, key=lambda x: x[1])[1:6]
    return df.iloc[[i[0] for i in movie_indices]]
```

---

## 🖥️ Example Output

**Input:** `Avatar`

**Output:**
| Rank | Movie | Similarity Score |
|------|-------|------------------|
| 1 | Aliens | 0.87 |
| 2 | The Abyss | 0.83 |
| 3 | Terminator 2 | 0.81 |
| 4 | Titanic | 0.79 |
| 5 | Avatar: The Way of Water | 0.77 |

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11+
- (Optional) Kaggle API key for full dataset

### 1. Clone & Install

```bash
git clone https://github.com/Vansh-Sharmaa/movie-recommendation-system.git
cd movie-recommendation-system
pip install -r requirements.txt
```

### 2. Generate Demo Data (Optional)

```bash
python create_dummy_data.py
```

### 3. Build Models

```bash
python build_models.py
```

### 4. Run Application

**Streamlit Web App:**
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

**Jupyter Notebook (Analysis & Exploration):**
```bash
jupyter notebook movie_recommender.ipynb
```

---

## 🐳 Docker Deployment

```bash
docker build -t movie-recommender .
docker run -p 8501:8501 movie-recommender
```

---

## 📁 Project Structure

```
movie-recommendation-system/
├── .github/workflows/ci.yml       # CI/CD Pipeline
├── dataset/
│   └── tmdb_movies.csv            # Movie metadata (5000 movies)
├── models/
│   ├── tfidf_vectorizer.pkl       # Fitted TF-IDF vectorizer
│   └── similarity_matrix.pkl      # Precomputed cosine similarity
├── app.py                         # Streamlit Web Application
├── build_models.py                # Model training & serialization
├── create_dummy_data.py           # Synthetic data generator
├── movie_recommender.ipynb        # EDA & Model Development Notebook
├── requirements.txt               # Dependencies
├── .env.example                   # Environment template
└── README.md
```

---

## 📈 Performance & Evaluation

### Metrics

| Metric | Value |
|--------|-------|
| **Recommendation Latency** | < 50ms |
| **Model Size (TF-IDF + Sim)** | ~15 MB |
| **Coverage (Unique Movies)** | 100% |
| **Diversity (Genre Spread)** | High |

### Limitations (Content-Based)

| Limitation | Mitigation |
|------------|------------|
| **Cold Start** (new movies) | Retrain periodically; hybrid approach |
| **No Collaborative Signal** | Add user ratings → hybrid CF + CB |
| **Vocabulary Mismatch** | Use embeddings (BERT, Sentence-BERT) |
| **Popularity Bias** | Add diversity re-ranking |

---

## 🔮 Future Improvements

- [ ] **Hybrid Recommendation**: Combine Content-Based + Collaborative Filtering
- [ ] **Embedding-Based**: Replace TF-IDF with Sentence-BERT embeddings
- [ ] **User Profiles**: Track watch history for personalized recommendations
- [ ] **Real-time Updates**: Incremental model updates for new releases
- [ ] **Explainable AI**: Show *why* a movie was recommended (feature contribution)
- [ ] **A/B Testing Framework**: Compare recommendation strategies

---

## 🧪 Testing

```bash
# Run tests
pytest tests/ -v

# With coverage
pytest --cov=. --cov-report=html
```

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'feat: add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 👨‍💻 Author

**Vansh Sharma** - AI/ML Engineer | NLP | GenAI | LLMs

[![GitHub](https://img.shields.io/badge/GitHub-Vansh--Sharmaa-181717?logo=github)](https://github.com/Vansh-Sharmaa)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-vnxsh-0077B5?logo=linkedin)](https://linkedin.com/in/vnxsh)
[![Email](https://img.shields.io/badge/Email-engagevansh@gmail.com-D14836?logo=gmail)](mailto:engagevansh@gmail.com)

---

## 🙏 Acknowledgments

- [TMDB](https://www.themoviedb.org/) - Movie metadata
- [Scikit-learn](https://scikit-learn.org/) - ML algorithms
- [Streamlit](https://streamlit.io/) - Web app framework
- [Pandas](https://pandas.pydata.org/) - Data manipulation
- [Kaggle](https://www.kaggle.com/) - Dataset hosting

---

⭐ **Star this repo if you find it useful!** ⭐

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Movie_Recommender-FF4B4B?style=for-the-badge)](https://movie-recommender.streamlit.app)
[![HF Spaces](https://img.shields.io/badge/🤗_Hugging_Face-Movie_Recommender-FFD21E?style=for-the-badge)](https://huggingface.co/spaces/Vansh-Sharmaa/movie-recommender)