# Hugging Face Spaces Deployment

## Overview

Deploy the Movie Recommender to [Hugging Face Spaces](https://huggingface.co/spaces) for free hosting with optional GPU.

## Prerequisites

1. Hugging Face account (free at [huggingface.co](https://huggingface.co))
2. GitHub repository (this one)

## Deployment Options

### Option 1: Streamlit Space (Recommended)

1. Create Space: [huggingface.co/new-space](https://huggingface.co/new-space)
2. Owner: Your username
3. Space name: `movie-recommender`
4. License: MIT
5. SDK: **Streamlit**
6. Hardware: **CPU Basic** (free)
7. Visibility: Public

### 2. Add Files

Clone and add files:
```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/movie-recommender
cd movie-recommender

# Copy your code
cp /path/to/movie-recommendation-system/* .

# Required files at root:
# - app.py (Streamlit entry)
# - requirements.txt
# - README.md (Space card)
# - models/ (pre-built models)
# - dataset/ (or dummy data)
```

### 3. Space Card (README.md)

```markdown
---
title: Movie Recommender
emoji: 🎥
colorFrom: red
colorTo: orange
sdk: streamlit
sdk_version: "1.38.0"
app_file: app.py
pinned: false
license: mit
---

# Movie Recommendation System

Content-based movie recommender using TF-IDF + Cosine Similarity on TMDB 5000 dataset.

## Features
- 5000 movies from TMDB
- TF-IDF vectorization with n-grams
- Cosine similarity recommendations
- Interactive Streamlit UI

## Usage
Select a movie → Get 5 similar recommendations
```

### 4. Requirements

Ensure `requirements.txt` at root includes:
```
streamlit>=1.38.0
scikit-learn>=1.5.0
pandas>=2.2.0
numpy>=1.26.0
matplotlib>=3.9.0
seaborn>=0.13.0
```

### 5. Models Handling

**Option A: Bundle models in repo (if < 100 MB)**
```bash
# Copy models folder
cp -r /path/to/models .
git add models/
```

**Option B: Download at runtime (recommended for large models)**
```python
# In app.py startup
import os
from huggingface_hub import hf_hub_download

if not os.path.exists("models/tfidf_vectorizer.pkl"):
    os.makedirs("models", exist_ok=True)
    hf_hub_download(
        repo_id="Vansh-Sharmaa/movie-recommender-models",
        filename="tfidf_vectorizer.pkl",
        local_dir="models"
    )
    hf_hub_download(
        repo_id="Vansh-Sharmaa/movie-recommender-models",
        filename="similarity_matrix.pkl",
        local_dir="models"
    )
    hf_hub_download(
        repo_id="Vansh-Sharmaa/movie-recommender-models",
        filename="movies_processed.pkl",
        local_dir="models"
    )
```

### 6. Push to Deploy

```bash
git add .
git commit -m "feat: deploy Movie Recommender to HF Spaces"
git push origin main
```

HF Spaces auto-builds and deploys.

## Option 2: Gradio Space (API Demo)

For a lightweight API demo:

```python
# app.py for Gradio
import gradio as gr
import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load models
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)
with open("models/similarity_matrix.pkl", "rb") as f:
    similarity = pickle.load(f)
df = pd.read_pickle("models/movies_processed.pkl")

def recommend(movie_title):
    try:
        idx = df[df['title'] == movie_title].index[0]
        sim_scores = list(enumerate(similarity[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:6]
        
        results = []
        for i, score in sim_scores:
            results.append(f"{df.iloc[i]['title']} (Score: {score:.3f})")
        return "\n".join(results)
    except:
        return "Movie not found. Try: The Dark Knight, Inception, Titanic..."

demo = gr.Interface(
    fn=recommend,
    inputs=gr.Dropdown(choices=df['title'].tolist(), label="Select Movie"),
    outputs=gr.Textbox(label="Recommendations"),
    title="🎥 Movie Recommender",
    description="Content-based recommendations using TF-IDF + Cosine Similarity"
)

demo.launch()
```

## Automatic Deployment via GitHub Actions

Add `HF_TOKEN` to GitHub secrets for auto-deploy on push.

## Custom Domain

1. Space Settings → **Custom domain**
2. CNAME: `movies.yourdomain.com` → `your-username-movie-recommender.hf.space`

## Limitations

| Limitation | Workaround |
|------------|------------|
| Free CPU only | Model is CPU-friendly |
| 16 GB RAM | Models ~150 MB, well within limit |
| Space sleeps after 1h | Ping via cron or upgrade |
| No persistent storage | Bundle models or download at startup |

## File Structure

```
movie-recommender-space/
├── app.py                 # Streamlit entry
├── requirements.txt       # Dependencies
├── README.md             # Space card (required)
├── models/               # Pre-built models (or downloaded)
│   ├── tfidf_vectorizer.pkl
│   ├── similarity_matrix.pkl
│   └── movies_processed.pkl
└── dataset/              # Optional: TMDB data
    └── tmdb_movies.csv
```