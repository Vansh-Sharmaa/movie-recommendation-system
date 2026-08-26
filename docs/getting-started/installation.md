# Installation

## Prerequisites

- Python 3.11+
- (Optional) Kaggle API key for full TMDB dataset

## Install from Source

```bash
# Clone the repository
git clone https://github.com/Vansh-Sharmaa/movie-recommendation-system.git
cd movie-recommendation-system

# Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
# Edit .env with your configuration (optional)
```

## Download Dataset

### Option 1: Use Synthetic Data (Demo)
```bash
python create_dummy_data.py
```

### Option 2: Download Full TMDB Dataset
```bash
# Install Kaggle CLI
pip install kaggle

# Configure Kaggle API (from kaggle.com/account)
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d tmdb/tmdb-movie-metadata -p dataset/
unzip dataset/tmdb-movie-metadata.zip -d dataset/
```

## Build Models

```bash
python build_models.py
```

This creates:
- `models/tfidf_vectorizer.pkl` — Fitted TF-IDF vectorizer
- `models/similarity_matrix.pkl` — Precomputed cosine similarity matrix

## Verify Installation

```bash
# Run Streamlit app
streamlit run app.py
# Open http://localhost:8501
```

## Docker Installation

```bash
# Build locally
docker build -t movie-recommender .

# Run
docker run -p 8501:8501 movie-recommender
```