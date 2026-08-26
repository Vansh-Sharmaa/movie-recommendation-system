# Feature Engineering

## Overview

The feature engineering pipeline transforms raw TMDB movie metadata into a unified text representation suitable for TF-IDF vectorization.

## Raw Features

The TMDB 5000 dataset provides these key columns:

| Column | Type | Description |
|--------|------|-------------|
| `genres` | Stringified JSON | Array of genre objects: `[{"id": 28, "name": "Action"}, ...]` |
| `keywords` | Stringified JSON | Array of keyword objects: `[{"id": 123, "name": "batman"}, ...]` |
| `cast` | Stringified JSON | Array of cast objects (top 50): `[{"id": 1, "name": "Christian Bale", "character": "Bruce Wayne"}, ...]` |
| `crew` | Stringified JSON | Array of crew objects (incl. director): `[{"job": "Director", "name": "Christopher Nolan"}, ...]` |
| `overview` | Text | Plot summary |

## Pipeline Stages

```mermaid
graph LR
    A[Raw CSV] --> B[Handle Missing Values]
    B --> C[Parse JSON Arrays]
    C --> D[Extract Names]
    D --> E[Entity Unification]
    E --> F[Combine Features]
    F --> G[Tags Column]
```

## Step 1: Handle Missing Values

```python
# build_models.py
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Overview: fill NaN with empty string
    df['overview'] = df['overview'].fillna('')
    
    # Other text fields: fill NaN with '[]' (empty JSON array)
    for col in ['genres', 'keywords', 'cast', 'crew']:
        df[col] = df[col].fillna('[]')
    
    return df
```

## Step 2: Parse JSON Arrays

```python
import json

def parse_json_column(text: str) -> List[str]:
    try:
        data = json.loads(text)
        return [item['name'] for item in data]
    except (json.JSONDecodeError, TypeError, KeyError):
        return []
```

Applied to:
- `genres` → List of genre names
- `keywords` → List of keyword names
- `cast` → List of actor names (top 3)
- `crew` → Director name only (job == "Director")

## Step 3: Entity Unification

**Problem:** "James Cameron" and "JamesCameron" are different tokens to TF-IDF.

**Solution:** Remove spaces from multi-word entities:

```python
def unify_entities(names: List[str]) -> List[str]:
    return [name.replace(' ', '') for name in names]

# Examples:
# "Science Fiction" → "ScienceFiction"
# "Christopher Nolan" → "ChristopherNolan"
# "New York" → "NewYork"
```

This ensures full names are treated as single tokens.

## Step 4: Combine Features

```python
def create_tags(row: pd.Series) -> str:
    tags = []
    
    # Genres (high weight - repeat 2x)
    tags.extend(row['genres'] * 2)
    
    # Keywords (high weight - repeat 2x)
    tags.extend(row['keywords'] * 2)
    
    # Cast (top 3, medium weight)
    tags.extend(row['cast'][:3])
    
    # Director (high weight - repeat 3x)
    if row['director']:
        tags.extend([row['director']] * 3)
    
    # Overview (natural language, low weight)
    tags.append(row['overview'])
    
    return ' '.join(tags)

# Apply
df['tags'] = df.apply(create_tags, axis=1)
```

## Weighting Strategy

| Feature | Repetitions | Rationale |
|---------|-------------|-----------|
| Director | 3x | Strongest style indicator |
| Genres | 2x | Core categorization |
| Keywords | 2x | Specific themes |
| Cast (top 3) | 1x | Star power |
| Overview | 1x | Natural language context |

## Result

Each movie gets a `tags` column:

```
"Action Action ScienceFiction ScienceFiction Batman Batman Superhero Superhero 
ChristianBale ChristianBale ChristopherNolan ChristopherNolan ChristopherNolan 
A billionaire playboy..."
```

This text is then fed to TF-IDF vectorization.

## Alternative: Weighted TF-IDF

For explicit weighting without repetition:

```python
from sklearn.feature_extraction.text import TfidfVectorizer

# Custom tokenizer that preserves our structure
def weighted_tokenizer(text: str) -> List[str]:
    # Parse our tagged format back to weighted tokens
    # Implementation depends on storage format
    pass

vectorizer = TfidfVectorizer(
    tokenizer=weighted_tokenizer,
    max_features=5000,
    stop_words='english'
)
```

But the repetition approach is simpler and effective for this use case.