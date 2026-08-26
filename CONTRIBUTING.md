# Contributing to Movie Recommendation System

Thank you for your interest in contributing!

## Code of Conduct

By participating, you agree to uphold our [Code of Conduct](CODE_OF_CONDUCT.md).

## How to Contribute

### Reporting Bugs

1. Check [existing issues](https://github.com/Vansh-Sharmaa/movie-recommendation-system/issues)
2. Create new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version)

### Suggesting Features

1. Open a [feature request issue](https://github.com/Vansh-Sharmaa/movie-recommendation-system/issues/new)
2. Describe the feature and use case
3. Explain why it would be valuable

### Pull Request Process

1. **Fork** the repository
2. **Create branch**: `git checkout -b feature/your-feature-name`
3. **Make changes** following code style
4. **Test** your changes: `pytest`
5. **Lint**: `ruff check . && black --check . && isort --check-only .`
6. **Commit**: `git commit -m 'feat: your feature description'`
7. **Push**: `git push origin feature/your-feature-name`
8. **Open PR** against `main` branch

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/movie-recommendation-system.git
cd movie-recommendation-system

# Add upstream remote
git remote add upstream https://github.com/Vansh-Sharmaa/movie-recommendation-system.git

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Code Style

- **Formatter**: Black (line length 88)
- **Import Sort**: isort (profile: black)
- **Linter**: Ruff
- **Types**: MyPy (strict mode)

Run all checks:
```bash
ruff check . --fix
black .
isort .
mypy .
pytest --cov=.
```

## Commit Messages

Follow [Conventional Commits](https://www.conventionalcommits.org/):

| Type | Description |
|------|-------------|
| `feat` | New feature |
| `fix` | Bug fix |
| `docs` | Documentation only |
| `style` | Formatting, no code change |
| `refactor` | Code restructuring |
| `test` | Adding tests |
| `chore` | Maintenance tasks |

Examples:
```
feat: add hybrid collaborative filtering
fix: handle missing movie titles
docs: update model training guide
refactor: optimize TF-IDF vectorization
```

## Model Development Guidelines

- Document feature engineering steps
- Include evaluation metrics in PR
- Test recommendation diversity
- Maintain backward compatibility with pickled models

## Release Process

Maintainers only:
1. Update version in `pyproject.toml`
2. Update `CHANGELOG.md`
3. Create git tag: `git tag v1.0.0`
4. Push tag: `git push origin v1.0.0`
5. GitHub Actions creates release automatically

## Questions?

Open a [discussion](https://github.com/Vansh-Sharmaa/movie-recommendation-system/discussions) or email engagevansh@gmail.com