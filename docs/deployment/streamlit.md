# Streamlit Cloud Deployment

## Overview

Deploy the Movie Recommender to [Streamlit Community Cloud](https://streamlit.io/cloud) for free hosting.

## Prerequisites

1. GitHub repository (this one)
2. Streamlit account (free at [share.streamlit.io](https://share.streamlit.io))

## Deployment Steps

### 1. Push to GitHub

```bash
git add .
git commit -m "feat: prepare for Streamlit Cloud deployment"
git push origin main
```

### 2. Create Streamlit App

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **"New app"**
3. Connect GitHub account
4. Select repository: `Vansh-Sharmaa/movie-recommendation-system`
5. Branch: `main`
6. Main file path: `app.py`
7. Click **"Deploy!"**

### 3. Automatic Deployment

The GitHub Actions workflow (`.github/workflows/ci.yml`) auto-deploys on push to main:

1. Get deploy hook from Streamlit Cloud:
   - App settings → **Deploy hook** → Copy URL
2. Add to GitHub repository secrets:
   - Settings → **Secrets and variables** → **Actions** → **New repository secret**
   - Name: `STREAMLIT_DEPLOY_HOOK`
   - Value: (paste deploy hook URL)

## Limitations & Workarounds

| Limitation | Workaround |
|------------|------------|
| 1 GB RAM limit | Models fit (~100 MB similarity matrix) |
| No persistent storage | Models bundled in repo (models/ directory) |
| Sleep after inactivity | Upgrade to paid plan or use cron ping |

## Custom Domain

1. App settings → **Custom domain**
2. CNAME: `movies.yourdomain.com` → `your-app.streamlit.app`
3. HTTPS automatic

## Monitoring

- **Logs**: Dashboard → **Manage app** → **View logs**
- **Analytics**: Built-in viewer stats
- **Uptime**: 99.9% SLA