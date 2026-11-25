# 🎯 CreatorMatch AI: YouTube Sponsorship & Creator Intelligence Platform

CreatorMatch AI is a data-driven sponsorship intelligence platform engineered for brands, growth marketers, and performance agencies. It transforms YouTube creator evaluation by pairing verified YouTube Data API v3 statistics with transcript speech NLP and Indian creator economy (₹ INR) CPM pricing models.

---

## ⚡ Core Platform Capabilities

### 1. 🤖 AI Sponsorship Chat & Multi-Channel Ranker
- **Natural Language Comparative Queries:** Compare creators side-by-side (e.g. `Compare @mkbhd and @Mrwhosetheboss for a smartwatch launch`).
- **Automatic Handle Extraction:** Extracts `@handles` and YouTube URLs directly from free-form prompt text.
- **Ranked Leaderboard (#1 to #N):** Prioritizes creators based on target category affinity, view stability, and engagement health.
- **Creative Pitch Angles:** Generates customized narrative hooks and deliverable recommendations tailored to each creator's content style.
- **Total Campaign Budget Calculator:** Estimates aggregated shortlist budgets in ₹ INR with deliverable multipliers (Dedicated videos, Whitelisting/Usage rights, and Performance bonuses).

### 2. 📊 Manual Channel & Video Sponsorship Deep-Dive
- **Granular Single-Channel Ingestion:** Analyzes up to 500 recent videos.
- **Core Safeguard Metrics:** Subscribers, total uploads, lifetime views, and sample window depth.
- **Upload Schedule Heatmap:** Plotly heatmap correlating day of the week and hour of upload with average viewership.
- **Title Keyword Multiplier:** Identifies high-performing words in video titles that drive outsized reach.
- **Sponsorship Intelligence Panel:**
  - 🛡️ **"Worth It" Eligibility Score (0–100):** Classifies channels into `Eligible (Worth Pitching)`, `Borderline`, or `Not Recommended` with clear bullet-point justifications.
  - 🏷️ **Ad Category Detection:** Identifies Primary and Secondary sponsorable product niches (Tech, Fintech, EdTech, Fitness, Gaming, Lifestyle, etc.).
  - 💰 **INR Pricing Engine:** Estimates standard 30–60s integrated shoutout fees, dedicated video pricing, and 30–90 day digital usage rights.

### 3. 📜 Subtitle & Transcript Speech NLP
- Fetches real spoken dialogue via `youtube-transcript-api` to inspect actual spoken topics.
- Falls back seamlessly to video titles and descriptions if captions are disabled or unavailable.

---

## 🚀 Quickstart & Setup Guide

### 1. Clone & Enter Project Directory
```bash
cd "youtube_analyzer"
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Populate your API keys in `.env`:
```env
YOUTUBE_API_KEY="AIzaSy..."
GEMINI_API_KEY="AIzaSy..."
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Web Application
Run either:
```bash
streamlit run app.py
```
or
```bash
streamlit run src/app.py
```

The application will be accessible at: `http://localhost:8501`.

---

## 🏗️ Codebase Architecture

```
youtube_analyzer/
├── app.py                  # Root entrypoint
├── requirements.txt        # Python package dependencies
├── .env.example            # Environment variables template
├── .env                    # Local secrets (API keys)
├── README.md               # Documentation
└── src/
    ├── __init__.py
    ├── api_client.py       # YouTube Data API v3 & Transcript Ingestion
    ├── data_processor.py   # Category Detection, Eligibility Scoring & INR Pricing
    ├── visualizer.py       # Plotly Heatmap, Keyword & Trend Charts
    ├── ai_advisor.py       # Multi-Channel Batch Scoring & Gemini LLM Advisory
    └── app.py              # Multi-Section Streamlit Web UI
```
