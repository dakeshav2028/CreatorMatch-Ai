import re
from datetime import datetime, timezone
from collections import Counter
import pandas as pd
import numpy as np

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't",
    "down", "during", "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself",
    "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into",
    "is", "isn't", "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
    "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll", "she's",
    "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the", "their", "theirs",
    "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "whatever",
    "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "with", "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your",
    "yours", "yourself", "yourselves", "vs", "full", "video", "shorts", "official", "part", "episode"
}

CATEGORY_KEYWORDS = {
    "Tech & Gadgets": [
        "tech", "gadget", "smartphone", "phone", "unboxing", "review", "laptop", "pc",
        "camera", "hardware", "ai", "coding", "developer", "software", "app", "saas",
        "apple", "android", "macbook", "ipad", "iphone", "samsung", "gpu", "cpu", "specs",
        "technology", "setup", "audio", "headphones", "smartwatch", "processor"
    ],
    "Fintech, UPI & Investing": [
        "finance", "money", "stock", "stocks", "crypto", "bitcoin", "mutual fund", "trading",
        "invest", "investing", "investment", "ipo", "demat", "zerodha", "groww", "upi",
        "credit card", "bank", "banking", "tax", "taxes", "loan", "real estate", "savings",
        "wealth", "insurance", "salary", "fd", "sip", "portfolio", "returns"
    ],
    "EdTech & Career": [
        "course", "learn", "learning", "tutorial", "college", "exam", "study", "syllabus",
        "interview", "job", "jobs", "resume", "career", "education", "python", "skills",
        "upskill", "degree", "placement", "prep", "roadmap", "student", "masterclass",
        "certification", "books", "notes", "jee", "neet", "upsc"
    ],
    "Health, Fitness & Nutrition": [
        "fitness", "gym", "workout", "exercise", "diet", "protein", "weight loss", "fat loss",
        "muscle", "health", "supplement", "supplements", "wellness", "skincare", "nutrition",
        "yoga", "cardio", "bodybuilding", "posture", "healthy", "transformation", "meal"
    ],
    "Gaming & Esports": [
        "gaming", "game", "games", "gameplay", "stream", "gamer", "ps5", "xbox", "nintendo",
        "pc build", "gta", "minecraft", "bgmi", "pubg", "valorant", "cod", "esports",
        "walkthrough", "twitch", "live stream", "multiplayer", "fps", "mods"
    ],
    "Lifestyle, Fashion & Grooming": [
        "fashion", "outfit", "outfits", "style", "clothing", "haul", "grooming", "haircut",
        "perfume", "daily vlog", "vlog", "vlogs", "routine", "home", "decor", "shopping",
        "aesthetic", "grwm", "skincare routine", "wardrobe", "menswear", "makeup"
    ],
    "Food, Cooking & Travel": [
        "food", "recipe", "cooking", "dish", "street food", "restaurant", "travel", "trip",
        "tour", "hotel", "explore", "itinerary", "taste test", "review", "kitchen", "delicious",
        "biryani", "cafe", "resort", "backpacking", "flight", "budget travel"
    ],
    "Automobile & Mobility": [
        "car", "cars", "ev", "bike", "motorcycle", "electric vehicle", "suv", "drive",
        "ride", "mileage", "engine", "speed", "automotive", "tata", "mahindra", "maruti",
        "hyundai", "scooter", "royal enfield", "test drive"
    ],
    "Entertainment & Pop Culture": [
        "movie", "trailer", "reaction", "roast", "cinema", "bollywood", "hollywood",
        "series", "netflix", "comedy", "sketch", "drama", "actor", "actress", "standup",
        "funny", "scene", "teardown", "celebrity", "interview"
    ]
}

CPM_RANGES_INR = {
    "Fintech, UPI & Investing": (650, 1300),
    "Tech & Gadgets": (450, 900),
    "EdTech & Career": (400, 800),
    "Automobile & Mobility": (350, 750),
    "Health, Fitness & Nutrition": (300, 700),
    "Lifestyle, Fashion & Grooming": (250, 600),
    "Food, Cooking & Travel": (220, 520),
    "Gaming & Esports": (200, 480),
    "Entertainment & Pop Culture": (180, 420),
    "General": (200, 450)
}


def process_video_dataframe(raw_data: list) -> pd.DataFrame:
    """Transforms raw API video dictionary into cleaned DataFrame with engineered metrics."""
    df = pd.DataFrame(raw_data)
    if df.empty:
        return df

    # Datetime conversions
    df["published_at"] = pd.to_datetime(df["published_at"])
    df["day_of_week"] = df["published_at"].dt.day_name()
    df["hour_published"] = df["published_at"].dt.hour

    # Clean numeric metrics
    for col in ["views", "likes", "comments"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    # Engagement ratios
    safe_views = df["views"].replace(0, 1)
    df["like_ratio (%)"] = (df["likes"] / safe_views * 100).round(2)
    df["comment_ratio (%)"] = (df["comments"] / safe_views * 100).round(2)
    df["engagement_ratio (%)"] = ((df["likes"] + df["comments"]) / safe_views * 100).round(2)

    return df


def extract_keyword_performance(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Mines titles for keywords and calculates mean views for each keyword."""
    if df.empty:
        return pd.DataFrame(columns=["keyword", "frequency", "avg_views", "performance_vs_avg (%)"])

    word_views = {}
    word_counts = Counter()

    for _, row in df.iterrows():
        title = str(row.get("title", "")).lower()
        words = re.findall(r"\b[a-z0-9]+\b", title)
        filtered_words = set(
            w for w in words if w not in STOPWORDS and len(w) > 2 and not w.isdigit()
        )

        for word in filtered_words:
            word_counts[word] += 1
            if word not in word_views:
                word_views[word] = []
            word_views[word].append(row["views"])

    channel_avg_views = df["views"].mean() if not df.empty else 0
    keyword_stats = []

    # If dataset has fewer videos, lower min frequency threshold
    min_count = 2 if len(df) <= 30 else 3

    for word, count in word_counts.items():
        if count >= min_count:
            views_list = word_views[word]
            avg_views = sum(views_list) / len(views_list)
            perf = ((avg_views - channel_avg_views) / channel_avg_views * 100) if channel_avg_views > 0 else 0
            keyword_stats.append({
                "keyword": word,
                "frequency": count,
                "avg_views": round(avg_views, 2),
                "performance_vs_avg (%)": round(perf, 2)
            })

    result_df = pd.DataFrame(keyword_stats)
    if not result_df.empty:
        return result_df.sort_values(by="avg_views", ascending=False).head(top_n)
    return pd.DataFrame(columns=["keyword", "frequency", "avg_views", "performance_vs_avg (%)"])


def detect_ad_categories(df: pd.DataFrame, subtitle_text: str = "") -> dict:
    """
    Identifies primary and secondary sponsorable product categories using
    both video title keywords and sampled subtitle/transcript content.
    """
    combined_tokens = []

    if not df.empty and "title" in df.columns:
        for t in df["title"]:
            combined_tokens.extend(re.findall(r"\b[a-z0-9]+\b", str(t).lower()))

    if subtitle_text:
        combined_tokens.extend(re.findall(r"\b[a-z0-9]+\b", subtitle_text.lower()))

    token_counts = Counter(combined_tokens)
    category_scores = {}
    matched_keywords_by_cat = {}

    for cat, kws in CATEGORY_KEYWORDS.items():
        score = 0
        matched = []
        for kw in kws:
            count = token_counts.get(kw, 0)
            if count > 0:
                score += count * (2 if len(kw) > 4 else 1)
                matched.append(f"{kw} ({count})")
        category_scores[cat] = score
        matched_keywords_by_cat[cat] = matched[:5]

    sorted_cats = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)

    top_cat = sorted_cats[0][0] if sorted_cats and sorted_cats[0][1] > 0 else "General / Entertainment"
    sec_cat = sorted_cats[1][0] if len(sorted_cats) > 1 and sorted_cats[1][1] > 0 else "Lifestyle & General"

    return {
        "primary_category": top_cat,
        "secondary_category": sec_cat,
        "primary_score": sorted_cats[0][1] if sorted_cats else 0,
        "secondary_score": sorted_cats[1][1] if len(sorted_cats) > 1 else 0,
        "top_categories": [
            {
                "category": c,
                "score": s,
                "keywords": matched_keywords_by_cat.get(c, [])
            }
            for c, s in sorted_cats[:4] if s > 0
        ]
    }


def evaluate_sponsorship_eligibility(
    df: pd.DataFrame,
    channel_meta: dict,
    subtitle_text: str = ""
) -> dict:
    """
    Evaluates sponsorship readiness and assigns a "Worth It" score (0-100)
    and categorical verdict (Eligible, Borderline, Not Recommended).
    """
    if df.empty:
        return {
            "verdict": "Not Recommended",
            "score": 20,
            "badge_color": "red",
            "reasons": ["No public video uploads found to analyze."],
            "consistency_ratio": 0.0,
            "median_views": 0,
            "avg_views": 0,
            "avg_like_ratio": 0.0,
            "avg_comment_ratio": 0.0,
            "days_since_last_upload": 999
        }

    total_score = 0
    reasons = []

    # 1. View Volume and Consistency
    median_views = int(df["views"].median())
    avg_views = int(df["views"].mean())
    consistency_ratio = round(median_views / max(avg_views, 1), 2)

    # Consistency points (max 25)
    if consistency_ratio >= 0.55:
        total_score += 25
        reasons.append(f"High viewership stability (median/average ratio: {consistency_ratio:.2f}) indicates an authentic, reliable core audience.")
    elif consistency_ratio >= 0.35:
        total_score += 18
        reasons.append(f"Moderate viewership consistency ({consistency_ratio:.2f}). Channel has steady baseline traffic with occasional viral spikes.")
    else:
        total_score += 8
        reasons.append(f"Low consistency ratio ({consistency_ratio:.2f}) indicates performance is heavily skewed by a few viral hits rather than steady reach.")

    # 2. View Volume Baseline (max 25)
    if median_views >= 100000:
        total_score += 25
        reasons.append(f"Substantial scale: Median recent views of {median_views:,} assure broad reach for major brand campaigns.")
    elif median_views >= 25000:
        total_score += 20
        reasons.append(f"Healthy mid-tier reach: {median_views:,} median views per video, optimal for target ROI.")
    elif median_views >= 5000:
        total_score += 15
        reasons.append(f"Growing niche reach: {median_views:,} median views, suitable for targeted micro/nano sponsorship.")
    else:
        total_score += 7
        reasons.append(f"Early-stage viewership ({median_views:,} median views). Best suited for barter/affiliate deals rather than flat sponsorships.")

    # 3. Engagement Health (max 25)
    avg_like_ratio = round(df["like_ratio (%)"].mean(), 2)
    avg_comment_ratio = round(df["comment_ratio (%)"].mean(), 2)

    if avg_like_ratio >= 4.0 and avg_comment_ratio >= 0.2:
        total_score += 25
        reasons.append(f"Exceptional engagement: {avg_like_ratio}% like ratio and {avg_comment_ratio}% comment ratio reflect a deeply devoted community.")
    elif avg_like_ratio >= 2.0 or avg_comment_ratio >= 0.1:
        total_score += 18
        reasons.append(f"Standard healthy engagement: {avg_like_ratio}% likes and {avg_comment_ratio}% comments.")
    else:
        total_score += 8
        reasons.append(f"Subdued audience interaction: {avg_like_ratio}% likes, {avg_comment_ratio}% comments.")

    # 4. Upload Recency & Activity (max 15)
    most_recent = df["published_at"].max()
    now = datetime.now(timezone.utc)
    if pd.notnull(most_recent):
        if most_recent.tzinfo is None:
            most_recent = most_recent.replace(tzinfo=timezone.utc)
        days_since_last = max(0, (now - most_recent).days)
    else:
        days_since_last = 90

    if days_since_last <= 14:
        total_score += 15
        reasons.append(f"Actively publishing (last upload was {days_since_last} days ago).")
    elif days_since_last <= 35:
        total_score += 10
        reasons.append(f"Steady upload cadence (last upload was {days_since_last} days ago).")
    elif days_since_last <= 60:
        total_score += 5
        reasons.append(f"Slow cadence: Last video was published {days_since_last} days ago.")
    else:
        total_score += 0
        reasons.append(f"Warning: Channel inactive for {days_since_last} days; recent momentum may be waning.")

    # 5. Content Breadth & Subtitle Readiness (max 10)
    if subtitle_text and len(subtitle_text.split()) > 100:
        total_score += 10
        reasons.append("Rich spoken dialogue and clear topic focus detected in video transcripts.")
    else:
        total_score += 5

    total_score = min(100, max(10, total_score))

    if total_score >= 70:
        verdict = "Eligible (Worth Pitching)"
        badge_color = "green"
    elif total_score >= 48:
        verdict = "Borderline"
        badge_color = "gold"
    else:
        verdict = "Not Recommended"
        badge_color = "red"

    return {
        "verdict": verdict,
        "score": total_score,
        "badge_color": badge_color,
        "reasons": reasons,
        "consistency_ratio": consistency_ratio,
        "median_views": median_views,
        "avg_views": avg_views,
        "avg_like_ratio": avg_like_ratio,
        "avg_comment_ratio": avg_comment_ratio,
        "days_since_last_upload": days_since_last
    }


def format_inr(amount: float) -> str:
    """Formats a number into clean Indian Rupee (INR) representation with Lakhs/Crores."""
    amt = int(round(amount))
    if amt >= 10000000:
        return f"₹{amt / 10000000:.2f} Cr"
    elif amt >= 100000:
        return f"₹{amt / 100000:.2f} Lakh"
    else:
        # Standard Indian comma grouping
        s = str(amt)
        if len(s) <= 3:
            return f"₹{s}"
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        return f"₹{','.join(groups)},{last3}"


def estimate_sponsorship_costs(
    df: pd.DataFrame,
    channel_meta: dict,
    primary_category: str = "General",
    eligibility_score: int = 70
) -> dict:
    """
    Estimates approximate sponsorship pricing in Indian Rupees (₹ INR) based on
    median/average views, category CPM tier, and engagement multiplier.
    """
    if df.empty:
        return {
            "integrated_shoutout_range": ("₹0", "₹0"),
            "dedicated_video_range": ("₹0", "₹0"),
            "usage_rights_range": ("₹0", "₹0"),
            "effective_views": 0,
            "cpm_bracket_inr": (0, 0),
            "disclaimer": "Insufficient data to estimate market rates."
        }

    median_views = float(df["views"].median())
    avg_views = float(df["views"].mean())
    subs = float(channel_meta.get("subscriber_count", 0))

    # Weight towards median (70%) to neutralize viral lottery videos
    effective_views = (0.70 * median_views) + (0.30 * avg_views)
    effective_views = max(1000.0, effective_views)

    # Niche CPM bracket in INR
    cpm_min, cpm_max = CPM_RANGES_INR.get(primary_category, CPM_RANGES_INR["General"])

    # Engagement multiplier
    avg_like_ratio = float(df["like_ratio (%)"].mean())
    if avg_like_ratio >= 5.0:
        multiplier = 1.15
    elif avg_like_ratio >= 3.0:
        multiplier = 1.05
    elif avg_like_ratio < 1.5:
        multiplier = 0.85
    else:
        multiplier = 1.00

    # Eligibility bonus / discount
    if eligibility_score >= 80:
        multiplier *= 1.10
    elif eligibility_score < 45:
        multiplier *= 0.80

    # Subscriber minimum baseline floor
    if subs >= 2000000:
        min_floor = 150000
    elif subs >= 500000:
        min_floor = 60000
    elif subs >= 100000:
        min_floor = 25000
    elif subs >= 25000:
        min_floor = 8000
    else:
        min_floor = 3000

    # 1. Standard Integrated Shoutout (30s - 60s integration)
    raw_min = (effective_views / 1000.0) * cpm_min * multiplier
    raw_max = (effective_views / 1000.0) * cpm_max * multiplier

    shoutout_min = max(min_floor, int(round(raw_min, -3)))
    shoutout_max = max(int(shoutout_min * 1.35), int(round(raw_max, -3)))

    # 2. Dedicated Video (Entire 8-15 min video devoted to product)
    dedicated_min = int(round(shoutout_min * 2.6, -3))
    dedicated_max = int(round(shoutout_max * 3.6, -3))

    # 3. Usage Rights & Paid Whitelisting (30 to 90 Days digital ad usage)
    usage_min = int(round(shoutout_min * 0.35, -3))
    usage_max = int(round(shoutout_max * 0.50, -3))

    # 4. Performance Milestone recommendation
    milestone_bonus = f"₹{int(cpm_min * 0.40)} per 1,000 views exceeding {int(median_views * 1.5):,} views"

    return {
        "integrated_shoutout_raw": (shoutout_min, shoutout_max),
        "integrated_shoutout_range": (format_inr(shoutout_min), format_inr(shoutout_max)),
        "dedicated_video_raw": (dedicated_min, dedicated_max),
        "dedicated_video_range": (format_inr(dedicated_min), format_inr(dedicated_max)),
        "usage_rights_raw": (usage_min, usage_max),
        "usage_rights_range": (format_inr(usage_min), format_inr(usage_max)),
        "cpm_bracket_inr": (cpm_min, cpm_max),
        "effective_views": int(effective_views),
        "performance_bonus_benchmark": milestone_bonus,
        "disclaimer": "AI-estimated market benchmarks based on Indian creator economy CPMs, median view consistency, and category demand."
    }
