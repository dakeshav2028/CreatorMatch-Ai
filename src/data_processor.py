import re
from datetime import datetime, timezone
from collections import Counter
import pandas as pd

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
        "tour", "hotel", "explore", "itinerary", "taste test", "kitchen", "delicious",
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
        "funny", "scene", "teardown", "celebrity"
    ]
}

# Precompile regex patterns supporting both single words and multi-word phrases
_COMPILED_CATEGORY_PATTERNS = {
    cat: [(kw, re.compile(rf"\b{re.escape(kw)}\b")) for kw in kws]
    for cat, kws in CATEGORY_KEYWORDS.items()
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
    """Transforms raw API video dictionary into cleaned DataFrame with IST schedule & engagement metrics."""
    df = pd.DataFrame(raw_data)
    if df.empty:
        return df

    # Convert UTC timestamps to IST (Asia/Kolkata) for Indian market schedule insights
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    ist_times = df["published_at"].dt.tz_convert("Asia/Kolkata")
    df["day_of_week"] = ist_times.dt.day_name()
    df["hour_published"] = ist_times.dt.hour

    for col in ["views", "likes", "comments", "duration_seconds"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    if "is_short" not in df.columns:
        df["is_short"] = (df["duration_seconds"] > 0) & (df["duration_seconds"] <= 62)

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

    for title, views in zip(df["title"].fillna(""), df["views"]):
        words = re.findall(r"\b[a-z0-9]+\b", str(title).lower())
        filtered_words = {
            w for w in words if w not in STOPWORDS and len(w) > 2 and not w.isdigit()
        }
        for word in filtered_words:
            word_counts[word] += 1
            word_views.setdefault(word, []).append(views)

    channel_avg_views = df["views"].mean()
    min_count = 2 if len(df) <= 30 else 3
    keyword_stats = []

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
    """Identifies sponsorable categories using regex phrase matching across titles & transcripts."""
    titles_blob = " ".join(df["title"].astype(str).tolist()) if (not df.empty and "title" in df.columns) else ""
    # Weight titles 2x relative to transcript text so primary topic signals stay sharp
    combined_corpus = f"{titles_blob} {titles_blob} {subtitle_text}".lower()

    category_scores = {}
    matched_keywords_by_cat = {}

    for cat, patterns in _COMPILED_CATEGORY_PATTERNS.items():
        score = 0
        matched = []
        for kw, pattern in patterns:
            hits = len(pattern.findall(combined_corpus))
            if hits > 0:
                weight = 3 if " " in kw else (2 if len(kw) > 4 else 1)
                score += hits * weight
                matched.append((hits, f"{kw} ({hits})"))
        category_scores[cat] = score
        matched.sort(key=lambda x: x[0], reverse=True)
        matched_keywords_by_cat[cat] = [m[1] for m in matched[:5]]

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


def _get_longform_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Returns long-form videos (>62s) if at least 5 exist; otherwise returns full df."""
    if "is_short" in df.columns:
        longform = df[~df["is_short"]]
        if len(longform) >= 5:
            return longform
    return df


def evaluate_sponsorship_eligibility(
    df: pd.DataFrame,
    channel_meta: dict,
    subtitle_text: str = ""
) -> dict:
    """Evaluates sponsorship readiness and assigns a 0-100 'Worth It' score."""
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

    eval_df = _get_longform_subset(df)
    total_score = 0
    reasons = []

    if len(eval_df) < len(df):
        shorts_count = len(df) - len(eval_df)
        reasons.append(f"Filtered out {shorts_count} YouTube Shorts to benchmark true long-form sponsorship reach.")

    median_views = int(eval_df["views"].median())
    avg_views = int(eval_df["views"].mean())
    consistency_ratio = round(median_views / max(avg_views, 1), 2)

    if consistency_ratio >= 0.55:
        total_score += 25
        reasons.append(f"High viewership stability (median/average ratio: {consistency_ratio:.2f}) indicates an authentic, reliable core audience.")
    elif consistency_ratio >= 0.35:
        total_score += 18
        reasons.append(f"Moderate viewership consistency ({consistency_ratio:.2f}). Steady baseline traffic with occasional viral spikes.")
    else:
        total_score += 8
        reasons.append(f"Low consistency ratio ({consistency_ratio:.2f}) indicates reach is heavily skewed by a few viral hits.")

    if median_views >= 100000:
        total_score += 25
        reasons.append(f"Substantial scale: Median long-form views of {median_views:,} assure broad campaign reach.")
    elif median_views >= 25000:
        total_score += 20
        reasons.append(f"Healthy mid-tier reach: {median_views:,} median views per video, optimal for target ROI.")
    elif median_views >= 5000:
        total_score += 15
        reasons.append(f"Growing niche reach: {median_views:,} median views, suitable for targeted micro/nano sponsorship.")
    else:
        total_score += 7
        reasons.append(f"Early-stage viewership ({median_views:,} median views). Best suited for barter/affiliate deals.")

    avg_like_ratio = round(eval_df["like_ratio (%)"].mean(), 2)
    avg_comment_ratio = round(eval_df["comment_ratio (%)"].mean(), 2)

    if avg_like_ratio >= 4.0 and avg_comment_ratio >= 0.2:
        total_score += 25
        reasons.append(f"Exceptional engagement: {avg_like_ratio}% like ratio and {avg_comment_ratio}% comment ratio.")
    elif avg_like_ratio >= 2.0 or avg_comment_ratio >= 0.1:
        total_score += 18
        reasons.append(f"Standard healthy engagement: {avg_like_ratio}% likes and {avg_comment_ratio}% comments.")
    else:
        total_score += 8
        reasons.append(f"Subdued audience interaction: {avg_like_ratio}% likes, {avg_comment_ratio}% comments.")

    most_recent = df["published_at"].max()
    now = datetime.now(timezone.utc)
    days_since_last = max(0, (now - most_recent).days) if pd.notnull(most_recent) else 90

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
        reasons.append(f"Warning: Channel inactive for {days_since_last} days; recent momentum may be waning.")

    if subtitle_text and len(subtitle_text.split()) > 100:
        total_score += 10
        reasons.append("Rich spoken dialogue and clear topic focus detected in video transcripts.")
    else:
        total_score += 5

    total_score = min(100, max(10, total_score))

    if total_score >= 70:
        verdict, badge_color = "Eligible (Worth Pitching)", "green"
    elif total_score >= 48:
        verdict, badge_color = "Borderline", "gold"
    else:
        verdict, badge_color = "Not Recommended", "red"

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
    """Estimates sponsorship pricing in ₹ INR using long-form median views & niche CPMs."""
    if df.empty:
        return {
            "integrated_shoutout_range": ("₹0", "₹0"),
            "dedicated_video_range": ("₹0", "₹0"),
            "usage_rights_range": ("₹0", "₹0"),
            "effective_views": 0,
            "cpm_bracket_inr": (0, 0),
            "disclaimer": "Insufficient data to estimate market rates."
        }

    eval_df = _get_longform_subset(df)
    median_views = float(eval_df["views"].median())
    avg_views = float(eval_df["views"].mean())
    subs = float(channel_meta.get("subscriber_count", 0))

    effective_views = max(1000.0, (0.70 * median_views) + (0.30 * avg_views))
    cpm_min, cpm_max = CPM_RANGES_INR.get(primary_category, CPM_RANGES_INR["General"])

    avg_like_ratio = float(eval_df["like_ratio (%)"].mean())
    if avg_like_ratio >= 5.0:
        multiplier = 1.15
    elif avg_like_ratio >= 3.0:
        multiplier = 1.05
    elif avg_like_ratio < 1.5:
        multiplier = 0.85
    else:
        multiplier = 1.00

    if eligibility_score >= 80:
        multiplier *= 1.10
    elif eligibility_score < 45:
        multiplier *= 0.80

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

    raw_min = (effective_views / 1000.0) * cpm_min * multiplier
    raw_max = (effective_views / 1000.0) * cpm_max * multiplier

    shoutout_min = max(min_floor, int(round(raw_min, -3)))
    shoutout_max = max(int(shoutout_min * 1.35), int(round(raw_max, -3)))

    dedicated_min = int(round(shoutout_min * 2.6, -3))
    dedicated_max = int(round(shoutout_max * 3.6, -3))

    usage_min = int(round(shoutout_min * 0.35, -3))
    usage_max = int(round(shoutout_max * 0.50, -3))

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
        "disclaimer": "AI-estimated market benchmarks based on Indian creator economy CPMs, long-form median view consistency, and category demand."
    }