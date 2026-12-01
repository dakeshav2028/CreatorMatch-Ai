import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional

from src.api_client import YouTubeAPIClient, get_api_key
from src.data_processor import (
    process_video_dataframe,
    detect_ad_categories,
    evaluate_sponsorship_eligibility,
    estimate_sponsorship_costs,
    format_inr
)


def extract_handles_from_text(text: str, allow_bare_list: bool = False) -> List[str]:
    """
    Extracts YouTube @handles, channel URLs, or UC... channel IDs from text.
    Only parses bare comma-separated names when `allow_bare_list=True` (e.g. dedicated handle input box)
    so natural language sentences don't trigger false-positive API calls.
    """
    if not text:
        return []

    found = []

    # 1. Explicit @handles
    for m in re.findall(r"@[\w.-]+", text):
        clean = m.strip(".,;:?!'\"()[]{}<>").strip()
        if len(clean) > 1 and clean not in found:
            found.append(clean)

    # 2. YouTube URLs
    url_matches = re.findall(
        r"(?:https?://)?(?:www\.)?youtube\.com/(?:@|c/|user/|channel/)?([\w.-]+)",
        text,
        re.IGNORECASE
    )
    ignored_paths = {"watch", "feed", "playlist", "shorts", "results", "featured", "videos", "live", "channel", "c", "user"}
    for u in url_matches:
        clean_u = u.strip(".,;:?!'\"()[]{}<>").strip()
        if clean_u and clean_u.lower() not in ignored_paths:
            fmt = clean_u if (clean_u.startswith("UC") and len(clean_u) >= 20) else (
                clean_u if clean_u.startswith("@") else f"@{clean_u}"
            )
            if fmt not in found:
                found.append(fmt)

    # 3. Bare list parsing ONLY for explicit handle input fields
    if not found and allow_bare_list:
        for tok in re.split(r"[,;\n]+", text):
            cleaned_tok = tok.strip(".,;:?!'\"()[]{}<> ").strip()
            if cleaned_tok and " " not in cleaned_tok and len(cleaned_tok) >= 3:
                fmt = cleaned_tok if (cleaned_tok.startswith("UC") or cleaned_tok.startswith("@")) else f"@{cleaned_tok}"
                if fmt not in found:
                    found.append(fmt)

    return found


def _analyze_single_creator(
    handle: str,
    api_client: YouTubeAPIClient,
    max_videos_per_channel: int,
    subtitle_sample_size: int
) -> Dict[str, Any]:
    try:
        channel_info = api_client.get_channel_info(handle)
        playlist_id = channel_info.get("uploads_playlist_id")
        if not playlist_id:
            raise ValueError(f"No uploads playlist found for '{handle}'.")

        raw_videos = api_client.fetch_recent_videos(
            playlist_id,
            max_results=max_videos_per_channel
        )
        df = process_video_dataframe(raw_videos)

        video_ids = [v["id"] for v in raw_videos if "id" in v]
        subtitles_text = api_client.fetch_subtitles(
            video_ids,
            sample_size=subtitle_sample_size,
            fallback_snippets=raw_videos
        )

        ad_cats = detect_ad_categories(df, subtitles_text)
        eligibility = evaluate_sponsorship_eligibility(df, channel_info, subtitles_text)
        costs = estimate_sponsorship_costs(
            df,
            channel_info,
            ad_cats["primary_category"],
            eligibility["score"]
        )

        return {
            "handle": handle,
            "title": channel_info.get("title", handle),
            "channel_id": channel_info.get("channel_id"),
            "thumbnail_url": channel_info.get("thumbnail_url"),
            "subscribers": channel_info.get("subscriber_count", 0),
            "total_uploads": channel_info.get("total_videos", 0),
            "analyzed_videos_count": len(df),
            "median_views": eligibility.get("median_views", 0),
            "avg_views": eligibility.get("avg_views", 0),
            "like_ratio": eligibility.get("avg_like_ratio", 0.0),
            "comment_ratio": eligibility.get("avg_comment_ratio", 0.0),
            "consistency_ratio": eligibility.get("consistency_ratio", 0.0),
            "days_since_upload": eligibility.get("days_since_last_upload", 0),
            "primary_category": ad_cats.get("primary_category", "General"),
            "secondary_category": ad_cats.get("secondary_category", "General"),
            "eligibility_score": eligibility.get("score", 50),
            "eligibility_verdict": eligibility.get("verdict", "Borderline"),
            "eligibility_reasons": eligibility.get("reasons", []),
            "shoutout_range_inr": costs.get("integrated_shoutout_range", ("₹0", "₹0")),
            "dedicated_range_inr": costs.get("dedicated_video_range", ("₹0", "₹0")),
            "usage_rights_range_inr": costs.get("usage_rights_range", ("₹0", "₹0")),
            "shoutout_raw": costs.get("integrated_shoutout_raw", (0, 0)),
            "cpm_bracket_inr": costs.get("cpm_bracket_inr", (0, 0)),
            "subtitles_sample": subtitles_text[:800]
        }
    except Exception as e:
        return {
            "handle": handle,
            "title": handle,
            "error": str(e),
            "eligibility_verdict": "Error fetching data",
            "eligibility_score": 0
        }


def analyze_creators_batch(
    handles: List[str],
    api_client: YouTubeAPIClient,
    max_videos_per_channel: int = 35,
    subtitle_sample_size: int = 5,
    progress_callback=None
) -> List[Dict[str, Any]]:
    """Concurrently fetches, processes, and scores a batch of YouTube creators."""
    if not handles:
        return []

    total = len(handles)
    if progress_callback:
        progress_callback(f"Fetching & analyzing {total} creator(s) concurrently...")

    ordered_results: List[Optional[Dict[str, Any]]] = [None] * total
    with ThreadPoolExecutor(max_workers=min(4, total)) as executor:
        future_to_idx = {
            executor.submit(
                _analyze_single_creator,
                handle,
                api_client,
                max_videos_per_channel,
                subtitle_sample_size
            ): idx
            for idx, handle in enumerate(handles)
        }
        completed = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            ordered_results[idx] = future.result()
            completed += 1
            if progress_callback:
                progress_callback(f"Completed {completed}/{total}: {handles[idx]}")

    return [r for r in ordered_results if r is not None]


def build_deterministic_advisory_report(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]]
) -> str:
    """Deterministic fallback sponsorship advisory report when Gemini is unconfigured or unavailable."""
    valid = [c for c in creators_data if not c.get("error")]
    if not valid:
        error_details = [
            f"- **{c.get('handle')}**: {c.get('error')}"
            for c in creators_data if c.get("error")
        ]
        err_msg = "\n".join(error_details) if error_details else "No channels could be resolved."
        return (
            f"⚠️ **Could not retrieve data for the requested channels:**\n{err_msg}\n\n"
            "Please check that your channel handles are spelled correctly and your YouTube API Key is active."
        )

    def ranking_key(c):
        score = c.get("eligibility_score", 0)
        views = c.get("median_views", 0)
        cat_boost = 15 if brand_category and brand_category.lower() in c.get("primary_category", "").lower() else 0
        return score * 1.5 + (views ** 0.35) * 10 + cat_boost

    ranked = sorted(valid, key=ranking_key, reverse=True)
    lines = ["### 🎯 CreatorMatch AI Sponsorship & Ranking Analysis"]
    if brand_category:
        lines.append(f"**Target Brand Campaign Focus:** `{brand_category}`\n")

    lines.append("| Rank | Creator | Primary Category | Median Views | Like Ratio | Approx. Fee (INR) | Verdict |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    total_budget_min = 0
    total_budget_max = 0

    for idx, c in enumerate(ranked, 1):
        shoutout_str = f"{c['shoutout_range_inr'][0]} – {c['shoutout_range_inr'][1]}"
        verdict_icon = "🟢" if "Eligible" in c['eligibility_verdict'] else ("🟡" if "Borderline" in c['eligibility_verdict'] else "🔴")
        lines.append(
            f"| **#{idx}** | **{c['title']}** (`{c['handle']}`) | {c['primary_category']} | "
            f"{c['median_views']:,} | {c['like_ratio']}% | {shoutout_str} | {verdict_icon} {c['eligibility_verdict']} |"
        )
        total_budget_min += c.get("shoutout_raw", (0, 0))[0]
        total_budget_max += c.get("shoutout_raw", (0, 0))[1]

    lines.append("\n---\n### 💡 Creator-by-Creator Strategic Pitch Angles\n")

    for idx, c in enumerate(ranked, 1):
        v = c['eligibility_verdict']
        reasons = c.get('eligibility_reasons', [])
        top_reason = reasons[0] if reasons else "Consistent engagement baseline."

        lines.append(f"#### **#{idx}. {c['title']}** ({c['handle']})")
        lines.append(f"- **Sponsorship Verdict:** **{v}** (Score: `{c['eligibility_score']}/100`)")
        lines.append(
            f"- **Estimated Pricing:** Standard Integration `30–60s`: **{c['shoutout_range_inr'][0]} – {c['shoutout_range_inr'][1]}** | "
            f"Dedicated Video: **{c['dedicated_range_inr'][0]} – {c['dedicated_range_inr'][1]}**"
        )
        lines.append(f"- **Key Strength:** {top_reason}")

        primary = c['primary_category']
        if "Tech" in primary:
            pitch = "Anchor as a 'Daily Driver Workflow' or 'Real-World Test' integration highlighting tangible productivity gains."
        elif "Fintech" in primary:
            pitch = "Integrate via a 'Personal Portfolio Transparency' or 'Avoid Hidden Costs' framework with a custom UTM referral code."
        elif "EdTech" in primary:
            pitch = "Position as a practical skillset roadmap within a high-traffic tutorial or career breakdown."
        elif "Gaming" in primary:
            pitch = "Execute a native mid-stream product placement or interactive challenge with a viewer giveaway."
        elif "Fitness" in primary:
            pitch = "Feature as an essential daily nutrition/workout staple during an authentic training routine."
        else:
            pitch = "Execute an organic lifestyle integration woven into a high-retention storytelling moment."

        lines.append(f"- **Recommended Pitch Angle:** {pitch}")
        if "Not Recommended" in v or "Borderline" in v:
            lines.append("- ⚠️ **Risk Flag:** Verify view consistency with performance milestone checkpoints before committing full advance.")
        lines.append("")

    lines.append("---\n### 💰 Shortlist Budget Summary & Negotiation Notes")
    lines.append(f"- **Total Shortlist Budget (Standard 30–60s Integrations):** **{format_inr(total_budget_min)} – {format_inr(total_budget_max)}**")
    lines.append("- **Deliverable Multipliers:** Dedicated Video (`2.6x–3.6x`), Paid Ad Usage Rights (`+35%–50%` for 30–90 days).")
    return "\n".join(lines)


def run_gemini_sponsorship_advisory(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]],
    api_key: str,
    user_persona: str = "Brand Marketer"
) -> Optional[str]:
    """Calls Gemini LLM via modern google.genai SDK using current Gemini models."""
    clean_key = str(api_key or "").strip().strip('"').strip("'")
    if not clean_key:
        return None

    system_instruction = (
        f"You are CreatorMatch AI, an elite YouTube Sponsorship Strategist advising a {user_persona}. "
        "Evaluate YouTubers for brand sponsorships, rank them by audience fit, long-form viewership stability, "
        "engagement health, and pricing efficiency in the Indian creator economy (₹ INR)."
    )

    prompt_payload = {
        "user_query": user_prompt,
        "advisor_persona": user_persona,
        "target_brand_category": brand_category or "Unspecified",
        "analyzed_creators": [
            {
                "handle": c.get("handle"),
                "title": c.get("title"),
                "subscribers": c.get("subscribers"),
                "median_views": c.get("median_views"),
                "avg_views": c.get("avg_views"),
                "like_ratio_pct": c.get("like_ratio"),
                "comment_ratio_pct": c.get("comment_ratio"),
                "consistency_ratio": c.get("consistency_ratio"),
                "primary_category": c.get("primary_category"),
                "secondary_category": c.get("secondary_category"),
                "eligibility_verdict": c.get("eligibility_verdict"),
                "eligibility_score": c.get("eligibility_score"),
                "eligibility_reasons": c.get("eligibility_reasons"),
                "estimated_shoutout_inr": c.get("shoutout_range_inr"),
                "estimated_dedicated_inr": c.get("dedicated_range_inr"),
                "estimated_usage_rights_inr": c.get("usage_rights_range_inr"),
                "subtitles_sample": c.get("subtitles_sample", "")[:500]
            }
            for c in creators_data if not c.get("error")
        ]
    }

    user_message = f"""
Analyze the following YouTube creator data for our sponsorship campaign.

CONTEXT:
{json.dumps(prompt_payload, indent=2)}

Provide an executive response tailored for a {user_persona} with:
1. **Ranked Leaderboard (#1 to #N)**: Markdown table (Rank, Creator, Category, Median Views, Like %, Approx INR Fee, Verdict).
2. **Creator-by-Creator Deep Dive**: Ranking rationale, tailored creative narrative hook, recommended deliverable, and any risk flags.
3. **Budget & Deliverable Architecture**: Total shortlist budget in ₹ INR, dedicated video & paid whitelisting multipliers, and milestone bonuses.
4. **Negotiation Tactical Advice**: 2-3 specific tips to maximize campaign ROI.
"""

    candidate_models = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]

    try:
        from google import genai
        client = genai.Client(api_key=clean_key)
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_message,
                    config={"system_instruction": system_instruction}
                )
                if response and response.text:
                    return response.text
            except Exception:
                continue
    except Exception:
        pass

    return None


def generate_sponsorship_advice(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]],
    gemini_api_key: Optional[str] = None,
    user_persona: str = "Brand Marketer"
) -> str:
    """Generates strategic sponsorship advice via Gemini LLM with deterministic fallback."""
    api_key = get_api_key("GEMINI_API_KEY", gemini_api_key)
    if api_key:
        llm_response = run_gemini_sponsorship_advisory(
            user_prompt, brand_category, creators_data, api_key, user_persona=user_persona
        )
        if llm_response:
            return llm_response

    return build_deterministic_advisory_report(user_prompt, brand_category, creators_data)