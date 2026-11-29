import os
import re
import json
from typing import List, Dict, Any, Optional

from src.api_client import YouTubeAPIClient, get_api_key
from src.data_processor import (
    process_video_dataframe,
    detect_ad_categories,
    evaluate_sponsorship_eligibility,
    estimate_sponsorship_costs,
    format_inr
)


def extract_handles_from_text(text: str) -> List[str]:
    """
    Extracts YouTube handles or channel identifiers from natural text, prompt queries,
    or comma-separated lists of URLs / handles.
    Examples matched:
      - '@mkbhd'
      - 'https://www.youtube.com/@techburner'
      - 'https://youtube.com/channel/UCX6OQ3DkcsbYNE6H8uQQuVA'
      - 'https://youtube.com/c/warikoo'
      - 'techburner, warikoo, mkbhd'
    """
    if not text:
        return []

    found = []

    # 1. Regex for handles starting with @ (e.g., @mkbhd, @techburner)
    at_matches = re.findall(r"@[\w.-]+", text)
    for m in at_matches:
        clean = m.strip(".,;:?!'\"()[]{}<>").strip()
        if len(clean) > 1 and clean not in found:
            found.append(clean)

    # 2. Regex for YouTube URLs (e.g. youtube.com/@handle, youtube.com/channel/UC..., youtube.com/c/...)
    url_matches = re.findall(
        r"(?:https?://)?(?:www\.)?youtube\.com/(?:@|c/|user/|channel/)?([\w.-]+)",
        text,
        re.IGNORECASE
    )
    for u in url_matches:
        clean_u = u.strip(".,;:?!'\"()[]{}<>").strip()
        if clean_u and clean_u.lower() not in ["watch", "feed", "playlist", "shorts", "results", "featured", "videos", "live"]:
            # If channel ID starting with UC
            if clean_u.startswith("UC") and len(clean_u) >= 20:
                fmt = clean_u
            else:
                fmt = f"@{clean_u}" if not clean_u.startswith("@") else clean_u
            if fmt not in found:
                found.append(fmt)

    # 3. If no @ or URL was detected, parse comma-separated or space-separated candidates
    if not found:
        # Split on commas, semicolons, or "vs", "and", "or"
        tokens = re.split(r"[,;]|\bvs\.?\b|\band\b|\bor\b", text, flags=re.IGNORECASE)
        common_words = {
            "best", "compare", "find", "suggest", "launch", "brand", "creator", "creators",
            "between", "evaluate", "shortlist", "budget", "for", "with", "who", "is", "app",
            "the", "in", "an", "youtube", "channel", "channels", "new", "top", "good"
        }
        for tok in tokens:
            cleaned_tok = tok.strip(".,;:?!'\"()[]{}<>").strip()
            # If single word token without space and not a common stopword
            if cleaned_tok and " " not in cleaned_tok and cleaned_tok.lower() not in common_words and len(cleaned_tok) >= 3:
                fmt = f"@{cleaned_tok}" if not cleaned_tok.startswith("@") else cleaned_tok
                if fmt not in found:
                    found.append(fmt)

    return found


def analyze_creators_batch(
    handles: List[str],
    api_client: YouTubeAPIClient,
    max_videos_per_channel: int = 35,
    subtitle_sample_size: int = 5,
    progress_callback = None
) -> List[Dict[str, Any]]:
    """
    Fetches, processes, and scores a batch of YouTube creators.
    Caps video fetching at 30-50 videos per channel and subtitle sampling at 5
    for fast chat response times and API quota safety.
    """
    results = []
    total = len(handles)

    for idx, handle in enumerate(handles, 1):
        if progress_callback:
            progress_callback(f"Analyzing creator {idx}/{total}: {handle}...")

        try:
            # 1. Channel metadata
            channel_info = api_client.get_channel_info(handle)
            playlist_id = channel_info.get("uploads_playlist_id")

            if not playlist_id:
                raise ValueError(f"No uploads playlist found for '{handle}'.")

            # 2. Recent videos
            raw_videos = api_client.fetch_recent_videos(
                playlist_id,
                max_results=max_videos_per_channel
            )

            # 3. Process video statistics
            df = process_video_dataframe(raw_videos)

            # 4. Fetch sampled subtitles (capped for chat speed)
            video_ids = [v["id"] for v in raw_videos if "id" in v]
            subtitles_text = api_client.fetch_subtitles(
                video_ids,
                sample_size=subtitle_sample_size,
                fallback_snippets=raw_videos
            )

            # 5. Ad categories, eligibility, and pricing
            ad_cats = detect_ad_categories(df, subtitles_text)
            eligibility = evaluate_sponsorship_eligibility(df, channel_info, subtitles_text)
            costs = estimate_sponsorship_costs(
                df,
                channel_info,
                ad_cats["primary_category"],
                eligibility["score"]
            )

            results.append({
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
                "subtitles_sample": subtitles_text[:1200]
            })

        except Exception as e:
            results.append({
                "handle": handle,
                "title": handle,
                "error": str(e),
                "eligibility_verdict": "Error fetching data",
                "eligibility_score": 0
            })

    return results


def build_deterministic_advisory_report(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]]
) -> str:
    """
    Generates a high-quality deterministic sponsorship advisory report when
    the Gemini LLM is not configured, encounters an API error, or hits rate limits.
    """
    valid = [c for c in creators_data if not c.get("error")]
    if not valid:
        error_details = []
        for c in creators_data:
            if c.get("error"):
                error_details.append(f"- **{c.get('handle')}**: {c.get('error')}")
        err_msg = "\n".join(error_details) if error_details else "No channels could be resolved."
        return f"⚠️ **Could not retrieve data for the requested channels:**\n{err_msg}\n\nPlease check that your channel handles are spelled correctly and your YouTube API Key is active."

    # Rank creators by a composite score: eligibility score + median views scale factor
    def ranking_key(c):
        score = c.get("eligibility_score", 0)
        views = c.get("median_views", 0)
        cat_boost = 15 if brand_category and brand_category.lower() in c.get("primary_category", "").lower() else 0
        return score * 1.5 + (views ** 0.35) * 10 + cat_boost

    ranked = sorted(valid, key=ranking_key, reverse=True)

    lines = []
    lines.append("### 🎯 CreatorMatch AI Sponsorship & Ranking Analysis")
    if brand_category:
        lines.append(f"**Target Brand Campaign Focus:** `{brand_category}`\n")

    lines.append("Here is the strategic evaluation and prioritization for your shortlisted creators:\n")

    total_budget_min = 0
    total_budget_max = 0

    # Summary Leaderboard Table
    lines.append("| Rank | Creator | Primary Category | Median Views | Like Ratio | Approx. Fee (INR) | Verdict |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for idx, c in enumerate(ranked, 1):
        shoutout_str = f"{c['shoutout_range_inr'][0]} – {c['shoutout_range_inr'][1]}"
        verdict_icon = "🟢" if "Eligible" in c['eligibility_verdict'] else ("🟡" if "Borderline" in c['eligibility_verdict'] else "🔴")
        lines.append(
            f"| **#{idx}** | **{c['title']}** (`{c['handle']}`) | {c['primary_category']} | {c['median_views']:,} | {c['like_ratio']}% | {shoutout_str} | {verdict_icon} {c['eligibility_verdict']} |"
        )
        total_budget_min += c.get("shoutout_raw", (0, 0))[0]
        total_budget_max += c.get("shoutout_raw", (0, 0))[1]

    lines.append("\n---\n")
    lines.append("### 💡 Creator-by-Creator Strategic Pitch Angles\n")

    for idx, c in enumerate(ranked, 1):
        v = c['eligibility_verdict']
        reasons = c.get('eligibility_reasons', [])
        top_reason = reasons[0] if reasons else "Consistent engagement baseline."

        lines.append(f"#### **#{idx}. {c['title']}** ({c['handle']})")
        lines.append(f"- **Sponsorship Verdict:** **{v}** (Score: `{c['eligibility_score']}/100`)")
        lines.append(f"- **Estimated Pricing:** Standard Integration `30–60s`: **{c['shoutout_range_inr'][0]} – {c['shoutout_range_inr'][1]}** | Dedicated Video: **{c['dedicated_range_inr'][0]} – {c['dedicated_range_inr'][1]}**")
        lines.append(f"- **Key Strength:** {top_reason}")

        # Creative Pitch Recommendation
        primary = c['primary_category']
        if "Tech" in primary:
            pitch = f"Anchor as a 'Daily Driver Workflow' or 'Real-World Test' integration highlighting tangible productivity gains and durability."
        elif "Fintech" in primary:
            pitch = f"Integrate via a 'Personal Portfolio Transparency' or 'Avoid Hidden Costs' framework with a custom UTM referral code and sign-up incentive."
        elif "EdTech" in primary:
            pitch = f"Position as a career accelerator/practical skillset roadmap within a high-traffic tutorial or student interview."
        elif "Gaming" in primary:
            pitch = f"Execute a native mid-stream product placement or tournament challenge with an interactive giveaway."
        elif "Fitness" in primary:
            pitch = f"Feature as an essential daily stack nutrition/workout staple during their authentic training routine."
        else:
            pitch = f"Execute an organic lifestyle integration woven into a high-retention storytelling moment in their next video."

        lines.append(f"- **Recommended Pitch Angle:** {pitch}")

        if "Not Recommended" in v or "Borderline" in v:
            lines.append(f"- ⚠️ **Risk Flag:** View consistency or cadence should be verified with performance milestone checkpoints before committing full advance.")

        lines.append("")

    lines.append("---\n")
    lines.append("### 💰 Shortlist Budget Summary & Negotiation Notes")
    lines.append(f"- **Total Shortlist Budget (Standard 30–60s Integrations):** **{format_inr(total_budget_min)} – {format_inr(total_budget_max)}**")
    lines.append("- **Deliverable Multipliers:**")
    lines.append("  - Dedicated Video: Expect `2.5x to 3.8x` of the standard shoutout fee.")
    lines.append("  - Paid Ad Usage Rights / Whitelisting: Budget an extra `+35% to +50%` for 30–90 days digital usage across Meta/Google ads.")
    lines.append("  - Performance Milestones: Add ₹100–₹250 per 1,000 views bonus if the video exceeds 1.5x of the channel's 30-day median views.")

    return "\n".join(lines)


def run_gemini_sponsorship_advisory(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]],
    api_key: str
) -> Optional[str]:
    """
    Calls Gemini LLM via google.genai modern SDK to generate executive strategic advice.
    Tries valid modern models in order: gemini-3.8-flash, gemini-2.0-flash, gemini-1.5-flash.
    """
    if not api_key:
        return None

    clean_key = str(api_key).strip().strip('"').strip("'")
    if not clean_key:
        return None

    system_instruction = (
        "You are CreatorMatch AI, a world-class YouTube Sponsorship Strategist and Creator Intelligence Advisor. "
        "Your role is to guide brand marketing managers, agencies, and founders in evaluating YouTubers for sponsorships, "
        "ranking them based on audience fit, viewership consistency, engagement health, and pricing efficiency in the Indian creator economy (INR)."
    )

    prompt_payload = {
        "user_query": user_prompt,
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

Please provide an authoritative executive response with:
1. **Ranked Leaderboard (#1 to #N)**: Prioritize the creators based on product-market fit, viewership reliability, and engagement health. Include a clean markdown table with columns (Rank, Creator, Category, Median Views, Like %, Approx INR Fee, Verdict).
2. **Creator-by-Creator Deep Dive**: For each creator, specify:
   - Why they are ranked here.
   - Specific **Creative Pitch Angle / Narrative Hook** tailored to their content style and transcript themes.
   - Recommended deliverable (e.g. 45s integrated shoutout, pinned comment, dedicated).
   - Any warning flags if Borderline or Not Recommended.
3. **Budget & Deliverable Architecture**:
   - Total budget for the shortlist (in ₹ INR).
   - Multipliers for Dedicated videos, Digital Usage Rights (Whitelisting for performance ads), and Performance/Milestone bonuses.
4. **Negotiation Tactical Advice**: 2-3 specific tactical tips for closing deals with these creators at optimal ROI.
"""

    # Candidate models to try in descending order of capability
    candidate_models = ["gemini-3.8-flash", "gemini-2.0-flash", "gemini-1.5-flash"]

    # Attempt 1: Modern google.genai SDK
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

    # Attempt 2: Legacy google.generativeai SDK fallback
    try:
        import google.generativeai as legacy_genai
        legacy_genai.configure(api_key=clean_key)
        for model_name in ["gemini-1.5-flash", "gemini-pro"]:
            try:
                model = legacy_genai.GenerativeModel(
                    model_name=model_name,
                    system_instruction=system_instruction
                )
                resp = model.generate_content(user_message)
                if resp and resp.text:
                    return resp.text
            except Exception:
                continue
    except Exception:
        pass

    return None


def generate_sponsorship_advice(
    user_prompt: str,
    brand_category: str,
    creators_data: List[Dict[str, Any]],
    gemini_api_key: str = None
) -> str:
    """
    Main entry point for generating strategic sponsorship advice.
    Uses Gemini LLM if key is configured, and seamlessly falls back to
    the deterministic intelligence engine so the user experience never breaks.
    """
    api_key = get_api_key("GEMINI_API_KEY", gemini_api_key)

    if api_key:
        llm_response = run_gemini_sponsorship_advisory(
            user_prompt, brand_category, creators_data, api_key
        )
        if llm_response:
            return llm_response

    # Fallback to deterministic intelligence engine
    return build_deterministic_advisory_report(
        user_prompt, brand_category, creators_data
    )
