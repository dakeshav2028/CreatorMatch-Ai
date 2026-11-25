import os
import sys
import json
from pathlib import Path
from datetime import datetime
import streamlit as st
import pandas as pd

# ---------------------------------------------------------
# Dynamic Path Resolution (Works in bare and packaged modes)
# ---------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
for p in [str(PROJECT_ROOT), str(CURRENT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.api_client import YouTubeAPIClient, get_api_key, get_subtitles_breakdown
    from src.data_processor import (
        process_video_dataframe,
        extract_keyword_performance,
        detect_ad_categories,
        evaluate_sponsorship_eligibility,
        estimate_sponsorship_costs,
        format_inr
    )
    from src.visualizer import (
        create_schedule_heatmap,
        create_keyword_chart,
        create_views_trend_chart
    )
    from src.ai_advisor import (
        extract_handles_from_text,
        analyze_creators_batch,
        generate_sponsorship_advice
    )
except ModuleNotFoundError:
    from api_client import YouTubeAPIClient, get_api_key, get_subtitles_breakdown
    from data_processor import (
        process_video_dataframe,
        extract_keyword_performance,
        detect_ad_categories,
        evaluate_sponsorship_eligibility,
        estimate_sponsorship_costs,
        format_inr
    )
    from visualizer import (
        create_schedule_heatmap,
        create_keyword_chart,
        create_views_trend_chart
    )
    from ai_advisor import (
        extract_handles_from_text,
        analyze_creators_batch,
        generate_sponsorship_advice
    )


# ---------------------------------------------------------
# Page Labels & Mapping
# ---------------------------------------------------------
PAGE_LABELS = {
    "home": "🏠 Home",
    "chat": "💬 AI Chat",
    "analyzer": "📊 Manual Analyzer",
    "about": "ℹ️ About Us",
    "contact": "📬 Contact"
}
LABEL_TO_PAGE = {v: k for k, v in PAGE_LABELS.items()}


# ---------------------------------------------------------
# API Quota Optimization with Caching
# ---------------------------------------------------------
@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_channel_info(api_key: str, handle: str) -> dict:
    client = YouTubeAPIClient(api_key=api_key)
    return client.get_channel_info(handle)


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_recent_videos(api_key: str, playlist_id: str, max_results: int) -> list:
    client = YouTubeAPIClient(api_key=api_key)
    return client.fetch_recent_videos(playlist_id, max_results=max_results)


@st.cache_data(ttl=1800, show_spinner=False)
def get_cached_subtitles(video_ids_tuple: tuple, sample_size: int, fallback_snippets_json: str) -> str:
    fallback_snippets = json.loads(fallback_snippets_json) if fallback_snippets_json else []
    client = YouTubeAPIClient()
    return client.fetch_subtitles(list(video_ids_tuple), sample_size=sample_size, fallback_snippets=fallback_snippets)


def run_app():
    """Main execution function invoked on every Streamlit script run."""
    # ---------------------------------------------------------
    # Streamlit Page Setup & Custom Styling
    # ---------------------------------------------------------
    st.markdown("""
    <style>
        /* Metric Card Styling */
        div[data-testid="stMetric"] {
            background-color: #0E1117;
            border: 1px solid #262730;
            padding: 14px 18px;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
        }
        
        /* Navigation Bar */
        .top-brand {
            font-size: 26px;
            font-weight: 800;
            background: linear-gradient(90deg, #FF4B4B, #FF8A00);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2px;
        }
        .top-subbrand {
            font-size: 13px;
            color: #9E9E9E;
            font-weight: 500;
            letter-spacing: 0.5px;
        }

        /* Badges */
        .badge-eligible {
            background-color: #1b5e20;
            color: #a5d6a7;
            padding: 4px 12px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-borderline {
            background-color: #f57f17;
            color: #fff9c4;
            padding: 4px 12px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-not-recommended {
            background-color: #b71c1c;
            color: #ffcdd2;
            padding: 4px 12px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .category-pill {
            background-color: #1F2937;
            color: #60A5FA;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 600;
            margin-right: 6px;
            border: 1px solid #374151;
            display: inline-block;
        }
        
        /* Hero Banner */
        .hero-container {
            padding: 30px;
            background: linear-gradient(135deg, rgba(255, 75, 75, 0.08) 0%, rgba(31, 41, 55, 0.4) 100%);
            border: 1px solid rgba(255, 75, 75, 0.2);
            border-radius: 16px;
            margin-bottom: 25px;
        }
        .hero-title {
            font-size: 36px;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 16px;
            color: #D1D5DB;
            margin-top: 10px;
            max-width: 850px;
            line-height: 1.5;
        }

        /* Creator Card in Chat */
        .creator-chat-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 12px;
            padding: 16px;
            margin-bottom: 12px;
        }
    </style>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Session State Initialization
    # ---------------------------------------------------------
    if "current_page" not in st.session_state:
        st.session_state.current_page = "home"

    if "nav_radio" not in st.session_state:
        st.session_state.nav_radio = PAGE_LABELS.get(st.session_state.current_page, "🏠 Home")

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Welcome to CreatorMatch AI!** I am your YouTube Sponsorship Strategist.\n\n"
                    "Tell me about your product or campaign, or ask me to compare multiple creators "
                    "(e.g., *'Compare @techburner and @TrakinTech for a new 5G smartphone launch'*, or "
                    "*'Who is the best finance YouTuber between @warikoo and @akshatshrivastava?'*).\n\n"
                    "I will evaluate their viewership consistency, engagement health, transcript brand-fit, "
                    "and compute Indian Rupee (₹ INR) sponsorship pricing benchmarks for your campaign."
                ),
                "creators": []
            }
        ]

    if "shortlist" not in st.session_state:
        st.session_state.shortlist = []

    if "is_demo_logged_in" not in st.session_state:
        st.session_state.is_demo_logged_in = False

    def switch_page(target_page: str):
        st.session_state.current_page = target_page
        st.session_state.nav_radio = PAGE_LABELS.get(target_page, "🏠 Home")

    # ---------------------------------------------------------
    # Top Navigation Bar & Header
    # ---------------------------------------------------------
    nav_col1, nav_col2, nav_col3 = st.columns([4, 5, 3])

    with nav_col1:
        st.markdown('<div class="top-brand">🎯 CreatorMatch AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="top-subbrand">YouTube Sponsorship & Creator Intelligence Platform</div>', unsafe_allow_html=True)

    with nav_col2:
        selected_label = st.radio(
            "Navigation",
            options=list(PAGE_LABELS.values()),
            key="nav_radio",
            horizontal=True,
            label_visibility="collapsed"
        )
        st.session_state.current_page = LABEL_TO_PAGE.get(selected_label, "home")

    with nav_col3:
        sub_c1, sub_c2 = st.columns([1, 1])
        with sub_c1:
            shortlist_count = len(st.session_state.shortlist)
            if st.button(f"⭐ Shortlist ({shortlist_count})", use_container_width=True):
                st.session_state.show_shortlist_modal = not st.session_state.get("show_shortlist_modal", False)
        with sub_c2:
            if st.session_state.is_demo_logged_in:
                if st.button("Logout 👤", use_container_width=True):
                    st.session_state.is_demo_logged_in = False
                    st.rerun()
            else:
                if st.button("Demo Login 🔑", use_container_width=True):
                    st.session_state.is_demo_logged_in = True
                    st.rerun()

    st.divider()

    # Shortlist Drawer / Viewer
    if st.session_state.get("show_shortlist_modal", False):
        with st.expander("⭐ Campaign Shortlist / Saved Creators", expanded=True):
            if not st.session_state.shortlist:
                st.info("Your shortlist is currently empty. Click '⭐ Save to Shortlist' on any creator card to add them here.")
            else:
                st.markdown(f"**Saved Creators for Campaign ({len(st.session_state.shortlist)} total):**")
                shortlist_df = pd.DataFrame(st.session_state.shortlist)
                display_cols = [c for c in ["handle", "title", "subscribers", "median_views", "primary_category", "eligibility_verdict", "shoutout_range_inr"] if c in shortlist_df.columns]
                st.dataframe(shortlist_df[display_cols], use_container_width=True)
                
                c_csv, c_clear = st.columns([2, 1])
                with c_csv:
                    csv_data = shortlist_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Export Shortlist to CSV",
                        data=csv_data,
                        file_name=f"creatormatch_shortlist_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                with c_clear:
                    if st.button("Clear Shortlist 🗑️", use_container_width=True):
                        st.session_state.shortlist = []
                        st.rerun()
        st.divider()

    # =========================================================
    # SECTION 1: HOME / HERO SECTION
    # =========================================================
    if st.session_state.current_page == "home":
        st.markdown("""
        <div class="hero-container">
            <div class="hero-title">Discover, Vet & Price YouTube Sponsorships with Data-Driven Intelligence</div>
            <div class="hero-subtitle">
                Eliminate creator sponsorship guesswork. Evaluate YouTubers with official YouTube Data API v3 statistics, 
                transcript NLP speech analysis for authentic brand fit, and Indian creator economy (₹ INR) CPM cost estimation.
            </div>
        </div>
        """, unsafe_allow_html=True)

        cta_col1, cta_col2, cta_col3 = st.columns([1, 1, 2])
        with cta_col1:
            if st.button("💬 Let's Start AI Chat", type="primary", use_container_width=True):
                switch_page("chat")
                st.rerun()
        with cta_col2:
            if st.button("📊 Analyze a Channel Manually", type="secondary", use_container_width=True):
                switch_page("analyzer")
                st.rerun()

        st.markdown("### ⚡ Why Brands & Agencies Choose CreatorMatch AI")

        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown("""
            #### 🤖 Multi-Creator AI Ranker
            Compare up to 5 YouTubers side-by-side using natural language. The Gemini LLM ranks creators by 
            audience alignment, engagement depth, and suggests tailor-made creative pitch hooks.
            """)
        with p2:
            st.markdown("""
            #### 💸 India-Market ₹ INR Pricing
            Get realistic benchmark fee estimates for **30–60s integrated shoutouts**, dedicated videos, and digital 
            paid ad usage rights (whitelisting) powered by category-specific CPM tiers and engagement multipliers.
            """)
        with p3:
            st.markdown("""
            #### 📜 Subtitle NLP & Brand Safety
            Ingests real spoken dialogue via `youtube-transcript-api` to determine actual topic affinity, 
            verifying that the creator genuinely talks about your product category.
            """)

        st.divider()

        st.markdown("### 🔄 How the Dual Workflow Operates")
        w1, w2 = st.columns(2)
        with w1:
            st.markdown("""
            **1. AI Chat Sponsorship Assistant**
            - Specify your brand category (e.g. *Fintech, Tech, EdTech, Fitness*).
            - Drop a list of channel handles or let AI extract them from your prompt.
            - Receive a ranked leaderboard, customized pitch angles, and total campaign budget breakdown.
            """)
        with w2:
            st.markdown("""
            **2. Manual Single-Channel Deep-Dive**
            - Input any YouTube handle or URL for granular analysis of up to 500 recent videos.
            - Inspect upload timing heatmaps, title keyword view multipliers, and raw engagement data.
            - Review the dedicated **Sponsorship Intelligence Panel** for instant Worth-It eligibility scores.
            """)

    # =========================================================
    # SECTION 2: AI SPONSORSHIP CHAT WORKSPACE
    # =========================================================
    elif st.session_state.current_page == "chat":
        st.subheader("💬 AI Sponsorship Chat & Multi-Creator Ranker")
        st.caption("Ask natural language questions, compare creators, or request budget allocation strategies for your brand.")

        st.markdown("**Quick Starter Prompts:**")
        chip_col1, chip_col2, chip_col3 = st.columns(3)
        starter_prompt = None

        with chip_col1:
            if st.button("📱 Compare @mkbhd and @Mrwhosetheboss for a smartphone launch", use_container_width=True):
                starter_prompt = "Compare @mkbhd and @Mrwhosetheboss for a flagship smartphone launch. Which creator offers better engagement and cost efficiency?"
        with chip_col2:
            if st.button("💰 Evaluate @warikoo and @akshatshrivastava for an investing app", use_container_width=True):
                starter_prompt = "Evaluate @warikoo and @akshatshrivastava for an Indian personal finance and mutual fund app. What are the recommended deliverables and INR pricing?"
        with chip_col3:
            if st.button("⚡ Tech creators shortlist with ₹5 Lakh total budget", use_container_width=True):
                starter_prompt = "We have a ₹5 Lakh budget for a developer productivity tool. Compare @techburner and @TrakinTech. How should we allocate the budget?"

        with st.expander("🎯 Campaign Refinement & API Keys (Optional)", expanded=False):
            f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
            with f_col1:
                category_override = st.selectbox(
                    "Target Brand Category:",
                    options=[
                        "Auto-Detect from Prompt",
                        "Tech & Gadgets",
                        "Fintech, UPI & Investing",
                        "EdTech & Career",
                        "Health, Fitness & Nutrition",
                        "Gaming & Esports",
                        "Lifestyle, Fashion & Grooming",
                        "Food, Cooking & Travel",
                        "Automobile & Mobility",
                        "Entertainment & Pop Culture"
                    ],
                    index=0
                )
            with f_col2:
                manual_handles_input = st.text_input(
                    "Optional Comma-Separated Handles:",
                    placeholder="@handle1, @handle2, @handle3",
                    help="Specify handles directly if not including them in your prompt text."
                )
            with f_col3:
                custom_gemini_key = st.text_input(
                    "Custom Gemini API Key:",
                    type="password",
                    placeholder="Optional (falls back to .env / secrets)",
                    help="Supply your own Gemini API key or let the app use the environment variable."
                )

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                creators = msg.get("creators", [])
                if creators:
                    st.markdown("#### 👥 Analyzed Creator Benchmarks")
                    cols = st.columns(min(len(creators), 3))
                    for idx, c in enumerate(creators):
                        with cols[idx % len(cols)]:
                            if c.get("error"):
                                st.error(f"**{c.get('handle')}**: {c.get('error')}")
                                continue

                            badge_class = "badge-eligible" if "Eligible" in c.get("eligibility_verdict", "") else (
                                "badge-borderline" if "Borderline" in c.get("eligibility_verdict", "") else "badge-not-recommended"
                            )
                            st.markdown(f"""
                            <div class="creator-chat-card">
                                <div style="font-size: 17px; font-weight: 700; color: #FFF;">{c.get('title')}</div>
                                <div style="font-size: 13px; color: #9E9E9E; margin-bottom: 8px;">{c.get('handle')} • {c.get('subscribers', 0):,} subscribers</div>
                                <div><span class="{badge_class}">{c.get('eligibility_verdict')} ({c.get('eligibility_score')}/100)</span></div>
                                <div style="margin-top: 8px; font-size: 13px;">
                                    <strong>Median Views:</strong> {c.get('median_views', 0):,}<br/>
                                    <strong>Like Ratio:</strong> {c.get('like_ratio', 0)}%<br/>
                                    <strong>Primary Niche:</strong> {c.get('primary_category')}<br/>
                                    <strong>Est. Shoutout (INR):</strong> <span style="color: #60A5FA; font-weight: 700;">{c.get('shoutout_range_inr', ('₹0','₹0'))[0]} – {c.get('shoutout_range_inr', ('₹0','₹0'))[1]}</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if st.button(f"⭐ Shortlist {c.get('handle')}", key=f"sl_{c.get('handle')}_{idx}"):
                                if not any(item.get("handle") == c.get("handle") for item in st.session_state.shortlist):
                                    st.session_state.shortlist.append(c)
                                    st.toast(f"Saved {c.get('title')} to campaign shortlist!", icon="⭐")
                                    st.rerun()
                                else:
                                    st.toast(f"{c.get('title')} is already shortlisted.", icon="ℹ️")

        user_query = st.chat_input("Enter your sponsorship campaign question or creators to compare...")
        active_prompt = starter_prompt or user_query

        if active_prompt:
            st.session_state.chat_messages.append({"role": "user", "content": active_prompt, "creators": []})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                status_container = st.status("🔍 CreatorMatch AI analyzing campaign...", expanded=True)
                
                try:
                    extracted = extract_handles_from_text(active_prompt)
                    if manual_handles_input:
                        manual_list = [h.strip() for h in manual_handles_input.split(",") if h.strip()]
                        for m in manual_list:
                            fmt = f"@{m.replace('@','')}"
                            if fmt not in extracted:
                                extracted.append(fmt)

                    target_category = "" if category_override == "Auto-Detect from Prompt" else category_override

                    if not extracted:
                        status_container.update(label="No explicit handles found; providing strategic recommendations...", state="complete")
                        advisory_text = (
                            "💡 **I noticed you didn't mention specific creator handles or URLs.**\n\n"
                            "To evaluate specific creators, you can include `@handles` directly in your prompt "
                            "(e.g. *'Compare @techburner and @TrakinTech'*), or enter them in the **Campaign Refinement** expander above.\n\n"
                            "**Popular Creator Benchmarks You Can Try Right Now:**\n"
                            "- **Tech & Gadgets:** `@mkbhd`, `@techburner`, `@TrakinTech`, `@Mrwhosetheboss`\n"
                            "- **Fintech & Investing:** `@warikoo`, `@akshatshrivastava`, `@pranjalkamra`\n"
                            "- **Gaming:** `@mortal`, `@technogamerz`\n"
                            "- **Fitness:** `@JeetSelalLive`, `@GuruMannFitness`"
                        )
                        st.markdown(advisory_text)
                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": advisory_text,
                            "creators": []
                        })
                    else:
                        status_container.write(f"Identified {len(extracted)} creator(s): {', '.join(extracted)}")
                        api_client = YouTubeAPIClient()
                        
                        def report_progress(msg_text):
                            status_container.write(f"⚡ {msg_text}")
                        
                        analyzed_creators = analyze_creators_batch(
                            extracted[:5],
                            api_client,
                            max_videos_per_channel=35,
                            subtitle_sample_size=5,
                            progress_callback=report_progress
                        )
                        
                        status_container.write("🧠 Synthesizing executive sponsorship strategy & INR fee architecture...")

                        advisory_text = generate_sponsorship_advice(
                            active_prompt,
                            target_category,
                            analyzed_creators,
                            gemini_api_key=custom_gemini_key
                        )

                        status_container.update(label="✅ Analysis & Strategy Complete!", state="complete")
                        st.markdown(advisory_text)

                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": advisory_text,
                            "creators": analyzed_creators
                        })
                        st.rerun()

                except Exception as e:
                    status_container.update(label="❌ Error analyzing creators", state="error")
                    error_msg = f"**Error encountered during evaluation:** {str(e)}\n\nPlease ensure your YouTube API Key is configured in `.env` or `st.secrets`."
                    st.error(error_msg)
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "creators": []
                    })

    # =========================================================
    # SECTION 3: MANUAL CHANNEL & VIDEO ANALYZER
    # =========================================================
    elif st.session_state.current_page == "analyzer":
        st.subheader("📊 Manual Channel & Video Sponsorship Deep-Dive")
        st.caption("Deep-dive into a single YouTube channel with upload heatmaps, keyword view multipliers, and sponsorship intelligence.")

        with st.sidebar:
            st.header("Search & Scope")
            handle_input = st.text_input("Enter YouTube Handle or URL:", value="@mkbhd")
            max_videos = st.slider("Max Videos to Fetch:", min_value=50, max_value=500, value=150, step=50)
            subtitle_sample = st.slider("Subtitles Sample Size:", min_value=3, max_value=20, value=10, step=1, help="Number of recent video transcripts to analyze for ad categories and brand fit.")
            analyze_btn = st.button("Run Deep Analysis 🚀", type="primary", use_container_width=True)

        if analyze_btn or handle_input:
            try:
                api_client = YouTubeAPIClient()

                with st.spinner("Fetching channel metadata & subscriber stats..."):
                    channel_info = get_cached_channel_info(api_client.api_key, handle_input)

                st.markdown(f"### Channel: **{channel_info['title']}** (`{channel_info['custom_url']}`)")

                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                m_col1.metric("Subscribers", f"{channel_info['subscriber_count']:,}")
                m_col2.metric("Total Channel Uploads", f"{channel_info['total_videos']:,}")
                m_col3.metric("Lifetime Views", f"{channel_info['view_count']:,}")
                analyzed_window = min(max_videos, channel_info['total_videos'])
                m_col4.metric("Analyzing Recent Window", f"{analyzed_window} videos")

                with st.spinner("Extracting and engineering video metrics..."):
                    raw_videos = get_cached_recent_videos(
                        api_client.api_key,
                        channel_info["uploads_playlist_id"],
                        max_results=max_videos
                    )
                    df = process_video_dataframe(raw_videos)

                if df.empty:
                    st.warning("No public video data found for this channel.")
                else:
                    video_ids = [v["id"] for v in raw_videos if "id" in v]
                    
                    with st.spinner("Ingesting sampled video subtitles & spoken dialogue..."):
                        sampled_subtitles = get_cached_subtitles(
                            tuple(video_ids),
                            sample_size=subtitle_sample,
                            fallback_snippets_json=json.dumps(raw_videos[:subtitle_sample])
                        )
                        sub_breakdown = get_subtitles_breakdown(
                            video_ids,
                            sample_size=subtitle_sample,
                            fallback_snippets=raw_videos[:subtitle_sample]
                        )

                    ad_categories = detect_ad_categories(df, sampled_subtitles)
                    eligibility = evaluate_sponsorship_eligibility(df, channel_info, sampled_subtitles)
                    costs = estimate_sponsorship_costs(
                        df,
                        channel_info,
                        ad_categories["primary_category"],
                        eligibility["score"]
                    )

                    st.divider()

                    st.markdown("## 🎯 Sponsorship Intelligence Panel")
                    
                    spon_col1, spon_col2 = st.columns([1, 1])

                    with spon_col1:
                        st.markdown("#### 🛡️ Sponsorship Eligibility (\"Worth It\" Score)")
                        badge_style = "badge-eligible" if "Eligible" in eligibility["verdict"] else (
                            "badge-borderline" if "Borderline" in eligibility["verdict"] else "badge-not-recommended"
                        )
                        st.markdown(f"""
                        <div>
                            <span class="{badge_style}" style="font-size: 16px; padding: 6px 16px;">
                                {eligibility['verdict']} — {eligibility['score']} / 100
                            </span>
                        </div>
                        """, unsafe_allow_html=True)

                        st.markdown("**Core Evaluation Factors:**")
                        for r in eligibility["reasons"]:
                            st.markdown(f"- {r}")

                        st.markdown("#### 🏷️ Recommended Ad Categories")
                        st.markdown(f"<span class='category-pill'>Primary: {ad_categories['primary_category']}</span> <span class='category-pill'>Secondary: {ad_categories['secondary_category']}</span>", unsafe_allow_html=True)
                        if ad_categories.get("top_categories"):
                            with st.expander("View Category Keyword Affinity Breakdown"):
                                for cat_item in ad_categories["top_categories"]:
                                    st.markdown(f"**{cat_item['category']}** (Score: `{cat_item['score']}`): {', '.join(cat_item['keywords'])}")

                    with spon_col2:
                        st.markdown("#### 💰 Approximate Sponsorship Fee (₹ INR)")
                        st.caption("AI-estimated market benchmarks based on Indian creator economy CPMs, median view consistency, and category demand.")

                        fee_c1, fee_c2 = st.columns(2)
                        fee_c1.metric("Standard 30–60s Shoutout", f"{costs['integrated_shoutout_range'][0]} – {costs['integrated_shoutout_range'][1]}")
                        fee_c2.metric("Dedicated Video Range", f"{costs['dedicated_video_range'][0]} – {costs['dedicated_video_range'][1]}")

                        fee_c3, fee_c4 = st.columns(2)
                        fee_c3.metric("Paid Ad Usage Rights (30–90d)", f"{costs['usage_rights_range'][0]} – {costs['usage_rights_range'][1]}")
                        fee_c4.metric("Benchmark Niche CPM", f"₹{costs['cpm_bracket_inr'][0]} – ₹{costs['cpm_bracket_inr'][1]}")

                        st.info(f"💡 **Performance Milestone Formula:** {costs['performance_bonus_benchmark']}")

                        if st.button("⭐ Save Channel to Campaign Shortlist", key="manual_save_btn", use_container_width=True):
                            creator_dict = {
                                "handle": channel_info["custom_url"],
                                "title": channel_info["title"],
                                "subscribers": channel_info["subscriber_count"],
                                "median_views": eligibility["median_views"],
                                "primary_category": ad_categories["primary_category"],
                                "eligibility_verdict": eligibility["verdict"],
                                "shoutout_range_inr": costs["integrated_shoutout_range"]
                            }
                            if not any(item.get("handle") == creator_dict["handle"] for item in st.session_state.shortlist):
                                st.session_state.shortlist.append(creator_dict)
                                st.toast(f"Saved {channel_info['title']} to your shortlist!", icon="⭐")
                            else:
                                st.toast("Channel is already in your shortlist.", icon="ℹ️")

                    st.divider()

                    with st.expander("📝 Sampled Subtitles & Speech Analysis Details", expanded=False):
                        sub_c1, sub_c2, sub_c3 = st.columns(3)
                        sub_c1.metric("Videos Sampled", f"{sub_breakdown['total_sampled']}")
                        sub_c2.metric("Captions Captured", f"{sub_breakdown['captions_captured']}")
                        sub_c3.metric("Metadata Fallbacks", f"{sub_breakdown['fallbacks_used']}")

                        st.markdown("**Sampled Video Excerpt:**")
                        st.text_area("Transcript Preview", sampled_subtitles[:1500], height=160, disabled=True)

                    st.divider()

                    st.markdown("### 📈 Core Viewership & Engagement KPIs")
                    avg_views = int(df["views"].mean())
                    avg_likes = int(df["likes"].mean())
                    top_day = df.groupby("day_of_week")["views"].mean().idxmax() if not df.empty else "N/A"

                    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                    kpi1.metric("Average Views", f"{avg_views:,}")
                    kpi2.metric("Median Views", f"{int(df['views'].median()):,}")
                    kpi3.metric("Average Likes", f"{avg_likes:,}")
                    kpi4.metric("Best Performing Day", top_day)

                    chart_left, chart_right = st.columns(2)
                    with chart_left:
                        schedule_fig = create_schedule_heatmap(df)
                        if schedule_fig:
                            st.plotly_chart(schedule_fig, use_container_width=True)
                        else:
                            st.info("Insufficient timestamp distribution to generate schedule heatmap.")

                    with chart_right:
                        kw_df = extract_keyword_performance(df)
                        kw_fig = create_keyword_chart(kw_df)
                        if kw_fig:
                            st.plotly_chart(kw_fig, use_container_width=True)
                        else:
                            st.info("Not enough repeating keywords found in recent video titles.")

                    trend_fig = create_views_trend_chart(df)
                    if trend_fig:
                        st.plotly_chart(trend_fig, use_container_width=True)

                    with st.expander("📋 View Analyzed Video Data Table"):
                        st.dataframe(
                            df[["title", "published_at", "views", "likes", "comments", "like_ratio (%)", "comment_ratio (%)"]],
                            use_container_width=True
                        )

            except Exception as e:
                st.error(f"Error analyzing channel: {str(e)}")

    # =========================================================
    # SECTION 4: ABOUT US
    # =========================================================
    elif st.session_state.current_page == "about":
        st.subheader("ℹ️ About CreatorMatch AI")
        st.markdown("""
        **CreatorMatch AI** is an advanced YouTube sponsorship intelligence platform engineered for 
        brands, performance marketing agencies, and creator economy strategists.

        ---

        ### 🔬 Our Methodology & Technology Stack

        1. **Official YouTube Data API v3 Ingestion**
           - Eliminates untrusted web scraping by pulling verified public statistics directly from Google's official YouTube API.
           - Gathers channel statistics, subscriber volume, recent uploads, exact view counts, like ratios, and comment counts.

        2. **Deep Transcript & Subtitle NLP**
           - Powered by `youtube-transcript-api` to inspect genuine spoken dialogue across recent videos.
           - Categorizes authentic product niche alignment (Tech, Fintech, EdTech, Fitness, Gaming, etc.) and guards against brand safety risks.
           - Gracefully falls back to rich video titles and descriptions when creators disable closed captions.

        3. **Indian Creator Economy (₹ INR) Pricing Engine**
           - Calculates accurate Indian Rupee sponsorship ranges based on:
             - **Median View Baselines:** Weighted at 70% median + 30% mean to prevent viral outlier distortion.
             - **Category-Specific CPM Tiers:** Higher tiers for high-intent niches like Finance and Tech; calibrated tiers for Lifestyle and Entertainment.
             - **Engagement Multipliers:** Adjusts rates up or down based on verified audience engagement depth.
             - **Deliverable Architecture:** Provides clear ranges for standard 30–60s integrations, dedicated videos, and digital paid ad usage rights.

        4. **AI Sponsorship Chat & Multi-Channel Ranking**
           - Connects with Google Gemini LLMs to synthesize competitive creator rankings, pitch hooks, and budget optimization strategies.
           - Built with automated fallbacks to ensure reliable executive intelligence even when external LLM endpoints are unavailable.
        """)

    # =========================================================
    # SECTION 5: CONTACT US
    # =========================================================
    elif st.session_state.current_page == "contact":
        st.subheader("📬 Contact CreatorMatch AI Advisory")
        st.caption("Looking for bespoke YouTube sponsorship strategy, agency white-label solutions, or API integration?")

        c_form_col1, c_form_col2 = st.columns([2, 1])

        with c_form_col1:
            with st.form("contact_form"):
                name = st.text_input("Your Full Name:")
                email = st.text_input("Corporate / Agency Email:")
                company = st.text_input("Brand or Agency Name:")
                budget = st.selectbox(
                    "Estimated Monthly YouTube Sponsorship Budget:",
                    ["Under ₹2 Lakh", "₹2 Lakh – ₹10 Lakh", "₹10 Lakh – ₹50 Lakh", "₹50 Lakh+"]
                )
                message = st.text_area("Campaign Goals / Inquiries:", placeholder="Tell us about the creators or campaign you want to execute...")
                submitted = st.form_submit_button("Send Inquiry 🚀", type="primary")

                if submitted:
                    if not name or not email:
                        st.warning("Please fill in your name and email address.")
                    else:
                        st.success(f"Thank you, {name}! Your consultation request has been received. Our sponsorship strategist will reach out within 24 hours.")

        with c_form_col2:
            st.markdown("""
            #### 🏢 Agency Partnership Office
            - **Platform:** CreatorMatch AI
            - **Focus:** India & Global YouTube Creator Sponsorships
            - **Email:** partnerships@creatormatch.ai
            - **Turnaround:** Under 24 Business Hours
            
            ---
            💡 *Need help setting up your own YouTube Data API or Gemini keys? Check the `.env.example` in the project root.*
            """)


if __name__ == "__main__":
    run_app()
