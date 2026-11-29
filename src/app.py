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
# Helper: Format Compact Human-Readable Numbers
# ---------------------------------------------------------
def format_compact_number(num: int or float) -> str:
    """Formats large subscriber / view numbers into clean, human-readable strings like 21.50M or 5.93B."""
    if num is None:
        return "0"
    num = float(num)
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 100_000:
        return f"{num / 100_000:.2f} Lakh"
    elif num >= 1_000:
        return f"{int(num):,}"
    return str(int(num))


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


try:
    st.set_page_config(
        page_title="CreatorMatch AI | YouTube Sponsorship Platform",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
except Exception:
    pass


def run_app():
    """Main execution function invoked on every Streamlit script run."""
    # ---------------------------------------------------------
    # Custom CSS: Single-line Touch Nav Buttons & Zero-Clipping Metrics
    # ---------------------------------------------------------
    st.markdown("""
    <style>
        /* 1. Enforce Single-Line Navigation Touch Buttons */
        div[data-testid="stHorizontalBlock"] .stButton > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 8px 10px !important;
            white-space: nowrap !important;
            word-break: keep-all !important;
            text-overflow: clip !important;
            font-size: 13.5px !important;
            transition: all 0.2s ease-in-out !important;
            border: 1px solid #30363D !important;
            display: inline-flex !important;
            justify-content: center !important;
            align-items: center !important;
            width: 100% !important;
            min-height: 40px !important;
        }
        div[data-testid="stHorizontalBlock"] .stButton > button * {
            white-space: nowrap !important;
            word-break: keep-all !important;
            font-size: 13.5px !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div[data-testid="stHorizontalBlock"] .stButton > button:hover {
            border-color: #FF4B4B !important;
            color: #FF4B4B !important;
            transform: translateY(-1px);
        }
        
        /* 2. Zero-Clipping Metric Cards (No Ellipsis Truncation) */
        div[data-testid="stMetric"] {
            background-color: #0E1117;
            border: 1px solid #262730;
            padding: 14px 16px;
            border-radius: 12px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.25);
            min-width: 0 !important;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div,
        div[data-testid="stMetricValue"] * {
            font-size: 1.25rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            word-break: break-word !important;
            line-height: 1.25 !important;
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] * {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            font-size: 0.88rem !important;
            line-height: 1.25 !important;
            color: #8B949E !important;
        }
        
        /* Navigation Brand */
        .top-brand {
            font-size: 24px;
            font-weight: 800;
            background: linear-gradient(90deg, #FF4B4B, #FF8A00);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 2px;
            display: inline-block;
            white-space: nowrap;
        }
        .top-subbrand {
            font-size: 12px;
            color: #9E9E9E;
            font-weight: 500;
            letter-spacing: 0.4px;
            white-space: nowrap;
        }

        /* Status & Eligibility Badges */
        .badge-eligible {
            background-color: #1b5e20;
            color: #a5d6a7;
            padding: 5px 14px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-borderline {
            background-color: #f57f17;
            color: #fff9c4;
            padding: 5px 14px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-not-recommended {
            background-color: #b71c1c;
            color: #ffcdd2;
            padding: 5px 14px;
            border-radius: 14px;
            font-size: 13px;
            font-weight: 700;
            display: inline-block;
        }
        .category-pill {
            background-color: #1F2937;
            color: #60A5FA;
            padding: 4px 12px;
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
            background: linear-gradient(135deg, rgba(255, 75, 75, 0.08) 0%, rgba(31, 41, 55, 0.45) 100%);
            border: 1px solid rgba(255, 75, 75, 0.25);
            border-radius: 16px;
            margin-bottom: 24px;
        }
        .hero-title {
            font-size: 34px;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .hero-subtitle {
            font-size: 15px;
            color: #D1D5DB;
            margin-top: 10px;
            max-width: 880px;
            line-height: 1.55;
        }

        /* Balanced Workflow Cards */
        .workflow-card {
            background: #161B22;
            border: 1px solid #30363D;
            border-radius: 14px;
            padding: 24px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }
        .workflow-card-header {
            font-size: 20px;
            font-weight: 700;
            color: #FFFFFF;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .workflow-card-body {
            font-size: 14px;
            color: #C9D1D9;
            line-height: 1.6;
            margin-bottom: 16px;
        }
        .workflow-feature-list {
            list-style: none;
            padding-left: 0;
            margin: 12px 0;
            color: #C9D1D9;
            font-size: 14px;
        }
        .workflow-feature-list li {
            padding: 4px 0;
            display: flex;
            align-items: flex-start;
            gap: 6px;
        }

        /* In-Page Search Box */
        .search-panel-box {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 14px;
            padding: 22px 24px;
            margin-bottom: 24px;
        }
    </style>
    """, unsafe_allow_html=True)

    # ---------------------------------------------------------
    # Session State Initialization
    # ---------------------------------------------------------
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"

    # Backward compatibility
    st.session_state.current_page = st.session_state.active_page

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Welcome to the CreatorMatch AI Sponsorship Copilot!**\n\n"
                    "I evaluate YouTube creators for brand sponsorships, rank shortlisted channels by audience affinity, "
                    "and calculate realistic **₹ INR pricing benchmarks** for standard integrations, dedicated videos, and digital usage rights.\n\n"
                    "👉 **Try one of the starter prompts above**, or ask: *'Compare @mkbhd and @Mrwhosetheboss for a new smartwatch launch'*, "
                    "or *'Find the best personal finance YouTuber between @warikoo and @akshatshrivastava'*."
                ),
                "creators": []
            }
        ]

    if "shortlist" not in st.session_state:
        st.session_state.shortlist = []

    if "is_demo_logged_in" not in st.session_state:
        st.session_state.is_demo_logged_in = False

    if "demo_role" not in st.session_state:
        st.session_state.demo_role = "Brand Marketer"

    if "show_login_drawer" not in st.session_state:
        st.session_state.show_login_drawer = False

    if "show_shortlist_drawer" not in st.session_state:
        st.session_state.show_shortlist_drawer = False

    def set_page(page_name: str):
        st.session_state.active_page = page_name
        st.session_state.current_page = page_name
        st.rerun()

    # ---------------------------------------------------------
    # Clean Single-Line Touch Navigation Bar
    # ---------------------------------------------------------
    header_col1, header_col2 = st.columns([2.8, 9.2])

    with header_col1:
        st.markdown('<div class="top-brand">🎯 CreatorMatch AI</div>', unsafe_allow_html=True)
        st.markdown('<div class="top-subbrand">YouTube Sponsorship Intelligence</div>', unsafe_allow_html=True)

    with header_col2:
        # 6 Single-Line Touch Buttons with ample horizontal space
        n1, n2, n3, n4, n5, n6 = st.columns(6)
        current = st.session_state.active_page

        with n1:
            if st.button("🏠 Home", type="primary" if current == "Home" else "secondary", use_container_width=True):
                set_page("Home")

        with n2:
            if st.button("💬 AI Chat", type="primary" if current == "AI Chat" else "secondary", use_container_width=True):
                set_page("AI Chat")

        with n3:
            if st.button("📊 Manual", type="primary" if current == "Manual Analyzer" else "secondary", use_container_width=True):
                set_page("Manual Analyzer")

        with n4:
            if st.button("ℹ️ About", type="primary" if current == "About Us" else "secondary", use_container_width=True):
                set_page("About Us")

        with n5:
            if st.button("📬 Contact", type="primary" if current == "Contact" else "secondary", use_container_width=True):
                set_page("Contact")

        with n6:
            login_label = "👤 Account" if st.session_state.is_demo_logged_in else "🔑 Login"
            if st.button(login_label, type="primary" if current == "Login" or st.session_state.show_login_drawer else "secondary", use_container_width=True):
                st.session_state.show_login_drawer = not st.session_state.show_login_drawer
                st.rerun()

    st.divider()

    # Optional Login / Account Drawer
    if st.session_state.show_login_drawer:
        with st.expander("👤 Demo Account & Shortlist Management", expanded=True):
            log_c1, log_c2, log_c3 = st.columns([1, 1, 1])
            with log_c1:
                st.markdown(f"**Status:** {'🟢 Logged in as Demo User' if st.session_state.is_demo_logged_in else '⚪ Guest Mode'}")
                if st.session_state.is_demo_logged_in:
                    st.markdown(f"**Active Persona:** `{st.session_state.demo_role}`")
                else:
                    st.caption("Login unlocks saving shortlisted creators to session state.")
            with log_c2:
                role_choice = st.selectbox(
                    "Switch User Persona:",
                    ["Brand Marketer", "Agency Media Planner", "Sponsorship Strategist"],
                    index=0
                )
                st.session_state.demo_role = role_choice
            with log_c3:
                st.write("")
                st.write("")
                if st.session_state.is_demo_logged_in:
                    if st.button("Log Out 🚪", use_container_width=True):
                        st.session_state.is_demo_logged_in = False
                        st.session_state.show_login_drawer = False
                        st.rerun()
                else:
                    if st.button("Log In (Demo Access) 🔑", type="primary", use_container_width=True):
                        st.session_state.is_demo_logged_in = True
                        st.session_state.show_login_drawer = False
                        st.rerun()
        st.divider()

    # =========================================================
    # SECTION 1: HOME / OVERVIEW
    # =========================================================
    if st.session_state.active_page == "Home":
        st.markdown("""
        <div class="hero-container">
            <div class="hero-title">Discover, Vet & Price YouTube Sponsorships with Data-Driven Intelligence</div>
            <div class="hero-subtitle">
                Eliminate creator sponsorship guesswork. Evaluate YouTubers with official YouTube Data API v3 statistics, 
                transcript speech NLP for authentic brand safety, and Indian creator economy (₹ INR) CPM cost estimation.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ⚡ Choose Your Sponsorship Analysis Workflow")

        card_col1, card_col2 = st.columns(2)

        # Card 1: AI Sponsorship Copilot
        with card_col1:
            st.markdown("""
            <div class="workflow-card">
                <div>
                    <div class="workflow-card-header">
                        <span>💬</span> AI Sponsorship Copilot & Ranker
                    </div>
                    <div class="workflow-card-body">
                        Engage in natural-language multi-creator evaluation. Compare competitors, allocate campaign budgets, and generate tailored creative pitch angles powered by Gemini LLM reasoning.
                    </div>
                    <ul class="workflow-feature-list">
                        <li>⚡ <strong>Comparative Multi-Channel Scoring:</strong> Evaluate up to 5 creators side-by-side from a single query.</li>
                        <li>🎯 <strong>Smart URL/Handle Extraction:</strong> Automatically detects <code>@handles</code> and full YouTube URLs.</li>
                        <li>🏆 <strong>Ranked Leaderboard (#1 to #N):</strong> Prioritizes creators by audience fit, reach stability, and cost ROI.</li>
                        <li>💡 <strong>Creative Narrative Hooks:</strong> Recommends specific sponsorship integration angles per creator.</li>
                        <li>💰 <strong>Total Campaign Budget Architecture:</strong> Aggregate ₹ INR shortlist budgets with milestone bonus recommendations.</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🚀 Launch AI Sponsorship Chat", type="primary", use_container_width=True, key="home_btn_chat"):
                set_page("AI Chat")

        # Card 2: Manual Channel & Video Analyzer (Equal depth & visual polish)
        with card_col2:
            st.markdown("""
            <div class="workflow-card">
                <div>
                    <div class="workflow-card-header">
                        <span>📊</span> Manual Channel & Video Deep-Dive
                    </div>
                    <div class="workflow-card-body">
                        Conduct exhaustive single-creator auditing. Inspect granular performance metrics, posting heatmaps, title keyword multipliers, and speech-level brand safety intelligence.
                    </div>
                    <ul class="workflow-feature-list">
                        <li>🔍 <strong>Full Single-Channel Deep Dive:</strong> Granular ingestion of up to 500 recent video uploads.</li>
                        <li>🕒 <strong>Upload Schedule Heatmap:</strong> Interactive Plotly day-of-week & hour-of-day viewership matrix.</li>
                        <li>🏷️ <strong>Title Keyword & Engagement Analytics:</strong> Uncovers outperforming words, like ratios (%), and comment rates.</li>
                        <li>🛡️ <strong>Subtitle-based Ad-Category Fit:</strong> Transcripts NLP assigning a 0–100 "Worth It" Sponsorship Verdict.</li>
                        <li>💸 <strong>Approximate ₹ INR Fee Range & CSV Export:</strong> 30–60s shoutout and dedicated rates with 1-click CSV download.</li>
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("📈 Launch Manual Deep-Dive Analyzer", type="secondary", use_container_width=True, key="home_btn_manual"):
                set_page("Manual Analyzer")

        st.divider()

        st.markdown("### 🏆 Platform Architecture & Pillars")
        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown("""
            #### 🔒 Verified Data API
            Direct connection to Google's official YouTube Data API v3 guarantees zero unreliable scraping and up-to-date video view metrics.
            """)
        with f2:
            st.markdown("""
            #### 🇮🇳 India-Market Pricing Engine
            Calibrated against real Indian creator economy CPM brackets (Fintech, Tech, Gaming, Fitness, EdTech) with engagement adjustments.
            """)
        with f3:
            st.markdown("""
            #### 📜 Subtitle Transcript NLP
            Ingests spoken dialogue via `youtube-transcript-api` to verify actual topical relevance and guard against brand safety pitfalls.
            """)

    # =========================================================
    # SECTION 2: AI SPONSORSHIP CHAT WORKSPACE (Clutter-Free)
    # =========================================================
    elif st.session_state.active_page == "AI Chat":
        chat_head_c1, chat_head_c2 = st.columns([9, 3])
        with chat_head_c1:
            st.subheader("💬 AI Sponsorship Copilot & Multi-Creator Ranker")
            st.caption("Ask natural-language comparative questions, request budget allocations, or evaluate creators for a brand launch.")
        with chat_head_c2:
            shortlist_len = len(st.session_state.shortlist)
            if st.button(f"⭐ Shortlist ({shortlist_len})", use_container_width=True):
                st.session_state.show_shortlist_drawer = not st.session_state.show_shortlist_drawer
                st.rerun()

        if st.session_state.show_shortlist_drawer:
            with st.expander("⭐ Shortlisted Creators", expanded=True):
                if not st.session_state.shortlist:
                    st.info("No creators shortlisted yet. Click '⭐ Shortlist' on any creator card to bookmark them.")
                else:
                    sl_df = pd.DataFrame(st.session_state.shortlist)
                    display_cols = [c for c in ["handle", "title", "subscribers", "median_views", "primary_category", "eligibility_verdict", "shoutout_range_inr"] if c in sl_df.columns]
                    st.dataframe(sl_df[display_cols], use_container_width=True)
                    if st.button("Clear Shortlist 🗑️"):
                        st.session_state.shortlist = []
                        st.rerun()

        yt_key = get_api_key("YOUTUBE_API_KEY")
        gemini_key = get_api_key("GEMINI_API_KEY")

        if not yt_key:
            st.warning(
                "⚠️ **YouTube API Key is missing!** YouTube Data API calls will fail. "
                "Please add `YOUTUBE_API_KEY=\"AIza...\"` to your `.env` file or Streamlit Cloud Secrets."
            )
        if not gemini_key:
            st.info(
                "💡 **Gemini API Key not detected in environment.** "
                "The engine will run in **Deterministic Analytical Mode** (rule-based ranking & cost estimation). "
                "To enable full generative LLM creative pitch hooks, get a free key at [aistudio.google.com](https://aistudio.google.com) "
                "and set `GEMINI_API_KEY` in `.env` or in the Campaign Refinement expander below."
            )

        st.markdown("**Starter Campaign Queries:**")
        chip1, chip2, chip3 = st.columns(3)
        starter_query = None

        with chip1:
            if st.button("📱 Tech: Compare @mkbhd and @Mrwhosetheboss", use_container_width=True):
                starter_query = "Compare @mkbhd and @Mrwhosetheboss for a flagship smartphone launch. Which creator offers better engagement and cost efficiency?"
        with chip2:
            if st.button("💰 Fintech: Compare @warikoo and @akshatshrivastava", use_container_width=True):
                starter_query = "Compare @warikoo and @akshatshrivastava for an Indian personal finance and investment app. Recommend pitch angles and INR deliverables."
        with chip3:
            if st.button("🚀 EdTech: @techburner vs @TrakinTech (₹5L Budget)", use_container_width=True):
                starter_query = "We have a ₹5 Lakh budget for a developer coding tool. Compare @techburner and @TrakinTech. How should we allocate the budget?"

        with st.expander("🎯 Campaign Refinement & Handle Input (Optional)", expanded=False):
            rc1, rc2, rc3 = st.columns([1, 1, 1])
            with rc1:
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
            with rc2:
                manual_handles_input = st.text_input(
                    "Optional Creator Handles:",
                    placeholder="@handle1, @handle2, https://youtube.com/@handle3",
                    help="You can enter handles here if not writing them in the chat prompt."
                )
            with rc3:
                custom_gemini_key = st.text_input(
                    "Custom Gemini API Key:",
                    type="password",
                    placeholder="Optional override",
                    help="Supply a custom key if not setting it in .env"
                )

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
                creators = msg.get("creators", [])
                if creators:
                    st.markdown("#### 👥 Creator Benchmark Snapshot")
                    card_cols = st.columns(min(len(creators), 3))
                    for idx, c in enumerate(creators):
                        with card_cols[idx % len(card_cols)]:
                            if c.get("error"):
                                st.error(f"**{c.get('handle')}**: {c.get('error')}")
                                continue

                            badge_class = "badge-eligible" if "Eligible" in c.get("eligibility_verdict", "") else (
                                "badge-borderline" if "Borderline" in c.get("eligibility_verdict", "") else "badge-not-recommended"
                            )
                            st.markdown(f"""
                            <div class="creator-chat-card">
                                <div style="font-size: 16px; font-weight: 700; color: #FFF;">{c.get('title')}</div>
                                <div style="font-size: 13px; color: #9E9E9E; margin-bottom: 8px;">{c.get('handle')} • {format_compact_number(c.get('subscribers', 0))} subscribers</div>
                                <div><span class="{badge_class}">{c.get('eligibility_verdict')} ({c.get('eligibility_score')}/100)</span></div>
                                <div style="margin-top: 8px; font-size: 13px;">
                                    <strong>Median Views:</strong> {format_compact_number(c.get('median_views', 0))}<br/>
                                    <strong>Like Ratio:</strong> {c.get('like_ratio', 0)}%<br/>
                                    <strong>Niche:</strong> {c.get('primary_category')}<br/>
                                    <strong>Est. Shoutout:</strong> <span style="color: #60A5FA; font-weight: 700;">{c.get('shoutout_range_inr', ('₹0','₹0'))[0]} – {c.get('shoutout_range_inr', ('₹0','₹0'))[1]}</span>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            if st.button(f"⭐ Shortlist {c.get('handle')}", key=f"chat_sl_{c.get('handle')}_{idx}"):
                                if not any(item.get("handle") == c.get("handle") for item in st.session_state.shortlist):
                                    st.session_state.shortlist.append(c)
                                    st.toast(f"Saved {c.get('title')} to campaign shortlist!", icon="⭐")
                                    st.rerun()
                                else:
                                    st.toast(f"{c.get('title')} is already shortlisted.", icon="ℹ️")

        user_input = st.chat_input("Enter your sponsorship question or YouTube handles (e.g. '@techburner vs @TrakinTech for a smartwatch launch')...")
        active_prompt = starter_query or user_input

        if active_prompt:
            st.session_state.chat_messages.append({"role": "user", "content": active_prompt, "creators": []})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                status_box = st.status("🔍 CreatorMatch AI analyzing campaign query...", expanded=True)
                
                try:
                    extracted = extract_handles_from_text(active_prompt)
                    if manual_handles_input:
                        manual_extracted = extract_handles_from_text(manual_handles_input)
                        for m in manual_extracted:
                            if m not in extracted:
                                extracted.append(m)

                    target_category = "" if category_override == "Auto-Detect from Prompt" else category_override

                    if not extracted:
                        status_box.update(label="No handles detected; showing strategic advice...", state="complete")
                        response_text = (
                            "💡 **I noticed you didn't mention specific creator handles or URLs in your query.**\n\n"
                            "To evaluate specific YouTubers, include their `@handles` or channel URLs directly "
                            "(e.g. *'Compare @techburner and @TrakinTech'*), or enter them in the **Campaign Refinement** expander above.\n\n"
                            "**Top Creator Benchmarks You Can Try Right Now:**\n"
                            "- **Tech & Gadgets:** `@mkbhd`, `@techburner`, `@TrakinTech`, `@Mrwhosetheboss`\n"
                            "- **Fintech & Investing:** `@warikoo`, `@akshatshrivastava`, `@pranjalkamra`\n"
                            "- **Gaming:** `@mortal`, `@technogamerz`\n"
                            "- **Fitness:** `@JeetSelalLive`, `@GuruMannFitness`"
                        )
                        st.markdown(response_text)
                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": response_text,
                            "creators": []
                        })
                    else:
                        status_box.write(f"Targeting {len(extracted)} creator(s): {', '.join(extracted[:5])}")
                        api_client = YouTubeAPIClient()

                        def update_progress(msg_text):
                            status_box.write(f"⚡ {msg_text}")

                        analyzed_creators = analyze_creators_batch(
                            extracted[:5],
                            api_client,
                            max_videos_per_channel=35,
                            subtitle_sample_size=5,
                            progress_callback=update_progress
                        )

                        status_box.write("🧠 Synthesizing executive sponsorship strategy & INR fee architecture...")

                        advisory_report = generate_sponsorship_advice(
                            active_prompt,
                            target_category,
                            analyzed_creators,
                            gemini_api_key=custom_gemini_key
                        )

                        status_box.update(label="✅ Analysis & Strategy Complete!", state="complete")
                        st.markdown(advisory_report)

                        st.session_state.chat_messages.append({
                            "role": "assistant",
                            "content": advisory_report,
                            "creators": analyzed_creators
                        })
                        st.rerun()

                except Exception as e:
                    status_box.update(label="❌ Error analyzing creators", state="error")
                    err_msg = f"**Error encountered during evaluation:** {str(e)}\n\nPlease ensure your `YOUTUBE_API_KEY` is configured in `.env` or Streamlit Secrets."
                    st.error(err_msg)
                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": err_msg,
                        "creators": []
                    })

    # =========================================================
    # SECTION 3: MANUAL CHANNEL & VIDEO ANALYZER (In-Page Controls)
    # =========================================================
    elif st.session_state.active_page == "Manual Analyzer":
        st.subheader("📊 Manual Channel & Video Sponsorship Deep-Dive")
        st.caption("Deep-dive into a single YouTube channel with upload heatmaps, keyword view multipliers, and sponsorship intelligence.")

        # -----------------------------------------------------
        # IN-PAGE SEARCH & SCOPE CONTROLS (Pixel-Matched to Design)
        # -----------------------------------------------------
        st.markdown("""
        <div style="background-color: #0D1117; border: 1px solid #21262D; border-radius: 8px; padding: 14px 18px; margin-bottom: 16px;">
            <div style="font-size: 15px; font-weight: 700; color: #F0F6FC; margin-bottom: 4px;">
                🔍 Channel Search & Analysis Scope
            </div>
            <div style="font-size: 13px; color: #8B949E;">
                Enter any YouTube handle or URL to evaluate upload timing, title keywords, transcripts, and sponsorship pricing.
            </div>
        </div>
        """, unsafe_allow_html=True)

        search_c1, search_c2 = st.columns([8.2, 3.8])
        with search_c1:
            handle_input = st.text_input(
                "Enter YouTube Handle or URL:",
                value="",
                placeholder="@mkbhd or https://www.youtube.com/@mkbhd",
                label_visibility="collapsed"
            )
        with search_c2:
            analyze_btn = st.button("Run Deep Analysis 🚀", type="primary", use_container_width=True)

        scope_c1, scope_c2 = st.columns(2)
        with scope_c1:
            max_videos = st.slider(
                "Max Videos to Fetch:",
                min_value=50,
                max_value=500,
                value=50,
                step=50,
                help="Recent uploads window to analyze for performance & upload patterns."
            )
        with scope_c2:
            subtitle_sample = st.slider(
                "Subtitles Sample Size:",
                min_value=3,
                max_value=20,
                value=3,
                step=1,
                help="Number of recent video transcripts to sample for ad categories and brand safety."
            )

        # Track manual analysis state
        if "manual_analyzed" not in st.session_state:
            st.session_state.manual_analyzed = False
        if "manual_handle_query" not in st.session_state:
            st.session_state.manual_handle_query = ""

        if analyze_btn:
            if not handle_input.strip():
                st.warning("Please enter a YouTube handle or URL above to begin analysis.")
            else:
                st.session_state.manual_analyzed = True
                st.session_state.manual_handle_query = handle_input.strip()

        # Only execute and render analysis if explicitly requested
        if st.session_state.manual_analyzed and st.session_state.manual_handle_query:
            target_handle = st.session_state.manual_handle_query
            st.divider()

            try:
                api_client = YouTubeAPIClient()

                with st.spinner("Fetching channel metadata & subscriber stats..."):
                    channel_info = get_cached_channel_info(api_client.api_key, target_handle)

                st.markdown(f"### Channel: **{channel_info['title']}** (`{channel_info['custom_url']}`)")

                # Top Channel Metrics - Clean, non-truncated formatting
                sub_count = channel_info.get("subscriber_count", 0)
                sub_text = format_compact_number(sub_count)
                
                total_uploads = channel_info.get("total_videos", 0)
                
                lifetime_views = channel_info.get("view_count", 0)
                views_text = format_compact_number(lifetime_views)
                
                analyzed_window = min(max_videos, total_uploads)

                m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                m_col1.metric("Subscribers", sub_text, help=f"Exact count: {sub_count:,} subscribers")
                m_col2.metric("Total Channel Uploads", f"{total_uploads:,}", help="Total public videos uploaded to this channel.")
                m_col3.metric("Lifetime Views", views_text, help=f"Exact count: {lifetime_views:,} views")
                m_col4.metric("Analyzing Recent Window", f"{analyzed_window} Videos", help="Number of recent uploads pulled for performance auditing.")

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
                            <span class="{badge_style}" style="font-size: 15px; padding: 6px 16px;">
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

                        save_c1, save_c2 = st.columns([1, 1])
                        with save_c1:
                            if st.button("⭐ Save to Shortlist", key="manual_save_btn", use_container_width=True):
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
                        with save_c2:
                            csv_data = df.to_csv(index=False).encode('utf-8')
                            st.download_button(
                                label="📥 Export Video Data (CSV)",
                                data=csv_data,
                                file_name=f"{channel_info['title']}_videos.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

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
                    median_views = int(df["views"].median())
                    top_day = df.groupby("day_of_week")["views"].mean().idxmax() if not df.empty else "N/A"

                    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                    kpi1.metric("Average Views", format_compact_number(avg_views), help=f"Exact average: {avg_views:,}")
                    kpi2.metric("Median Views", format_compact_number(median_views), help=f"Exact median: {median_views:,}")
                    kpi3.metric("Average Likes", format_compact_number(avg_likes), help=f"Exact likes: {avg_likes:,}")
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
    elif st.session_state.active_page == "About Us":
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
    elif st.session_state.active_page == "Contact":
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
