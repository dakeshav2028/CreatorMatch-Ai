import os
import re
from googleapiclient.discovery import build
from dotenv import load_dotenv

load_dotenv()


def get_api_key(key_name: str, passed_key: str = None) -> str:
    """Retrieve API key from argument, environment variable, or Streamlit secrets."""
    if passed_key and str(passed_key).strip():
        return str(passed_key).strip().strip('"').strip("'")

    val = os.getenv(key_name)
    if not val:
        try:
            import streamlit as st
            val = st.secrets.get(key_name)
        except Exception:
            val = None

    if val:
        val = str(val).strip().strip('"').strip("'")
    return val or ""


def fetch_sampled_subtitles(
    video_ids: list[str],
    sample_size: int = 10,
    fallback_snippets: list[dict] = None
) -> str:
    """
    Fetches captions/subtitles for up to sample_size recent videos using youtube-transcript-api.
    Gracefully handles missing, disabled, or unavailable captions by falling back to video
    titles and descriptions. Returns a unified text string representation.
    """
    if not video_ids:
        return "No video IDs provided for transcript extraction."

    targets = video_ids[:sample_size]
    fallback_map = {}
    if fallback_snippets:
        for snip in fallback_snippets:
            v_id = snip.get("id")
            if v_id:
                fallback_map[v_id] = {
                    "title": snip.get("title", ""),
                    "description": snip.get("description", "")
                }

    collected_segments = []

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        has_transcript_lib = True
    except ImportError:
        has_transcript_lib = False

    for idx, v_id in enumerate(targets, 1):
        transcript_text = None
        source_label = "Captions"

        if has_transcript_lib:
            try:
                # Support both modern instance fetch (v1.x) and classmethod fetch (v0.x)
                try:
                    ytt = YouTubeTranscriptApi()
                    raw = ytt.fetch(v_id, languages=("en", "hi", "en-US", "en-GB"))
                except (TypeError, AttributeError):
                    raw = YouTubeTranscriptApi.get_transcript(
                        v_id, languages=["en", "hi", "en-US", "en-GB"]
                    )

                # Extract text chunks
                chunks = []
                for entry in raw:
                    if isinstance(entry, dict):
                        chunks.append(entry.get("text", ""))
                    elif hasattr(entry, "text"):
                        chunks.append(getattr(entry, "text", ""))
                    else:
                        chunks.append(str(entry))
                transcript_text = " ".join(chunks).strip()
            except Exception:
                transcript_text = None

        # Fallback if transcript was not available or disabled
        if not transcript_text:
            source_label = "Title & Description Fallback"
            meta = fallback_map.get(v_id, {})
            t = meta.get("title", f"Video {v_id}")
            d = meta.get("description", "")
            # Truncate long descriptions to avoid noise
            d_short = d[:400] if d else ""
            transcript_text = f"Title: {t}. Summary: {d_short}" if d_short else f"Title: {t}"

        # Bound length per video to keep context fast and dense
        words = transcript_text.split()
        if len(words) > 350:
            transcript_text = " ".join(words[:350]) + "..."

        title_info = fallback_map.get(v_id, {}).get("title", f"Video {idx}")
        collected_segments.append(
            f"[Video {idx}: '{title_info}' ({source_label})]\n{transcript_text}"
        )

    return "\n\n".join(collected_segments)


def get_subtitles_breakdown(
    video_ids: list[str],
    sample_size: int = 10,
    fallback_snippets: list[dict] = None
) -> dict:
    """Returns detailed statistics and status for sampled subtitles."""
    targets = video_ids[:sample_size]
    fallback_map = {
        s.get("id"): s for s in (fallback_snippets or []) if s.get("id")
    }

    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        has_transcript_lib = True
    except ImportError:
        has_transcript_lib = False

    caption_count = 0
    fallback_count = 0
    sources = []

    for v_id in targets:
        meta = fallback_map.get(v_id, {})
        title = meta.get("title", f"ID: {v_id}")
        captured = False

        if has_transcript_lib:
            try:
                try:
                    ytt = YouTubeTranscriptApi()
                    raw = ytt.fetch(v_id, languages=("en", "hi", "en-US", "en-GB"))
                except Exception:
                    raw = YouTubeTranscriptApi.get_transcript(v_id, languages=["en", "hi"])
                if raw:
                    caption_count += 1
                    captured = True
                    sources.append({"id": v_id, "title": title, "type": "Subtitles Captured"})
            except Exception:
                captured = False

        if not captured:
            fallback_count += 1
            sources.append({"id": v_id, "title": title, "type": "Metadata Fallback"})

    return {
        "total_sampled": len(targets),
        "captions_captured": caption_count,
        "fallbacks_used": fallback_count,
        "sources": sources
    }


class YouTubeAPIClient:
    """Client for interacting with YouTube Data API v3."""

    def __init__(self, api_key: str = None):
        self.api_key = get_api_key("YOUTUBE_API_KEY", api_key)
        if not self.api_key:
            raise ValueError(
                "YouTube API Key not found. Please set YOUTUBE_API_KEY in your .env or st.secrets."
            )
        self.youtube = build("youtube", "v3", developerKey=self.api_key)

    def get_channel_info(self, handle: str) -> dict:
        """
        Resolves a handle, custom URL, or channel ID to channel details and uploads playlist ID.
        Supports inputs like '@mkbhd', 'mkbhd', 'https://youtube.com/@mkbhd', or 'UC...'.
        """
        clean_handle = (
            handle.strip()
            .replace("https://www.youtube.com/", "")
            .replace("http://www.youtube.com/", "")
            .replace("https://youtube.com/", "")
            .replace("http://youtube.com/", "")
            .replace("c/", "")
            .replace("user/", "")
            .strip()
        )

        # Remove leading @ for search/handle API calls
        handle_tag = clean_handle.replace("@", "").strip()

        item = None

        # Strategy 1: Check if direct Channel ID (starts with UC and len >= 20)
        if clean_handle.startswith("UC") and len(clean_handle) >= 20:
            req = self.youtube.channels().list(
                part="snippet,contentDetails,statistics",
                id=clean_handle
            )
            res = req.execute()
            if res.get("items"):
                item = res["items"][0]

        # Strategy 2: Query via forHandle
        if not item and handle_tag:
            try:
                req = self.youtube.channels().list(
                    part="snippet,contentDetails,statistics",
                    forHandle=handle_tag
                )
                res = req.execute()
                if res.get("items"):
                    item = res["items"][0]
            except Exception:
                item = None

        # Strategy 3: Query via forUsername (legacy handles)
        if not item and handle_tag:
            try:
                req = self.youtube.channels().list(
                    part="snippet,contentDetails,statistics",
                    forUsername=handle_tag
                )
                res = req.execute()
                if res.get("items"):
                    item = res["items"][0]
            except Exception:
                item = None

        # Strategy 4: Fallback search if still not found
        if not item and handle_tag:
            search_req = self.youtube.search().list(
                part="snippet",
                q=handle_tag,
                type="channel",
                maxResults=1
            )
            search_res = search_req.execute()
            if search_res.get("items"):
                found_id = search_res["items"][0]["snippet"]["channelId"]
                req = self.youtube.channels().list(
                    part="snippet,contentDetails,statistics",
                    id=found_id
                )
                res = req.execute()
                if res.get("items"):
                    item = res["items"][0]

        if not item:
            raise ValueError(
                f"Could not find YouTube channel for '{handle}'. Please verify the handle or URL."
            )

        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        content_details = item.get("contentDetails", {})
        related = content_details.get("relatedPlaylists", {})

        return {
            "channel_id": item["id"],
            "title": snippet.get("title", ""),
            "description": snippet.get("description", ""),
            "custom_url": snippet.get("customUrl", f"@{handle_tag}"),
            "thumbnail_url": snippet.get("thumbnails", {}).get("medium", {}).get("url", ""),
            "uploads_playlist_id": related.get("uploads", ""),
            "total_videos": int(stats.get("videoCount", 0)),
            "subscriber_count": int(stats.get("subscriberCount", 0)),
            "view_count": int(stats.get("viewCount", 0))
        }

    def fetch_recent_videos(self, playlist_id: str, max_results: int = 500) -> list[dict]:
        """Fetches up to max_results videos in batches of 50 to conserve API quota."""
        video_ids = []
        next_page_token = None

        # Fetch Video IDs from Uploads Playlist
        while len(video_ids) < max_results:
            fetch_count = min(50, max_results - len(video_ids))
            request = self.youtube.playlistItems().list(
                part="contentDetails",
                playlistId=playlist_id,
                maxResults=fetch_count,
                pageToken=next_page_token
            )
            response = request.execute()
            for item in response.get("items", []):
                v_id = item.get("contentDetails", {}).get("videoId")
                if v_id:
                    video_ids.append(v_id)
            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        # Batch Fetch Video Details (50 IDs per call)
        video_data = []
        for i in range(0, len(video_ids), 50):
            batch_ids = video_ids[i:i + 50]
            request = self.youtube.videos().list(
                part="snippet,statistics",
                id=",".join(batch_ids)
            )
            response = request.execute()

            for item in response.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                video_data.append({
                    "id": item["id"],
                    "title": snippet.get("title", ""),
                    "description": snippet.get("description", ""),
                    "published_at": snippet.get("publishedAt", ""),
                    "views": int(stats.get("viewCount", 0)),
                    "likes": int(stats.get("likeCount", 0)),
                    "comments": int(stats.get("commentCount", 0))
                })
        return video_data

    def fetch_subtitles(
        self,
        video_ids: list[str],
        sample_size: int = 10,
        fallback_snippets: list[dict] = None
    ) -> str:
        """Helper delegating to fetch_sampled_subtitles."""
        return fetch_sampled_subtitles(video_ids, sample_size, fallback_snippets)
