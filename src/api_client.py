import hashlib
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()

_CACHE_TTL_SECONDS = 1800
_CACHE_MAX_ENTRIES = 256
_CACHE_LOCK = threading.RLock()
_MEM_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}

_ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)


def _cache_get(key: tuple[Any, ...]) -> Optional[Any]:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _MEM_CACHE.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if now >= expires_at:
            _MEM_CACHE.pop(key, None)
            return None
        return value


def _cache_set(key: tuple[Any, ...], value: Any, ttl: int = _CACHE_TTL_SECONDS) -> None:
    now = time.monotonic()
    with _CACHE_LOCK:
        if len(_MEM_CACHE) >= _CACHE_MAX_ENTRIES:
            expired = [k for k, (exp, _) in _MEM_CACHE.items() if now >= exp]
            for k in expired:
                _MEM_CACHE.pop(k, None)
            if len(_MEM_CACHE) >= _CACHE_MAX_ENTRIES:
                oldest_key = min(_MEM_CACHE.items(), key=lambda item: item[1][0])[0]
                _MEM_CACHE.pop(oldest_key, None)
        _MEM_CACHE[key] = (now + ttl, value)


def get_api_key(key_name: str, passed_key: Optional[str] = None) -> str:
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


def parse_iso8601_duration(duration: str) -> int:
    """Parses a YouTube ISO-8601 duration string (e.g. 'PT1M30S') into total seconds."""
    if not duration or not isinstance(duration, str):
        return 0
    match = _ISO_DURATION_RE.match(duration.strip())
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _fetch_single_transcript(
    idx: int,
    video_id: str,
    meta: dict,
    has_transcript_lib: bool,
) -> tuple[int, str, dict]:
    """Fetches a single video's transcript with graceful title/description fallback."""
    title = meta.get("title") or f"Video {idx}"
    description = meta.get("description") or ""
    transcript_text = None
    captured = False

    if has_transcript_lib:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi

            try:
                ytt = YouTubeTranscriptApi()
                raw = ytt.fetch(video_id, languages=("en", "hi", "en-US", "en-GB"))
            except (TypeError, AttributeError):
                raw = YouTubeTranscriptApi.get_transcript(
                    video_id, languages=["en", "hi", "en-US", "en-GB"]
                )

            chunks = []
            for entry in raw:
                if isinstance(entry, dict):
                    chunks.append(entry.get("text", ""))
                elif hasattr(entry, "text"):
                    chunks.append(getattr(entry, "text", ""))
                else:
                    chunks.append(str(entry))
            joined = " ".join(chunks).strip()
            if joined:
                transcript_text = joined
                captured = True
        except Exception:
            transcript_text = None
            captured = False

    if not transcript_text:
        source_label = "Title & Description Fallback"
        source_type = "Metadata Fallback"
        d_short = description[:400] if description else ""
        t_label = meta.get("title") or f"Video {video_id}"
        transcript_text = f"Title: {t_label}. Summary: {d_short}" if d_short else f"Title: {t_label}"
    else:
        source_label = "Captions"
        source_type = "Subtitles Captured"

    words = transcript_text.split()
    if len(words) > 350:
        transcript_text = " ".join(words[:350]) + "..."

    segment = f"[Video {idx}: '{title}' ({source_label})]\n{transcript_text}"
    source_entry = {"id": video_id, "title": title, "type": source_type}
    return idx, segment, source_entry


def fetch_subtitles_bundle(
    video_ids: list[str],
    sample_size: int = 10,
    fallback_snippets: Optional[list[dict]] = None,
) -> dict:
    """
    Fetches sampled captions and returns both unified transcript text and breakdown stats
    in a single pass, falling back gracefully to titles/descriptions when captions are unavailable.
    """
    if not video_ids:
        return {
            "text": "No video IDs provided for transcript extraction.",
            "breakdown": {
                "total_sampled": 0,
                "captions_captured": 0,
                "fallbacks_used": 0,
                "sources": [],
            },
        }

    targets = video_ids[:sample_size]
    cache_key = ("subtitles_bundle", tuple(targets))
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    fallback_map = {
        snip["id"]: {
            "title": snip.get("title", ""),
            "description": snip.get("description", ""),
        }
        for snip in (fallback_snippets or [])
        if isinstance(snip, dict) and snip.get("id")
    }

    try:
        import youtube_transcript_api  # noqa: F401
        has_transcript_lib = True
    except ImportError:
        has_transcript_lib = False

    results: list[Optional[tuple[int, str, dict]]] = [None] * len(targets)
    worker_count = min(4, len(targets)) if has_transcript_lib and len(targets) > 1 else 1

    if worker_count > 1:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _fetch_single_transcript,
                    idx,
                    v_id,
                    fallback_map.get(v_id, {}),
                    has_transcript_lib,
                )
                for idx, v_id in enumerate(targets, 1)
            ]
            for pos, future in enumerate(futures):
                results[pos] = future.result()
    else:
        for pos, v_id in enumerate(targets):
            results[pos] = _fetch_single_transcript(
                pos + 1, v_id, fallback_map.get(v_id, {}), has_transcript_lib
            )

    segments = []
    sources = []
    caption_count = 0
    fallback_count = 0

    for item in results:
        if not item:
            continue
        _, segment, source_entry = item
        segments.append(segment)
        sources.append(source_entry)
        if source_entry["type"] == "Subtitles Captured":
            caption_count += 1
        else:
            fallback_count += 1

    bundle = {
        "text": "\n\n".join(segments),
        "breakdown": {
            "total_sampled": len(targets),
            "captions_captured": caption_count,
            "fallbacks_used": fallback_count,
            "sources": sources,
        },
    }
    _cache_set(cache_key, bundle)
    return bundle


def fetch_sampled_subtitles(
    video_ids: list[str],
    sample_size: int = 10,
    fallback_snippets: Optional[list[dict]] = None,
) -> str:
    """Returns unified sampled transcript/subtitle text for up to sample_size videos."""
    return fetch_subtitles_bundle(video_ids, sample_size, fallback_snippets)["text"]


def get_subtitles_breakdown(
    video_ids: list[str],
    sample_size: int = 10,
    fallback_snippets: Optional[list[dict]] = None,
) -> dict:
    """Returns detailed statistics and status for sampled subtitles."""
    return fetch_subtitles_bundle(video_ids, sample_size, fallback_snippets)["breakdown"]


def _extract_channel_identifier(raw_input: str) -> tuple[Optional[str], str]:
    """
    Parses a YouTube handle, URL, or channel ID into `(channel_id_or_none, handle_tag)`.
    """
    text = (raw_input or "").strip()
    if not text:
        return None, ""

    if "youtube.com" in text.lower() or "youtu.be" in text.lower():
        if not text.startswith(("http://", "https://")):
            text = f"https://{text}"
        parsed = urlparse(text)
        segments = [seg for seg in parsed.path.split("/") if seg]
        if segments:
            first = segments[0]
            if first == "channel" and len(segments) > 1:
                return segments[1], segments[1]
            if first in {"c", "user"} and len(segments) > 1:
                return None, segments[1].lstrip("@")
            if first.startswith("UC") and len(first) >= 20:
                return first, first
            return None, first.lstrip("@")

    cleaned = text.strip("/")
    if cleaned.startswith("UC") and len(cleaned) >= 20 and " " not in cleaned:
        return cleaned, cleaned
    return None, cleaned.lstrip("@").strip()


class YouTubeAPIClient:
    """Thread-safe client for interacting with YouTube Data API v3."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = get_api_key("YOUTUBE_API_KEY", api_key)
        if not self.api_key:
            raise ValueError(
                "YouTube API Key not found. Please set YOUTUBE_API_KEY in your .env or st.secrets."
            )
        self._key_fingerprint = hashlib.sha256(self.api_key.encode("utf-8")).hexdigest()[:12]
        self._local = threading.local()
        # Initialize the client on the constructing thread to validate setup early.
        _ = self.youtube

    @property
    def youtube(self):
        """Returns a thread-local YouTube Data API service (httplib2 is not thread-safe)."""
        svc = getattr(self._local, "youtube", None)
        if svc is None:
            svc = build("youtube", "v3", developerKey=self.api_key)
            self._local.youtube = svc
        return svc

    def get_channel_info(self, handle: str) -> dict:
        """
        Resolves a handle, custom URL, or channel ID to channel details and uploads playlist ID.
        Supports inputs like '@mkbhd', 'mkbhd', 'https://youtube.com/@mkbhd', or 'UC...'.
        """
        cache_key = ("channel_info", self._key_fingerprint, (handle or "").strip().lower())
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        channel_id, handle_tag = _extract_channel_identifier(handle)
        svc = self.youtube
        item = None

        # Strategy 1: Direct Channel ID (UC...)
        if channel_id:
            res = svc.channels().list(
                part="snippet,contentDetails,statistics",
                id=channel_id,
            ).execute()
            if res.get("items"):
                item = res["items"][0]

        # Strategy 2: Modern @handle lookup
        if not item and handle_tag:
            try:
                res = svc.channels().list(
                    part="snippet,contentDetails,statistics",
                    forHandle=handle_tag,
                ).execute()
                if res.get("items"):
                    item = res["items"][0]
            except Exception:
                item = None

        # Strategy 3: Legacy username lookup
        if not item and handle_tag:
            try:
                res = svc.channels().list(
                    part="snippet,contentDetails,statistics",
                    forUsername=handle_tag,
                ).execute()
                if res.get("items"):
                    item = res["items"][0]
            except Exception:
                item = None

        # Strategy 4: Search API fallback
        if not item and handle_tag:
            search_res = svc.search().list(
                part="snippet",
                q=handle_tag,
                type="channel",
                maxResults=1,
            ).execute()
            if search_res.get("items"):
                found_id = search_res["items"][0]["snippet"]["channelId"]
                res = svc.channels().list(
                    part="snippet,contentDetails,statistics",
                    id=found_id,
                ).execute()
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

        channel_info = {
            "channel_id": item["id"],
            "title": snippet.get("title", ""),
            "description": snippet.get("description", ""),
            "custom_url": snippet.get("customUrl", f"@{handle_tag}"),
            "thumbnail_url": snippet.get("thumbnails", {}).get("medium", {}).get("url", ""),
            "uploads_playlist_id": related.get("uploads", ""),
            "total_videos": int(stats.get("videoCount", 0)),
            "subscriber_count": int(stats.get("subscriberCount", 0)),
            "view_count": int(stats.get("viewCount", 0)),
        }
        _cache_set(cache_key, channel_info)
        return channel_info

    def fetch_recent_videos(self, playlist_id: str, max_results: int = 500) -> list[dict]:
        """Fetches up to max_results videos in batches of 50 with duration metadata for Shorts filtering."""
        cache_key = ("recent_videos", self._key_fingerprint, playlist_id, int(max_results))
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached

        svc = self.youtube
        video_ids = []
        next_page_token = None

        while len(video_ids) < max_results:
            fetch_count = min(50, max_results - len(video_ids))
            response = svc.playlistItems().list(
                part="contentDetails",
                playlistId=playlist_id,
                maxResults=fetch_count,
                pageToken=next_page_token,
            ).execute()
            for item in response.get("items", []):
                v_id = item.get("contentDetails", {}).get("videoId")
                if v_id:
                    video_ids.append(v_id)
            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

        video_data = []
        for i in range(0, len(video_ids), 50):
            batch_ids = video_ids[i : i + 50]
            response = svc.videos().list(
                part="snippet,contentDetails,statistics",
                id=",".join(batch_ids),
            ).execute()

            for item in response.get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                content_details = item.get("contentDetails", {})
                duration_seconds = parse_iso8601_duration(content_details.get("duration", ""))
                video_data.append({
                    "id": item["id"],
                    "title": snippet.get("title", ""),
                    "description": snippet.get("description", ""),
                    "published_at": snippet.get("publishedAt", ""),
                    "views": int(stats.get("viewCount", 0)),
                    "likes": int(stats.get("likeCount", 0)),
                    "comments": int(stats.get("commentCount", 0)),
                    "duration_seconds": duration_seconds,
                    "is_short": 0 < duration_seconds <= 62,
                })

        _cache_set(cache_key, video_data)
        return video_data

    def fetch_subtitles_bundle(
        self,
        video_ids: list[str],
        sample_size: int = 10,
        fallback_snippets: Optional[list[dict]] = None,
    ) -> dict:
        """Returns sampled subtitles text and capture breakdown in a single pass."""
        return fetch_subtitles_bundle(video_ids, sample_size, fallback_snippets)

    def fetch_subtitles(
        self,
        video_ids: list[str],
        sample_size: int = 10,
        fallback_snippets: Optional[list[dict]] = None,
    ) -> str:
        """Helper delegating to fetch_sampled_subtitles."""
        return fetch_sampled_subtitles(video_ids, sample_size, fallback_snippets)
