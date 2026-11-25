import plotly.express as px
import pandas as pd

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def create_schedule_heatmap(df: pd.DataFrame):
    """Generates day vs hour posting schedule heatmap based on average views."""
    if df.empty or "day_of_week" not in df.columns or "hour_published" not in df.columns:
        return None

    try:
        pivot = df.pivot_table(
            index="day_of_week",
            columns="hour_published",
            values="views",
            aggfunc="mean"
        ).reindex(DAY_ORDER).fillna(0)

        # Ensure columns are sorted hours 0-23
        all_hours = [h for h in range(24) if h in pivot.columns]
        if not all_hours:
            all_hours = list(pivot.columns)

        pivot = pivot[all_hours]

        fig = px.imshow(
            pivot,
            labels=dict(x="Hour of Day (UTC)", y="Day of Week", color="Avg Views"),
            x=[f"{int(h):02d}:00" for h in pivot.columns],
            y=pivot.index,
            color_continuous_scale="Blues",
            aspect="auto"
        )
        fig.update_layout(
            title="Average Views by Upload Schedule",
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
    except Exception:
        return None


def create_keyword_chart(kw_df: pd.DataFrame):
    """Generates horizontal bar chart for high-performing keywords."""
    if kw_df is None or kw_df.empty:
        return None

    try:
        fig = px.bar(
            kw_df,
            x="avg_views",
            y="keyword",
            orientation="h",
            text="frequency",
            color="performance_vs_avg (%)",
            color_continuous_scale="Viridis",
            labels={"avg_views": "Average Views", "keyword": "Title Keyword", "frequency": "Occurrences"},
            title="Top Title Keywords by Average Views"
        )
        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            margin=dict(l=40, r=40, t=50, b=40)
        )
        return fig
    except Exception:
        return None


def create_views_trend_chart(df: pd.DataFrame):
    """Generates a line/scatter chart showing recent video view trajectory."""
    if df.empty or "published_at" not in df.columns or "views" not in df.columns:
        return None

    try:
        plot_df = df.sort_values(by="published_at", ascending=True).copy()
        fig = px.line(
            plot_df,
            x="published_at",
            y="views",
            hover_data=["title", "likes", "comments"],
            markers=True,
            title="Recent Video Views Trajectory",
            labels={"published_at": "Publish Date", "views": "Views"}
        )
        fig.update_traces(line_color="#E50914", marker=dict(size=6, color="#1F1F1F"))
        fig.update_layout(margin=dict(l=40, r=40, t=50, b=40))
        return fig
    except Exception:
        return None
