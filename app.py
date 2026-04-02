import pandas as pd
import streamlit as st
import altair as alt
from sklearn.feature_extraction.text import TfidfVectorizer

# ==============================================================
# PAGE CONFIG
# ==============================================================
st.set_page_config(page_title="Political Trend Explorer", layout="wide")

# ==============================================================
# FILE PATHS  🔁 CHANGE THESE TO YOUR REAL PATHS
# ==============================================================
TREND_ARTICLES_CSV    = "trend_article_assignments3.csv"
TRENDS_CSV            = "trends_overview3.csv"
#out  = "us_politics_top_sources_master_15s10nNanoSentiment.csv"
MASTER_SENTIMENT_CSV = "us_politics_top_sources_master_15s10nNanoSentimentPIUBERT.csv"

SENTIMENT_COLORS = {
    "Positive": "#00C853",
    "Neutral":  "#BDBDBD",
    "Negative": "#D50000",
}

# ==============================================================
# LOAD DATA
# ==============================================================
@st.cache_data
def load_data():
    # Trend-article assignments (trend_id, cluster_id, date, source, title, link, description)
    df_articles = pd.read_csv(TREND_ARTICLES_CSV)

    # Trend overview (events + meta)
    df_trends = pd.read_csv(TRENDS_CSV)

    # Master article metadata + sentiment
    df_meta = pd.read_csv(MASTER_SENTIMENT_CSV)
    df_meta = df_meta.drop_duplicates(subset=["link"])

    # ---- Dates ----
    df_articles["date"] = pd.to_datetime(df_articles["date"], errors="coerce")
    df_trends["event_date"] = pd.to_datetime(df_trends["event_date"], errors="coerce")
    df_trends["trend_start"] = pd.to_datetime(df_trends["trend_start"], errors="coerce")
    df_trends["trend_end"] = pd.to_datetime(df_trends["trend_end"], errors="coerce")
    if "date" in df_meta.columns:
        df_meta["date"] = pd.to_datetime(df_meta["date"], errors="coerce")

    # ---- Ensure sentiment exists in master ----
    if "sentiment" not in df_meta.columns:
        df_meta["sentiment"] = "Neutral"

    # Drop any stale sentiment in df_articles so we rely only on master
    if "sentiment" in df_articles.columns:
        df_articles = df_articles.drop(columns=["sentiment"])

    # ---- Merge from master using LINK ----
    meta_cols = ["link", "sentiment"]
    
    if "fbert_sa" in df_meta.columns:
        meta_cols.append("fbert_sa")

    if "description" in df_meta.columns:
        meta_cols.append("description")

    df_articles = df_articles.merge(
        df_meta[meta_cols],
        on="link",
        how="left",
        suffixes=("", "_meta"),
    )

    # Prefer master description if available
    if "description_meta" in df_articles.columns:
        df_articles["description"] = df_articles["description_meta"].combine_first(
            df_articles.get("description")
        )
        df_articles = df_articles.drop(columns=["description_meta"])

    # Keep sentiment as-is; we'll drop NaNs when plotting
    # df_articles["sentiment"] = df_articles["sentiment"].fillna("Neutral")

    return df_articles, df_trends, df_meta


df_articles, df_trends, df_meta = load_data()

# ==============================================================
# SENTIMENT HELPER FUNCTIONS (N1 + N2 + N3)
# ==============================================================

def compute_source_baselines(df_meta: pd.DataFrame):
    """Compute the global baseline sentiment distribution per source."""
    baselines = (
        df_meta.groupby("source")["sentiment"]
        .value_counts(normalize=True)
        .rename("pct")
        .reset_index()
    )
    out = {}
    for src, group in baselines.groupby("source"):
        out[src] = {
            "Positive": group[group["sentiment"] == "Positive"]["pct"].sum(),
            "Neutral": group[group["sentiment"] == "Neutral"]["pct"].sum(),
            "Negative": group[group["sentiment"] == "Negative"]["pct"].sum(),
        }
    return out

def apply_smoothing(df: pd.DataFrame):
    """Apply 3-day rolling mean and EWMA smoothing (N2)."""
    if df.empty:
        return df, df
    roll = df.set_index("date_group").rolling(window=3, min_periods=1).mean().reset_index()
    ewma = df.set_index("date_group").ewm(alpha=0.3).mean().reset_index()
    return roll, ewma

def pick_representative(df: pd.DataFrame, k: int = 3):
    """Pick k representative titles via TF-IDF on titles."""
    titles = df["title"].dropna().tolist()
    if len(titles) <= k:
        return titles
    vect = TfidfVectorizer(stop_words="english", max_features=2000)
    X = vect.fit_transform(titles)
    scores = X.sum(axis=1).A1
    best_idx = scores.argsort()[::-1][:k]
    return [titles[i] for i in best_idx]

def compute_daily_sentiment(df: pd.DataFrame, sent_col="sentiment") -> pd.DataFrame:
    """Compute raw daily sentiment percentages (N1) for a given sentiment column."""
    if df.empty or sent_col not in df.columns:
        return pd.DataFrame()

    temp = df.dropna(subset=["date", sent_col]).copy()
    if temp.empty:
        return pd.DataFrame()

    temp["date_group"] = temp["date"].dt.date

    daily = (
        temp.groupby("date_group")[sent_col]
        .value_counts(normalize=True)
        .mul(100)
        .rename("pct")
        .reset_index()
    )

    pivot = daily.pivot(index="date_group", columns=sent_col, values="pct").fillna(0)

    for s in ["Positive", "Neutral", "Negative"]:
        if s not in pivot.columns:
            pivot[s] = 0

    pivot = pivot.reset_index()
    return pivot.sort_values("date_group")


def apply_bias_correction(df_raw, df_articles, source_baselines, sent_col="sentiment"):
    """Bias-correct sentiment using per-source baselines and normalize."""
    df_articles = df_articles.dropna(subset=["date", "source", sent_col]).copy()

    corrected = []
    for date, group in df_articles.groupby(df_articles["date"].dt.date):
        total = len(group)
        if total == 0:
            continue

        obs_pos = (group[sent_col] == "Positive").mean()
        obs_neu = (group[sent_col] == "Neutral").mean()
        obs_neg = (group[sent_col] == "Negative").mean()

        base_pos = base_neu = base_neg = 0
        for _, row in group.iterrows():
            base = source_baselines.get(row["source"], None)
            if base:
                base_pos += base["Positive"]
                base_neu += base["Neutral"]
                base_neg += base["Negative"]

        base_pos /= total
        base_neu /= total
        base_neg /= total

        pos_corr = obs_pos / base_pos if base_pos > 0 else obs_pos
        neu_corr = obs_neu / base_neu if base_neu > 0 else obs_neu
        neg_corr = obs_neg / base_neg if base_neg > 0 else obs_neg

        s = pos_corr + neu_corr + neg_corr
        if s > 0:
            pos_corr = pos_corr / s * 100
            neu_corr = neu_corr / s * 100
            neg_corr = neg_corr / s * 100

        corrected.append({
            "date_group": date,
            "Positive": pos_corr,
            "Neutral": neu_corr,
            "Negative": neg_corr,
        })

    return pd.DataFrame(corrected).sort_values("date_group")

# ==============================================================
# GLOBAL OVERVIEW
# ==============================================================

st.title("📰 Political Trend Tracking Dashboard")
st.markdown("Track how political storylines emerge, evolve, and fade over time.")

st.subheader("📊 Global Overview")

total_articles = len(df_articles)
total_trends   = df_trends["trend_id"].nunique()
total_clusters = df_articles["cluster_id"].nunique()
date_min       = df_articles["date"].min()
date_max       = df_articles["date"].max()

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("📰 Total Articles", f"{total_articles:,}")
with c2:
    st.metric("🧩 Total Trends", f"{total_trends:,}")
with c3:
    st.metric("📂 Total Clusters", f"{total_clusters:,}")
with c4:
    if pd.notna(date_min) and pd.notna(date_max):
        st.metric("📅 Date Range", f"{date_min.date()} → {date_max.date()}")
    else:
        st.metric("📅 Date Range", "N/A")

# ==============================================================
# TRENDS OVERVIEW TABLE
# ==============================================================

st.subheader("📋 Trends Overview")

trend_summary = (
    df_trends.groupby("trend_id")
    .agg(
        trend_name=("trend_name", "first"),
        trend_description=("trend_description", "first"),
        trend_keywords=("trend_keywords", "first"),
        trend_start=("trend_start", "first"),
        trend_end=("trend_end", "first"),
        num_events=("event_date", "count"),
    )
    .reset_index()
)

articles_per_trend = (
    df_articles.groupby("trend_id")["title"]
    .count()
    .rename("num_articles")
    .reset_index()
)

trend_summary = trend_summary.merge(articles_per_trend, on="trend_id", how="left")
trend_summary["num_articles"] = trend_summary["num_articles"].fillna(0).astype(int)

st.dataframe(
    trend_summary.sort_values("num_articles", ascending=False),
    use_container_width=True,
)

# ==============================================================
# SIDEBAR: SELECT TREND
# ==============================================================

st.sidebar.header("🔎 Select Trend")

trend_options = [
    f"{row.trend_id} — {row.trend_name}"
    for _, row in trend_summary.iterrows()
]

selected_label = st.sidebar.selectbox("Choose a trend:", trend_options)
selected_trend = selected_label.split(" — ")[0]

trend_meta     = trend_summary[trend_summary["trend_id"] == selected_trend].iloc[0]
trend_events   = df_trends[df_trends["trend_id"] == selected_trend].copy()
trend_articles = df_articles[df_articles["trend_id"] == selected_trend].copy()

st.markdown("---")

# ==============================================================
# SELECTED TREND HEADER
# ==============================================================

st.header(f"🧩 Trend: {trend_meta['trend_name']}")

st.markdown("### 📝 Description")
st.write(trend_meta["trend_description"])

st.markdown(f"**Keywords:** `{trend_meta['trend_keywords']}`")

if pd.notna(trend_meta["trend_start"]) and pd.notna(trend_meta["trend_end"]):
    st.markdown(
        f"**Trend Duration:** {trend_meta['trend_start'].date()} → {trend_meta['trend_end'].date()}"
    )

# ==============================================================
# TREND METRICS
# ==============================================================

st.subheader("📌 Trend Metrics")

trend_total_articles  = len(trend_articles)
trend_unique_sources  = trend_articles["source"].nunique()
trend_clusters        = trend_articles["cluster_id"].nunique()

m1, m2, m3 = st.columns(3)
with m1:
    st.metric("📰 Articles in Trend", f"{trend_total_articles}")
with m2:
    st.metric("🗞 Unique Sources", f"{trend_unique_sources}")
with m3:
    st.metric("📂 Clusters in Trend", f"{trend_clusters}")

# ==============================================================
# PLOT 1: EVENT TIMELINE
# ==============================================================

st.subheader("📈 Event Timeline (from Trend Overview)")

if not trend_events.empty:
    event_chart = (
        alt.Chart(trend_events)
        .mark_area(opacity=0.7)
        .encode(
            x="event_date:T",
            y="event_size:Q",
            tooltip=["event_date:T", "event_size:Q", "event_title:N"],
        )
        .properties(height=260)
        .interactive()
    )
    st.altair_chart(event_chart, use_container_width=True)
else:
    st.info("No event data available for this trend.")

# ==============================================================
# PLOT 2: ARTICLE VOLUME OVER TIME
# ==============================================================

st.subheader("📊 Article Volume Over Time")

if trend_articles["date"].notna().any():
    vol = trend_articles.dropna(subset=["date"]).copy()
    vol["date_group"] = vol["date"].dt.date

    daily_counts = (
        vol.groupby("date_group")
        .size()
        .reset_index(name="num_articles")
    )

    volume_chart = (
        alt.Chart(daily_counts)
        .mark_line(point=True)
        .encode(
            x="date_group:T",
            y="num_articles:Q",
            tooltip=["date_group:T", "num_articles:Q"],
        )
        .properties(height=260)
    )
    st.altair_chart(volume_chart, use_container_width=True)
else:
    st.info("No date information for articles in this trend.")

# ==============================================================
# PLOT 3: SENTIMENT OVER TIME (RAW DAILY PERCENTAGES)
# ==============================================================

st.subheader("📈 Sentiment Over Time (Raw Daily %)")

if trend_articles["date"].notna().any():
    temp = trend_articles.dropna(subset=["date", "sentiment"]).copy()

    if temp.empty:
        st.info("No sentiment labels available for this trend.")
    else:
        temp["date_group"] = temp["date"].dt.date

        daily_sent = (
            temp.groupby(["date_group", "sentiment"])
            .size()
            .reset_index(name="count")
        )

        totals = (
            daily_sent.groupby("date_group")["count"]
            .sum()
            .reset_index(name="total")
        )

        daily_sent = daily_sent.merge(totals, on="date_group", how="left")
        daily_sent["percentage"] = (daily_sent["count"] / daily_sent["total"] * 100).round(2)

        sentiment_order = ["Positive", "Neutral", "Negative"]
        daily_sent["sentiment"] = pd.Categorical(
            daily_sent["sentiment"],
            categories=sentiment_order,
            ordered=True,
        )

        sent_line = (
            alt.Chart(daily_sent)
            .mark_line(point=True)
            .encode(
                x="date_group:T",
                y=alt.Y("percentage:Q", title="Sentiment (%)"),
                color=alt.Color(
                    "sentiment:N",
                    scale=alt.Scale(
                        domain=sentiment_order,
                        range=["#00C853", "#BDBDBD", "#D50000"],
                    ),
                ),
                tooltip=[
                    "date_group:T",
                    "sentiment:N",
                    "percentage:Q",
                    "count:Q",
                    "total:Q",
                ],
            )
            .properties(height=260)
        )

        st.altair_chart(sent_line, use_container_width=True)
else:
    st.info("No date information to plot sentiment over time.")

# ==============================================================
# PLOT: SENTIMENT OVER TIME (RAW DAILY %) — FBERT_SA
# ==============================================================

st.subheader("📈 Sentiment Over Time (Raw Daily %) — FBERT_SA")

if "fbert_sa" not in trend_articles.columns:
    st.info("No fbert_sa sentiment available.")
else:
    temp2 = trend_articles.dropna(subset=["date", "fbert_sa"]).copy()

    if temp2.empty:
        st.info("No fbert_sa sentiment available for this trend.")
    else:
        temp2["date_group"] = temp2["date"].dt.date

        daily_sent2 = (
            temp2.groupby(["date_group", "fbert_sa"])
            .size()
            .reset_index(name="count")
        )

        totals2 = (
            daily_sent2.groupby("date_group")["count"]
            .sum()
            .reset_index(name="total")
        )

        daily_sent2 = daily_sent2.merge(totals2, on="date_group", how="left")
        daily_sent2["percentage"] = (daily_sent2["count"] / daily_sent2["total"] * 100).round(2)

        daily_sent2["fbert_sa"] = pd.Categorical(
            daily_sent2["fbert_sa"],
            categories=["Positive", "Neutral", "Negative"],
            ordered=True,
        )

        sent_line2 = (
            alt.Chart(daily_sent2)
            .mark_line(point=True)
            .encode(
                x="date_group:T",
                y=alt.Y("percentage:Q", title="Sentiment (%)"),
                color=alt.Color(
                    "fbert_sa:N",
                    scale=alt.Scale(
                        domain=["Positive", "Neutral", "Negative"],
                        range=["#00C853", "#BDBDBD", "#D50000"],
                    )
                ),
                tooltip=["date_group:T", "fbert_sa:N", "percentage:Q", "count:Q", "total:Q"],
            )
            .properties(height=260)
        )

        st.altair_chart(sent_line2, use_container_width=True)


# ==============================================================
# 📈 SENTIMENT EVOLUTION OVER TIME (FINAL: BIAS-CORRECTED + EWMA)
# ==============================================================

st.subheader("📉 Sentiment Evolution Over Time (Final Smoothed & Bias-Corrected)")

def ewma_smooth(df, alpha=0.3):
    """Apply EWMA to all sentiment columns."""
    out = df.copy()
    out[["Positive", "Neutral", "Negative"]] = (
        df[["Positive", "Neutral", "Negative"]]
        .ewm(alpha=alpha)
        .mean()
    )
    return out


# --- 1) RAW DAILY SENTIMENT ---
sent_raw = compute_daily_sentiment(trend_articles)

if sent_raw.empty:
    st.info("No sentiment data available for this trend.")
else:
    # --- 2) BIAS CORRECTION ---
    source_baselines = compute_source_baselines(df_meta)
    sent_bias = apply_bias_correction(sent_raw, trend_articles, source_baselines)

    # --- 3) EWMA SMOOTHING ---
    sent_final = ewma_smooth(sent_bias, alpha=0.3)

    # --- 4) PLOT FINAL SENTIMENT CURVES ---
    base = alt.Chart(sent_final).encode(x="date_group:T")

    pos = base.mark_line(color="#00C853", strokeWidth=3).encode(
        y=alt.Y("Positive:Q", title="Sentiment (%)"),
        tooltip=["date_group:T", "Positive"]
    )

    neu = base.mark_line(color="#BDBDBD", strokeWidth=3).encode(
        y="Neutral:Q",
        tooltip=["date_group:T", "Neutral"]
    )

    neg = base.mark_line(color="#D50000", strokeWidth=3).encode(
        y="Negative:Q",
        tooltip=["date_group:T", "Negative"]
    )

    final_chart = alt.layer(pos, neu, neg).resolve_scale(y="shared").properties(
        height=300,
        title="Sentiment (EWMA-Smoothed, Bias-Corrected)"
    )

    st.altair_chart(final_chart, use_container_width=True)

# ==============================================================
# SENTIMENT EVOLUTION (SMOOTHED + BIAS-CORRECTED) — FBERT_SA
# ==============================================================

st.subheader("📉 Sentiment Evolution Over Time (Final Smoothed & Bias-Corrected) — FBERT_SA")

sent_raw2 = compute_daily_sentiment(trend_articles, sent_col="fbert_sa")

if sent_raw2.empty:
    st.info("No fbert_sa sentiment data available for this trend.")
else:
    source_baselines = compute_source_baselines(df_meta)
    sent_bias2 = apply_bias_correction(sent_raw2, trend_articles, source_baselines, sent_col="fbert_sa")

    sent_final2 = ewma_smooth(sent_bias2, alpha=0.3)

    base2 = alt.Chart(sent_final2).encode(x="date_group:T")

    pos2 = base2.mark_line(color="#00C853", strokeWidth=3).encode(
        y=alt.Y("Positive:Q", title="Sentiment (%)"),
        tooltip=["date_group:T", "Positive"]
    )
    neu2 = base2.mark_line(color="#BDBDBD", strokeWidth=3).encode(
        y="Neutral:Q",
        tooltip=["date_group:T", "Neutral"]
    )
    neg2 = base2.mark_line(color="#D50000", strokeWidth=3).encode(
        y="Negative:Q",
        tooltip=["date_group:T", "Negative"]
    )

    final_chart2 = (
        alt.layer(pos2, neu2, neg2)
        .resolve_scale(y="shared")
        .properties(
            height=300,
            title="Sentiment (EWMA-Smoothed, Bias-Corrected) — FBERT_SA"
        )
    )

    st.altair_chart(final_chart2, use_container_width=True)


# ==============================================================
# REPRESENTATIVE ARTICLES
# ==============================================================

st.subheader("🌟 Representative Articles")

if not trend_articles.empty:
    rep_titles = pick_representative(trend_articles, k=3)

    for title in rep_titles:
        row = trend_articles[trend_articles["title"] == title].iloc[0]
        sent = row["sentiment"]
        col  = SENTIMENT_COLORS.get(sent, "#CCCCCC")

        st.markdown(
            f"""
            <div style="
                border:1px solid #444;
                padding:14px;
                border-radius:10px;
                background-color:#1E1E1E;
                color:white;
                margin-bottom:15px;
            ">
                <div style="font-size:14px; margin-bottom:6px;">
                    <b>{row['source']}</b>
                    <span style="
                        background-color:{col};
                        padding:3px 7px;
                        border-radius:5px;
                        margin-left:8px;
                        color:black;
                        font-size:12px;
                        font-weight:bold;
                    ">{sent}</span>
                    <span style="margin-left:10px; font-size:12px;">
                        {row['date'].date() if pd.notna(row['date']) else ''}
                    </span>
                </div>
                <div style="font-size:16px; font-weight:600; margin-bottom:6px;">
                    {row['title']}
                </div>
                <a href="{row['link']}" style="color:#4FC3F7;">Open Article</a>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.info("No articles found for this trend.")

# ==============================================================
# FULL ARTICLE LIST
# ==============================================================

st.subheader("📄 All Articles in This Trend")

if trend_articles.empty:
    st.info("No articles to show.")
else:
    for _, row in trend_articles.sort_values("date").iterrows():
        sent = row["sentiment"]
        col  = SENTIMENT_COLORS.get(sent, "#CCCCCC")
        date_str = row["date"].date() if pd.notna(row["date"]) else "N/A"

        st.markdown(
            f"""
            <div style="
                border:1px solid #333;
                padding:14px;
                border-radius:12px;
                background:#1E1E1E;
                color:white;
                margin-bottom:15px;
            ">
                <h4 style="margin:0;">{row['title']}</h4>
                <div style="margin-top:6px; font-size:13px;">
                    <b>{row['source']}</b> — {date_str}
                    <span style="
                        background-color:{col};
                        padding:3px 7px;
                        border-radius:5px;
                        margin-left:8px;
                        color:black;
                        font-weight:bold;
                    ">{sent}</span>
                </div>
                <p style="margin-top:10px;">{row.get('description', '')}</p>
                <a href="{row['link']}" style="color:#4FC3F7;">Open Article</a>
            </div>
            """,
            unsafe_allow_html=True,
        )
