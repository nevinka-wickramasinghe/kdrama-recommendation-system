# app.py — Complete K-Drama Hybrid Recommender (robust, ready-to-run)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="K-Drama Recommender", layout="wide")

# ---------- Helper functions ----------

@st.cache_data
def load_data(meta_path, inter_path):
    """Load CSV files and normalize column names to common internal names."""
    df_meta = pd.read_csv(meta_path)
    df_inter = pd.read_csv(inter_path)

    # Normalize metadata column names to lowercase keys for mapping
    meta_cols = {c.lower().strip(): c for c in df_meta.columns}

    # Map a few possible names to our internal expected names
    colmap = {}
    # drama id
    for k in ("drama id","drama_id","dramaid","id"):
        if k in meta_cols:
            colmap[meta_cols[k]] = "drama_id"
            break
    # title/name
    for k in ("drama name","title","name"):
        if k in meta_cols:
            colmap[meta_cols[k]] = "title"
            break
    # genre/tags/description/actors may be used later but don't require renaming here
    df_meta = df_meta.rename(columns=colmap)

    # Ensure drama_id and title exist
    if "drama_id" not in df_meta.columns:
        df_meta["drama_id"] = range(1, len(df_meta) + 1)
    if "title" not in df_meta.columns:
        # fallback: use first non-id column as title
        first_col = [c for c in df_meta.columns if c != "drama_id"][0]
        df_meta = df_meta.rename(columns={first_col: "title"})

    # Standardize interactions: find likely columns for user/drama/rating
    inter = df_inter.copy()
    found = {"user": None, "drama": None, "rating": None}
    for c in inter.columns:
        lower = c.lower()
        if "user" in lower and found["user"] is None:
            found["user"] = c
        if ("drama" in lower or "item" in lower or "movie" in lower) and found["drama"] is None:
            found["drama"] = c
        if "rating" in lower and found["rating"] is None:
            found["rating"] = c

    if not (found["user"] and found["drama"] and found["rating"]):
        raise ValueError("Interactions CSV must contain user, drama/item, and rating columns (try renaming them).")

    inter = inter.rename(columns={found["user"]:"user_id", found["drama"]:"drama_id", found["rating"]:"rating"})
    # ensure drama_id integer type if possible
    try:
        inter["drama_id"] = inter["drama_id"].astype(int)
    except Exception:
        pass

    return df_meta, inter

def safe_profile_build(df_meta):
    """Builds a robust 'profile' text column from available fields, with fallbacks."""
    # find col names case-insensitively
    cols_lower = {c.lower().strip(): c for c in df_meta.columns}

    def choose(*opts):
        for o in opts:
            if o in cols_lower:
                return cols_lower[o]
        return None

    genre_col = choose("genre","genres")
    tags_col = choose("tags","tag")
    desc_col = choose("description","synopsis","summary")
    actors_col = choose("actors","cast","main cast")
    title_col = choose("title","drama name","name")

    def safe_series(col):
        if col is None:
            return pd.Series([""] * len(df_meta), index=df_meta.index)
        return df_meta[col].fillna("").astype(str)

    g = safe_series(genre_col)
    t = safe_series(tags_col)
    d = safe_series(desc_col)
    a = safe_series(actors_col)
    tt = safe_series(title_col)

    profiles = (g + " " + t + " " + d + " " + a).str.strip()
    # fallback: if empty, use title + genre
    fallback = profiles.str.len() == 0
    profiles.loc[fallback] = (tt + " " + g).loc[fallback].str.strip()
    # final fallback to avoid empty vocabulary
    profiles = profiles.replace("", "unknown")
    # clean whitespace
    profiles = profiles.apply(lambda s: re.sub(r'\s+', ' ', s).strip())
    df_meta['profile'] = profiles
    return df_meta

@st.cache_data
def build_content_model(df_meta):
    """Build TF-IDF + cosine similarity safely."""
    df_meta = df_meta.copy()
    df_meta = safe_profile_build(df_meta)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=20000)
    tfidf = vectorizer.fit_transform(df_meta['profile'])
    cosine_sim = cosine_similarity(tfidf, tfidf)
    return cosine_sim

@st.cache_data
def build_user_item(interactions_df):
    """Pivot interactions into a user-item matrix."""
    inter = interactions_df.copy()
    # pivot; users x drama_id
    user_item = inter.pivot_table(index='user_id', columns='drama_id', values='rating')
    return user_item

def normalize_scores(arr):
    arr = np.array(arr, dtype=float).reshape(-1,1)
    scaler = MinMaxScaler()
    # handle constant array gracefully
    try:
        arrn = scaler.fit_transform(arr).flatten()
    except Exception:
        arrn = np.zeros(arr.shape[0])
    return arrn

def recommend_hybrid_by_title(title, df_meta, user_item_matrix, cosine_sim, top_n=5, alpha=0.6):
    """Return top_n recommendations with CF, CB, hybrid scores and short reasons."""
    # Build title->drama_id map
    title_map = pd.Series(df_meta.drama_id.values, index=df_meta.title).to_dict()
    # try exact, case-insensitive, or close match
    if title not in title_map:
        lower_map = {t.lower():t for t in df_meta.title.tolist()}
        if title.lower() in lower_map:
            title = lower_map[title.lower()]
        else:
            from difflib import get_close_matches
            matches = get_close_matches(title, df_meta.title.tolist(), n=3, cutoff=0.5)
            if matches:
                title = matches[0]
            else:
                return None

    drama_id = int(title_map[title])

    # ----- Collaborative part -----
    if drama_id not in user_item_matrix.columns:
        # no ratings for this drama: CF scores = 0
        cf_scores = pd.Series(0.0, index=df_meta.drama_id)
    else:
        target = user_item_matrix[drama_id]
        cf_raw = user_item_matrix.corrwith(target)
        cf_raw = cf_raw.fillna(0)
        cf_raw.index = cf_raw.index.astype(int)
        cf_scores = pd.Series(0.0, index=df_meta.drama_id)
        for idx, val in cf_raw.items():
            cf_scores.loc[int(idx)] = val

    cf_norm = normalize_scores(cf_scores.values)
    cf_df = pd.DataFrame({"drama_id": df_meta.drama_id, "cf_score": cf_norm}).set_index("drama_id")

    # ----- Content-based part -----
    id_to_index = {int(d):i for i,d in enumerate(df_meta.drama_id.tolist())}
    chosen_idx = id_to_index.get(drama_id, None)
    if chosen_idx is None:
        cb_norm = np.zeros(len(df_meta))
    else:
        cb_raw = cosine_sim[chosen_idx]  # length N
        cb_norm = normalize_scores(cb_raw)
    cb_df = pd.DataFrame({"drama_id": df_meta.drama_id, "cb_score": cb_norm}).set_index("drama_id")

    # ----- Combine -----
    res = cf_df.join(cb_df)
    # add meta info
    meta_small = df_meta.set_index("drama_id")[["title"]].copy()
    # include optional genre & actors for reasons if available
    for col in ["genre","actors"]:
        if col in df_meta.columns:
            meta_small[col] = df_meta.set_index("drama_id")[col]

    res = res.join(meta_small)
    # remove the chosen drama
    if drama_id in res.index:
        res = res.drop(index=drama_id)
    # hybrid score
    res["hybrid_score"] = alpha * res["cf_score"].fillna(0) + (1 - alpha) * res["cb_score"].fillna(0)
    res = res.sort_values("hybrid_score", ascending=False).head(top_n).reset_index()

    # Reasons (shared genres / actors)
    chosen_row = df_meta[df_meta.drama_id == drama_id].iloc[0]
    chosen_genres = set([g.strip().lower() for g in str(chosen_row.get("genre","")).split(",") if g.strip()])
    chosen_actors = set([a.strip().lower() for a in str(chosen_row.get("actors","")).split(",") if a.strip()])

    reasons = []
    for _, row in res.iterrows():
        gset = set([g.strip().lower() for g in str(row.get("genre","")).split(",") if g.strip()]) if "genre" in row else set()
        aset = set([a.strip().lower() for a in str(row.get("actors","")).split(",") if a.strip()]) if "actors" in row else set()
        shared_g = list(chosen_genres.intersection(gset))
        shared_a = list(chosen_actors.intersection(aset))
        parts = []
        if shared_g:
            parts.append("Genres: " + ", ".join(shared_g))
        if shared_a:
            parts.append("Actors: " + ", ".join(shared_a))
        if not parts:
            parts = ["Similar theme/description"]
        reasons.append("; ".join(parts))
    res["reason"] = reasons
    # round scores for display
    for s in ["hybrid_score","cf_score","cb_score"]:
        if s in res.columns:
            res[s] = res[s].round(4)
    return res

# ---------- App layout & logic ----------

st.title("✨ K-Drama Hybrid Recommender")
st.markdown("""
**How it works (short):**  
- **Collaborative**: looks at user-rating patterns (people who liked A also liked B).  
- **Content**: looks at metadata (genres, tags, synopsis, actors).  
Use the **Collaborative weight (α)** slider to control how much we trust user ratings vs metadata.
""")

# File paths — update if your files are in different locations
META_CSV = r"C:\Users\user\Jupyter Notebook\kdrama recommender system\data\kdrama_list.csv"
INTER_CSV = r"C:\Users\user\Jupyter Notebook\kdrama recommender system\data\kdrama_interactions.csv"

with st.spinner("Loading data and building models (this runs once, please wait)..."):
    try:
        df_meta, df_inter = load_data(META_CSV, INTER_CSV)
    except Exception as e:
        st.error(f"Error loading CSVs: {e}")
        st.stop()

    # show small dataset stats
    st.sidebar.markdown("**Dataset info**")
    st.sidebar.write(f"Titles: {len(df_meta)}")
    st.sidebar.write(f"Interactions (rows): {len(df_inter)}")

    cosine_sim = build_content_model(df_meta)
    user_item_matrix = build_user_item(df_inter)

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    drama_choice = st.selectbox("Pick a K-drama", options=sorted(df_meta.title.tolist()))
    top_n = st.slider("Number of recommendations", 1, 12, 6)
    alpha = st.slider("Collaborative weight (α)", 0.0, 1.0, 0.6,
                      help="α = 1 => only collaborative filtering; α = 0 => only content-based")
    show_reasons = st.checkbox("Show short reason (shared genres/actors)", value=True)
    st.markdown("---")
    st.markdown("Tip: try α=0.0 (content-only) vs α=1.0 (CF-only) to see differences.")

# Main action
if st.button("Recommend"):
    try:
        result = recommend_hybrid_by_title(drama_choice, df_meta, user_item_matrix, cosine_sim,
                                           top_n=top_n, alpha=alpha)
    except Exception as e:
        st.error(f"Recommendation error: {e}")
        result = None

    if result is None or result.empty:
        st.warning("No recommendations could be generated. Try a different drama or check your CSV columns.")
    else:
        left, right = st.columns([3,2])
        with left:
            st.subheader(f"Top {top_n} recommendations for: {drama_choice}")
            display_df = result[["title","hybrid_score","cf_score","cb_score"]].copy()
            display_df.columns = ["Drama Name","Hybrid score","CF score","CB score"]
            st.dataframe(display_df.reset_index(drop=True), use_container_width=True)

            # Chart
            fig, ax = plt.subplots(figsize=(8, 0.6*len(result) + 1.5))
            y = np.arange(len(result))
            ax.barh(y, result["hybrid_score"], height=0.5, label="Hybrid score", color="#5DA5DB")
            ax.scatter(result["cf_score"], y, color="#FF6B6B", label="CF score", zorder=5)
            ax.scatter(result["cb_score"], y-0.12, color="#39A96B", label="CB score", zorder=5)
            ax.set_yticks(y)
            ax.set_yticklabels(result["title"])
            ax.invert_yaxis()
            ax.set_xlabel("Score (normalized 0-1)")
            ax.legend(loc="lower right")
            st.pyplot(fig)

            if show_reasons:
                st.markdown("**Why these were recommended (short reasons):**")
                reasons_table = result[["title","reason"]].rename(columns={"title":"Drama","reason":"Reason (shared features)"})
                st.table(reasons_table)
        with right:
            st.subheader("Selected drama")
            chosen = df_meta[df_meta.title==drama_choice].iloc[0]
            # display basic metadata if available
            info_lines = []
            if "year of release" in df_meta.columns:
                info_lines.append(f"Year: {chosen.get('year of release', 'N/A')}")
            if "number of episodes" in df_meta.columns:
                info_lines.append(f"Episodes: {chosen.get('number of episodes','N/A')}")
            if "rating" in df_meta.columns:
                info_lines.append(f"Rating: {chosen.get('rating','N/A')}")
            if info_lines:
                st.markdown("  \n".join(info_lines))
            desc_field = None
            for cand in ["description","synopsis","summary"]:
                if cand in df_meta.columns:
                    desc_field = cand
                    break
            if desc_field:
                st.markdown("**Synopsis**")
                st.write(str(chosen.get(desc_field, "")))
            if "genre" in df_meta.columns:
                st.markdown("**Genres**")
                st.write(str(chosen.get("genre","")))
            if "actors" in df_meta.columns:
                st.markdown("**Main cast**")
                st.write(str(chosen.get("actors","")))
