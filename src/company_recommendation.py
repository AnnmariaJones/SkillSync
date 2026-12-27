
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = (
    BASE_DIR
    / "dataset"
    / "raw"
    / "cleaned_company_prediction_data.csv"
)


def load_company_model():
    """Load company data and prepare TF-IDF vectors."""

    df = pd.read_csv(DATA_PATH)

    data = df[
        [
            "company_name",
            "job_title",
            "cleaned_skills",
            "recovered_skills",
        ]
    ].copy()

    data = data.dropna(subset=["company_name", "cleaned_skills"])

    data["company_name"] = data["company_name"].astype(str).str.strip()
    data["job_title"] = data["job_title"].fillna("").astype(str).str.strip()
    data["cleaned_skills"] = (
        data["cleaned_skills"].astype(str).str.strip()
    )
    data["recovered_skills"] = (
        data["recovered_skills"].fillna("").astype(str).str.strip()
    )

    data = data[
        data["company_name"].ne("")
        & data["cleaned_skills"].ne("")
    ].reset_index(drop=True)

    tfidf = TfidfVectorizer()
    train_vectors = tfidf.fit_transform(data["cleaned_skills"])

    return data, tfidf, train_vectors


def recommend_companies(
    user_skills,
    train_data,
    tfidf,
    train_vectors,
    top_n=3,
    target_role=None,
):
    """Rank companies using TF-IDF and cosine similarity."""

    skills_text = (
        user_skills
        if isinstance(user_skills, str)
        else " ".join(user_skills)
    )

    if not skills_text.strip():
        return pd.Series(dtype=float, name="similarity")

    candidate_data = train_data.copy()
    candidate_vectors = train_vectors

    # Restrict results to the selected role when supplied.
    if target_role and "job_title" in candidate_data.columns:
        role_mask = candidate_data["job_title"].str.contains(
            str(target_role),
            case=False,
            regex=False,
            na=False,
        )

        if role_mask.any():
            candidate_data = candidate_data.loc[role_mask]
            candidate_vectors = train_vectors[role_mask.to_numpy()]

    user_vector = tfidf.transform([skills_text])
    scores = cosine_similarity(
        user_vector, candidate_vectors
    ).flatten()

    results = candidate_data[["company_name"]].copy()
    results["similarity"] = scores

    return (
        results.groupby("company_name")["similarity"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
