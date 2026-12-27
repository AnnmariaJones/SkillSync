from pathlib import Path
from collections import Counter
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "dataset" / "processed"

JOBS_PATH = DATA_DIR / "job_skills.pkl"
RULES_PATH = DATA_DIR / "association_rules.pkl"


def _load_pickle(path):
    if not path.exists():
        return pd.DataFrame()
    return pd.read_pickle(path)


jobs = _load_pickle(JOBS_PATH)
rules = _load_pickle(RULES_PATH)


def _normalise_set(skills):
    """Convert a collection of skills into a normalized set."""
    if skills is None:
        return set()

    if isinstance(skills, str):
        skills = [skills]

    return {
        str(skill).strip().casefold()
        for skill in skills
        if str(skill).strip()
    }


def recommend_skills(student_skills, top_n=5, role_skills=None):
    """
    Recommend missing skills using Apriori rules and job-skill frequency.

    If role_skills is provided, recommendations are restricted to those
    skills and ranked using role-specific frequency plus Apriori evidence.
    """
    student = _normalise_set(student_skills)

    if not student:
        return [], "Please enter at least one skill."

    allowed = _normalise_set(role_skills) if role_skills else set()
    scores = Counter()
    methods = []

    # Role-specific frequency fallback.
    if allowed and not jobs.empty and "job_skills" in jobs.columns:
        role_counts = Counter()

        for skills in jobs["job_skills"]:
            skill_set = _normalise_set(skills)

            for skill in skill_set.intersection(allowed):
                if skill not in student:
                    role_counts[skill] += 1

        for skill, count in role_counts.items():
            scores[skill] += count

        methods.append("Role-Specific Job Frequency")

    # Apriori association rules.
    required_columns = {"antecedent", "consequent", "confidence"}

    if (
        not rules.empty
        and required_columns.issubset(rules.columns)
    ):
        for _, row in rules.iterrows():
            antecedent = _normalise_set(row["antecedent"])
            consequent = _normalise_set(row["consequent"])

            if not antecedent or not antecedent.issubset(student):
                continue

            try:
                confidence = float(row["confidence"])
                lift = float(row.get("lift", 1))
                rule_score = confidence * max(lift, 0)
            except (TypeError, ValueError):
                rule_score = float(row["confidence"])

            for skill in consequent - student:
                if not allowed or skill in allowed:
                    scores[skill] += rule_score

        methods.append("Apriori Association Rules")

    # General frequency fallback when no role filter was supplied.
    if (
        not scores
        and not allowed
        and not jobs.empty
        and "job_skills" in jobs.columns
    ):
        counts = Counter()

        for skills in jobs["job_skills"]:
            for skill in _normalise_set(skills) - student:
                counts[skill] += 1

        scores.update(counts)
        methods.append("General Job-Skill Frequency")

    ranked = [
        skill
        for skill, _ in scores.most_common()
        if skill not in student
    ]

    if ranked:
        return ranked[:top_n], " + ".join(methods)

    return [], "No matching recommendations; role-frequency fallback unavailable."


def calculate_skill_synergy(student_skills):
    """
    Estimate skill synergy from Apriori rules whose antecedents and
    at least one consequent are represented in the student's profile.

    Returns a score from 0 to 100.
    """
    student = _normalise_set(student_skills)

    required_columns = {"antecedent", "consequent", "confidence"}

    if (
        not student
        or rules.empty
        or not required_columns.issubset(rules.columns)
    ):
        return 0.0

    matching_confidences = []

    for _, row in rules.iterrows():
        antecedent = _normalise_set(row["antecedent"])
        consequent = _normalise_set(row["consequent"])

        if (
            antecedent
            and antecedent.issubset(student)
            and consequent.intersection(student)
        ):
            try:
                confidence = float(row["confidence"])
                matching_confidences.append(
                    max(0.0, min(confidence, 1.0))
                )
            except (TypeError, ValueError):
                continue

    if not matching_confidences:
        return 0.0

    return round(
        100 * sum(matching_confidences) / len(matching_confidences),
        1,
    )