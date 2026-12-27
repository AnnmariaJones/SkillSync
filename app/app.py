
import html
import re
from collections import Counter

import pandas as pd
import streamlit as st

from src.skill_recommendation import recommend_skills, calculate_skill_synergy
from src.company_recommendation import load_company_model, recommend_companies

st.set_page_config(
    page_title="CareerIQ | Skill Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- DESIGN ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#0b1120; --panel:#111b2e; --border:#26354b; --text:#edf4ff; --muted:#94a3b8; --accent:#22d3ee; }
.stApp { background:var(--bg); color:var(--text); font-family:'DM Sans',sans-serif; }
.block-container { max-width:1180px; padding:2.5rem 2rem 3rem; }
h1,h2,h3 { font-family:'Manrope',sans-serif!important; color:var(--text)!important; letter-spacing:-.5px; }
p,label,.stMarkdown { color:#cbd5e1; }
.muted { color:var(--muted); font-size:.92rem; }
.brand { display:flex; align-items:center; gap:12px; padding-bottom:1.4rem; border-bottom:1px solid var(--border); margin-bottom:2.5rem; }
.brand-icon { display:flex; align-items:center; justify-content:center; width:44px; height:44px; border-radius:12px; background:#123448; color:#67e8f9; font-size:22px; }
.brand-name { color:#f8fafc; font:800 1.15rem 'Manrope',sans-serif; letter-spacing:1px; }
.brand-sub { color:var(--muted); font-size:.7rem; letter-spacing:1.6px; }
.eyebrow,.section-label { color:var(--accent); font-size:.75rem; font-weight:700; letter-spacing:1.6px; text-transform:uppercase; }
.hero-title { color:#f8fafc; font:800 clamp(2rem,4vw,3.1rem) 'Manrope',sans-serif; line-height:1.15; margin:.65rem 0; }
.hero-copy { color:var(--muted); font-size:1.05rem; max-width:690px; line-height:1.7; margin-bottom:2rem; }
.skill-card,.company-card { background:var(--panel); border:1px solid var(--border); border-radius:13px; padding:1.05rem 1.2rem; margin:.6rem 0; }
.skill-card { background:#111f33; border-color:#29425c; min-height:112px; }
.skill-index { color:#67e8f9; font-size:.72rem; font-weight:700; letter-spacing:1px; }
.skill-title { color:#f1f5f9; font:700 1.05rem 'Manrope',sans-serif; margin-top:.55rem; overflow-wrap:anywhere; }
.company-name { color:#f1f5f9; font-weight:700; font-size:1rem; overflow-wrap:anywhere; }
div[data-testid="stTextInput"] input { background:#0b1425; color:#f8fafc; border:1px solid #34445b; border-radius:10px; min-height:3rem; }
div[data-testid="stTextInput"] input:focus { border-color:#22d3ee; box-shadow:0 0 0 1px #22d3ee; }
div.stButton>button { background:#0891b2; color:white; border:1px solid #0891b2; border-radius:10px; min-height:3rem; font-weight:700; }
div.stButton>button:hover { background:#0e7490; border-color:#22d3ee; color:white; }
hr { border-color:var(--border); margin:2rem 0; }
.footer { border-top:1px solid var(--border); margin-top:3rem; padding-top:1.3rem; color:#64748b; font-size:.8rem; }
.metric-dashboard { background:#000; border:1px solid #292929; border-radius:20px; padding:24px 20px 18px; margin:1rem 0; }
.metric-target-label { color:#c8c8c8; font-size:1rem; margin-bottom:4px; }
.metric-target-role { color:#f2f2f2; font:800 1.35rem 'Manrope',sans-serif; margin-bottom:24px; }
.metric-label { color:#c8c8c8; font-size:1rem; margin-bottom:7px; }
.metric-value { color:#ededed; font:800 1.9rem 'Manrope',sans-serif; line-height:1.2; overflow-wrap:anywhere; }
.metric-green { color:#35d07f; }
.metric-note { color:#c8c8c8; font-size:.9rem; margin-top:6px; }
.metric-note-green { color:#35d07f; }
.metric-disclaimer { color:#c8c8c8; font-size:.85rem; line-height:1.6; margin:30px 0 0; }
@media(max-width:600px) { .metric-value { font-size:1.5rem; } .metric-dashboard { padding:18px 12px; } }
</style>
""", unsafe_allow_html=True)

# ---------- ROLE DEFINITIONS ----------
ROLE_ALIASES = {
    "AI Engineer": ["ai engineer", "artificial intelligence engineer"],
    "Machine Learning Engineer": ["machine learning engineer", "ml engineer", "ai/ml engineer", "ai ml engineer"],
    "Data Scientist": ["data scientist", "data science"],
    "Data Analyst": ["data analyst", "data analytics"],
    "Data Engineer": ["data engineer", "big data engineer"],
    "Data Architect": ["data architect"],
    "Business Intelligence Analyst": ["business intelligence", "bi analyst"],
    "Software Engineer": ["software engineer", "software developer", "application developer"],
    "Frontend Developer": ["frontend developer", "front end developer", "front-end developer"],
    "Backend Developer": ["backend developer", "back end developer", "back-end developer"],
    "Full-Stack Developer": ["full stack developer", "full-stack developer"],
    "Cybersecurity Engineer": ["cybersecurity", "cyber security", "information security"],
    "Cloud Engineer": ["cloud engineer", "cloud computing engineer"],
    "DevOps Engineer": ["devops", "site reliability engineer"],
    "Database Administrator": ["database administrator", "database engineer", " dba"],
}
MIN_POSTINGS_PER_ROLE = 8


# ---------- DATA ----------
@st.cache_resource
def get_company_model():
    return load_company_model()


def norm(text):
    return re.sub(r"\s+", " ", str(text).strip().casefold())


def role_mask_for(title, role):
    title_n = norm(title).replace("-", " ")
    aliases = [norm(a).replace("-", " ") for a in ROLE_ALIASES[role]]
    return any(alias in title_n for alias in aliases)


def get_available_roles(data):
    titles = data["job_title"].fillna("").astype(str)
    counts = {}
    for role in ROLE_ALIASES:
        counts[role] = int(titles.apply(lambda t: role_mask_for(t, role)).sum())
    return [r for r in ROLE_ALIASES if counts[r] >= MIN_POSTINGS_PER_ROLE], counts


def parse_skill_list(value):
    if pd.isna(value):
        return []
    return [
        norm(x).strip(" []'\"")
        for x in str(value).split("|")
        if norm(x).strip(" []'\"")
    ]


def get_role_postings(role, data):
    mask = data["job_title"].apply(lambda t: role_mask_for(t, role))
    return data.loc[mask].copy()


def role_skill_weights(role, data):
    postings = get_role_postings(role, data)
    counts = Counter()
    for value in postings["recovered_skills"].fillna(""):
        counts.update(set(parse_skill_list(value)))
    return counts, len(postings)


def calculate_role_competency(student_skills, skill_counts):
    if not skill_counts:
        return 0.0
    total = sum(skill_counts.values())
    known = {norm(s) for s in student_skills}
    covered = sum(count for skill, count in skill_counts.items() if skill in known)
    return 100.0 * covered / total if total else 0.0


def calculate_gap_preparedness(student_skills, skill_counts):
    if not skill_counts:
        return 0.0
    known = {norm(s) for s in student_skills}
    priority_skills = [skill for skill, _ in skill_counts.most_common(5)]
    return 100.0 * sum(skill in known for skill in priority_skills) / len(priority_skills) if priority_skills else 0.0


def calculate_job_similarity(skills, data, tfidf, vectors, role):
    postings = get_role_postings(role, data)
    if postings.empty or not skills:
        return 0.0
    from sklearn.metrics.pairwise import cosine_similarity
    indices = postings.index.to_list()
    user_vector = tfidf.transform([" ".join(skills)])
    scores = cosine_similarity(user_vector, vectors[indices]).flatten()
    return float(scores.mean() * 100) if len(scores) else 0.0


def calculate_cri(skills, skill_counts, job_similarity):
    role_score = calculate_role_competency(skills, skill_counts)
    synergy_score = float(calculate_skill_synergy(skills))
    gap_score = calculate_gap_preparedness(skills, skill_counts)
    cri = 0.40 * role_score + 0.25 * synergy_score + 0.20 * job_similarity + 0.15 * gap_score
    return round(cri, 1), {
        "Role competency": round(role_score, 1),
        "Skill synergy (Apriori rule evidence)": round(synergy_score, 1),
        "Job-posting similarity": round(job_similarity, 1),
        "Skill-gap preparedness": round(gap_score, 1),
    }


def calculate_gap_closed(before_skills, after_skills, skill_counts):
    before = {norm(s) for s in before_skills}
    after = {norm(s) for s in after_skills}
    originally_missing = {norm(s) for s in skill_counts if norm(s) not in before}
    still_missing = {norm(s) for s in skill_counts if norm(s) not in after}

    if not originally_missing:
        return 0.0, 0, 0

    closed_count = len(originally_missing - still_missing)
    percentage = 100.0 * closed_count / len(originally_missing)
    return round(percentage, 1), closed_count, len(originally_missing)


def show_companies(companies):
    if companies is None or companies.empty:
        st.info("No company matches were found.")
        return
    for rank, (company, _) in enumerate(companies.items(), start=1):
        st.markdown(
            f'<div class="company-card"><div class="company-name">'
            f'<span style="color:#67e8f9">{rank:02}</span>&nbsp; {html.escape(str(company))}'
            f'</div></div>',
            unsafe_allow_html=True,
        )


# ---------- HEADER ----------
st.markdown("""
<div class="brand"><div class="brand-icon">⌘</div><div>
<div class="brand-name">CAREERIQ</div><div class="brand-sub">SKILL & CAREER INTELLIGENCE</div>
</div></div>
<div class="eyebrow">CAREER INTELLIGENCE PLATFORM</div>
<div class="hero-title">Build your next advantage.</div>
<div class="hero-copy">Discover the skills that could strengthen your profile and explore companies whose job postings align with your skill set.</div>
""", unsafe_allow_html=True)


# ---------- INPUT ----------
st.markdown("""
<div class="section-label">01 / YOUR SKILL PROFILE</div>
<h3 style="margin-top:0">Where are you starting from?</h3>
<p class="muted">Enter the skills you already know. Separate each skill with a comma.</p>
""", unsafe_allow_html=True)

with st.container(border=True):
    skills_input = st.text_input(
        "Your current skills",
        placeholder="Python, SQL, Machine Learning",
        label_visibility="collapsed",
    )
    st.caption("Example: Python, SQL, Machine Learning, Git")

    try:
        train_data, tfidf, train_vectors = get_company_model()
        available_roles, role_counts = get_available_roles(train_data)
    except Exception as error:
        st.error(f"Could not load job data: {error}")
        train_data, tfidf, train_vectors = None, None, None
        available_roles, role_counts = [], {}

    target_role = st.selectbox(
        "Choose your target role",
        options=available_roles,
        index=None,
        placeholder="Select a supported technical role...",
    ) if available_roles else None

    if target_role:
        st.caption(f"Dataset support: {role_counts[target_role]:,} matching postings.")

    analyze = st.button("Analyze my profile  →", type="primary", use_container_width=True)


# ---------- ANALYSIS ----------
if analyze:
    student_skills = list(dict.fromkeys(
        norm(s) for s in skills_input.split(",") if s.strip()
    ))

    if not student_skills:
        st.warning("Enter at least one skill to analyze your profile.")
    elif not target_role:
        st.warning("Choose a supported target role first.")
    elif train_data is None:
        st.error("The job dataset could not be loaded.")
    else:
        try:
            skill_counts_map, posting_count = role_skill_weights(target_role, train_data)
            role_skill_names = list(skill_counts_map.keys())
            current = {norm(s) for s in student_skills}

            candidates, method = recommend_skills(
                student_skills,
                top_n=30,
                role_skills=role_skill_names,
            )

            candidates = [
                s for s in candidates
                if norm(s) in skill_counts_map and norm(s) not in current
            ]

            if not candidates:
                candidates = [
                    s for s, _ in sorted(
                        skill_counts_map.items(),
                        key=lambda item: item[1],
                        reverse=True,
                    )
                    if norm(s) not in current
                ][:5]
                method = "Role-Specific Job Frequency Fallback"
            else:
                apriori_rank = {norm(s): i for i, s in enumerate(candidates)}
                candidates = sorted(
                    candidates,
                    key=lambda s: (
                        skill_counts_map.get(norm(s), 0),
                        -apriori_rank.get(norm(s), 999),
                    ),
                    reverse=True,
                )[:5]

            recommendations = list(dict.fromkeys(candidates))[:5]
            expanded = list(dict.fromkeys(student_skills + recommendations))

            before_companies = recommend_companies(
                student_skills, train_data, tfidf, train_vectors,
                target_role=target_role,
            )
            after_companies = recommend_companies(
                expanded, train_data, tfidf, train_vectors,
                target_role=target_role,
            )

            sim_before = calculate_job_similarity(
                student_skills, train_data, tfidf, train_vectors, target_role
            )
            sim_after = calculate_job_similarity(
                expanded, train_data, tfidf, train_vectors, target_role
            )

            cri_before, components_before = calculate_cri(
                student_skills, skill_counts_map, sim_before
            )
            cri_after, components_after = calculate_cri(
                expanded, skill_counts_map, sim_after
            )

            coverage_before = calculate_role_competency(student_skills, skill_counts_map)
            coverage_after = calculate_role_competency(expanded, skill_counts_map)

            gap_closed, gaps_closed_count, original_gap_count = calculate_gap_closed(
                student_skills, expanded, skill_counts_map
            )

            # The requested change: count the recommended skills.
            new_count = len(recommendations)

            st.session_state["analysis_result"] = {
                "role": target_role,
                "skills": student_skills,
                "recommendations": recommendations,
                "expanded": expanded,
                "new_count": new_count,
                "method": method,
                "posting_count": posting_count,
                "companies_before": before_companies,
                "companies_after": after_companies,
                "cri_before": cri_before,
                "cri_after": cri_after,
                "components_before": components_before,
                "components_after": components_after,
                "coverage_before": coverage_before,
                "coverage_after": coverage_after,
                "gap_closed": gap_closed,
                "gaps_closed_count": gaps_closed_count,
                "original_gap_count": original_gap_count,
                "sim_before": sim_before,
                "sim_after": sim_after,
            }

        except Exception as error:
            st.error(f"Analysis failed: {error}")
            st.exception(error)


# ---------- RESULTS ----------
result = st.session_state.get("analysis_result")

if result:
    st.divider()

    st.markdown("""
    <div class="section-label">02 / SKILL GAP ANALYSIS</div>
    <h3 style="margin-top:0">Your recommended next skills</h3>
    <p class="muted">Recommendations are drawn from postings associated with your selected role, with Apriori used where applicable.</p>
    """, unsafe_allow_html=True)

    st.markdown(f"**Target role:** {html.escape(result['role'])}")
    st.caption(
        f"Recommendation method: {result['method']} · "
        f"Based on {result['posting_count']:,} matching postings."
    )

    st.markdown("**Your current profile**")
    st.write(" · ".join(result["skills"]))

    if result["recommendations"]:
        cols = st.columns(min(3, len(result["recommendations"])))
        for i, skill in enumerate(result["recommendations"]):
            with cols[i % len(cols)]:
                st.markdown(
                    f'<div class="skill-card"><div class="skill-index">SUGGESTED SKILL {i+1:02}</div>'
                    f'<div class="skill-title">{html.escape(skill.title())}</div></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.info("No missing skills were identified from the available role postings.")

    # ---------- PROGRESS DASHBOARD ----------
    st.divider()

    st.markdown("""
    <div class="section-label">03 / YOUR PROGRESS</div>
    <h3 style="margin-top:0">Career readiness snapshot</h3>
    """, unsafe_allow_html=True)

    st.markdown(
        f'<div class="metric-dashboard">'
        f'<div class="metric-target-label">Target role</div>'
        f'<div class="metric-target-role">{html.escape(result["role"])}</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(
            f'<div class="metric-label">Role skill coverage</div>'
            f'<div class="metric-value metric-green">{result["coverage_after"]:.1f}%</div>'
            f'<div class="metric-note metric-note-green">'
            f'{result["coverage_before"]:.1f}% before → {result["coverage_after"]:.1f}% after recommendations</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

        gap_note = (
            f'{result["gaps_closed_count"]} of {result["original_gap_count"]} missing skills covered'
            if result["original_gap_count"] else "No missing role skills in the original profile"
        )

        st.markdown(
            f'<div class="metric-label">Skill gap closed</div>'
            f'<div class="metric-value">{result["gap_closed"]:.1f}%</div>'
            f'<div class="metric-note">{html.escape(gap_note)}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

        synergy_key = "Skill synergy (Apriori rule evidence)"
        st.markdown(
            f'<div class="metric-label">Skill synergy score</div>'
            f'<div class="metric-value">{result["components_after"][synergy_key]:.1f}%</div>'
            f'<div class="metric-note">'
            f'{result["components_before"][synergy_key]:.1f}% before → '
            f'{result["components_after"][synergy_key]:.1f}% after recommendations</div>',
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f'<div class="metric-label">Skills gained after recommendation</div>'
            f'<div class="metric-value">+{result["new_count"]}</div>'
            f'<div class="metric-note">Recommended skills added to the expanded profile</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)

        st.markdown(
            f'<div class="metric-label">Job profile match</div>'
            f'<div class="metric-value">{result["sim_after"]:.1f}%</div>'
            f'<div class="metric-note">'
            f'{result["sim_before"]:.1f}% before → {result["sim_after"]:.1f}% after recommendations</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="metric-disclaimer">'
        'Dataset-derived indicators, not hiring probabilities. '
        '“Skills gained after recommendation” counts skills added to the expanded profile; '
        'it does not verify that you have personally learned them.'
        '</div></div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "CRI formula: 40% role competency + 25% skill synergy + "
        "20% job-posting similarity + 15% skill-gap preparedness. "
        "These initial weights are not empirically validated."
    )

    cri1, cri2, cri3 = st.columns(3)
    cri1.metric("CRI before", f'{result["cri_before"]:.1f}/100')
    cri2.metric("CRI after", f'{result["cri_after"]:.1f}/100')
    cri3.metric(
        "CRI change",
        f'{result["cri_after"] - result["cri_before"]:+.1f} points',
    )

    with st.expander("View CRI component breakdown"):
        before_col, after_col = st.columns(2)
        with before_col:
            st.markdown("**Before recommendations**")
            st.json(result["components_before"])
        with after_col:
            st.markdown("**After recommendations**")
            st.json(result["components_after"])

    # ---------- COMPANY DISCOVERY ----------
    st.divider()

    st.markdown("""
    <div class="section-label">04 / COMPANY DISCOVERY</div>
    <h3 style="margin-top:0">Explore your company matches</h3>
    <p class="muted">Companies are ranked against postings associated with your selected role. Similarity values are intentionally not displayed.</p>
    """, unsafe_allow_html=True)

    before_tab, after_tab = st.tabs([
        "Before recommended skills",
        "After recommended skills",
    ])

    with before_tab:
        show_companies(result["companies_before"])

    with after_tab:
        show_companies(result["companies_after"])


# ---------- FOOTER ----------
st.markdown("""
<div class="footer">
CAREERIQ · Skill Gap Analysis & Company Recommendation<br>
Role-weighted job-skill frequency · Apriori Association Rules · TF-IDF
</div>
""", unsafe_allow_html=True)
