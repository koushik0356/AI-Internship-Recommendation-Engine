from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict

import joblib

from .db import get_session
from .models import Candidate, Internship
from .tfidf_matcher import build_tfidf_matrix, find_best_matches_with_scores



_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    # Look for model at project root
    root = Path(__file__).resolve().parents[1]
    model_path = root / 'random_forest_model.pkl'
    if not model_path.exists():
        raise FileNotFoundError('random_forest_model.pkl not found. Run train_model.py first.')
    _MODEL = joblib.load(model_path)
    return _MODEL


def normalize_skill_list(values) -> List[str]:
    out: List[str] = []
    if isinstance(values, list):
        for v in values:
            if v:
                out.append(str(v).strip().lower())
    elif values:
        parts = []
        for part in str(values).split(';'):
            parts.extend(part.split(','))
        out = [p.strip().lower() for p in parts if p and p.strip()]
    return sorted(set(out))


def _education_records(candidate: Candidate) -> List[Dict]:
    """Return candidate education as a list of dicts, supporting both
    {"history": [...]} and direct list JSONB schemas. Normalizes keys to
    qualification, unit, score.
    """
    edu = candidate.education or {}
    records: List[Dict] = []
    if isinstance(edu, dict) and isinstance(edu.get('history'), list):
        records = list(edu.get('history') or [])
    elif isinstance(edu, list):
        records = edu
    else:
        records = []

    normalized: List[Dict] = []
    for e in records:
        if not isinstance(e, dict):
            continue
        qual = e.get('qualification') or e.get('level') or ''
        unit = e.get('unit') or e.get('score_type') or ''
        score = e.get('score') if e.get('score') is not None else e.get('score_value')
        try:
            score_f = float(score) if score is not None else 0.0
        except Exception:
            score_f = 0.0
        normalized.append({
            'qualification': str(qual),
            'unit': str(unit),
            'score': score_f,
        })
    return normalized





def generate_features_for_pair(candidate: Candidate, internship: Internship) -> List[float]:
    user_skills = normalize_skill_list(candidate.skills or [])
    # Prefer required_skills if exists (manual DB), else processed_hard_skills
    job_required = normalize_skill_list(getattr(internship, 'required_skills', None) or internship.processed_hard_skills or [])

    user_set = set(user_skills)
    job_set = set(job_required)
    overlap = len(user_set & job_set)
    union = len(user_set | job_set) or 1
    jaccard = overlap / union
    return [
        float(overlap),
        float(jaccard),
        float(len(user_set)),
        float(len(job_set)),
    ]


def _simple_rule_score(candidate: Candidate, internship: Internship) -> float:
    """Deterministic, model-free score to use as a fallback or blend.
    Emphasizes skill overlap and a bit of location proximity.
    """
    user_sk = set(normalize_skill_list(candidate.skills or []))
    job_sk = set(normalize_skill_list(getattr(internship, 'required_skills', None) or []))
    overlap = len(user_sk & job_sk)
    union = len(user_sk | job_sk) or 1
    jacc = overlap / union

    score = overlap * 3 + jacc * 2
    # light location bonus
    try:
        if (candidate.district and internship.district) and (str(candidate.district) == str(internship.district)):
            score += 1.5
        elif (candidate.state and internship.state) and (str(candidate.state) == str(internship.state)):
            score += 0.5
    except Exception:
        pass
    return float(score)


def eligible(candidate: Candidate, internship: Internship) -> bool:
    # Handle manual DB fields if present
    min_qual = (getattr(internship, 'min_qualification', None) or '').lower()
    if min_qual:
        quals = [str(e.get('qualification', '')).lower() for e in _education_records(candidate)]
        if min_qual not in quals:
            return False

    # Score requirements JSONB (manual DB) → expect list of {level, min_score, unit}
    score_reqs = getattr(internship, 'score_requirements', None)
    if isinstance(score_reqs, list) and score_reqs:
        ok = False
        edus = _education_records(candidate)
        for req in score_reqs:
            # Support both shapes: {level,min_score,unit} and {qualification,type,value}
            level = str(req.get('level') or req.get('qualification') or '').lower()
            min_score = req.get('min_score')
            if min_score is None:
                min_score = req.get('value')
            try:
                min_score_f = float(min_score) if min_score is not None else None
            except Exception:
                min_score_f = None
            if min_score_f is None:
                continue
            for e in edus:
                if not level or str(e.get('qualification', '')).lower() == level:
                    if float(e.get('score', 0.0)) >= min_score_f:
                        ok = True
                        break
            if ok:
                break
        if not ok:
            return False

    return True


def compute_recommendations(candidate_id: int) -> List[Tuple[Internship, float]]:
    session = get_session()
    cand = session.get(Candidate, int(candidate_id))
    if not cand:
        return []
    jobs = session.query(Internship).all()
    if not jobs:
        return []

    # --- TF-IDF Scoring ---
    internship_texts = [j.tfidf_text for j in jobs]
    vectorizer, internship_matrix = build_tfidf_matrix(internship_texts)
    candidate_text = cand.tfidf_text
    tfidf_scores = find_best_matches_with_scores(candidate_text, vectorizer, internship_matrix)

    # --- ML Model and Rule-based Scoring ---
    scored_all: List[Tuple[Internship, float]] = []
    model = None
    try:
        model = load_model()
    except Exception:
        model = None

    for i, j in enumerate(jobs):
        # Predictive score (if model available)
        pred = 0.0
        if model is not None:
            try:
                feats = generate_features_for_pair(cand, j)
                pred = float(model.predict([feats])[0])
            except Exception:
                pred = 0.0

        # Simple rule score
        rule = _simple_rule_score(cand, j)

        # TF-IDF score
        tfidf_score = tfidf_scores[i]

        # --- Blended Score ---
        # Weights: ML=40%, TF-IDF=40%, Rule=20%
        # If model is not available, split between TF-IDF and Rule
        if model is not None:
            blended = (pred * 0.4) + (tfidf_score * 0.4) + (rule * 0.2)
        else:
            blended = (tfidf_score * 0.7) + (rule * 0.3)

        scored_all.append((j, blended))

    # Filter ALL internships for eligibility first, then get top 5
    eligible_jobs: List[Tuple[Internship, float]] = []
    for j, s in scored_all:
        if eligible(cand, j):
            eligible_jobs.append((j, s))

    # Sort eligible jobs by score and return top 5 (or empty list if none eligible)
    eligible_jobs.sort(key=lambda x: x[1], reverse=True)
    return eligible_jobs[:5]
