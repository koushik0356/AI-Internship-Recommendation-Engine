from __future__ import annotations

from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_tfidf_matrix(texts: List[str]) -> Tuple[TfidfVectorizer, any]:
    """
    Builds a TF-IDF matrix from a list of text documents.

    Args:
        texts: A list of strings, where each string is a document.

    Returns:
        A tuple containing the fitted TfidfVectorizer and the TF-IDF sparse matrix.
    """
    vectorizer = TfidfVectorizer(stop_words='english', min_df=1, max_df=0.9)
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix


def find_best_matches_with_scores(
    candidate_text: str,
    vectorizer: TfidfVectorizer,
    internship_matrix,
) -> List[float]:
    """
    Calculates cosine similarity scores for a candidate against all internships.

    Args:
        candidate_text: The candidate's profile text.
        vectorizer: The fitted TfidfVectorizer.
        internship_matrix: The TF-IDF matrix of all internships.

    Returns:
        A list of cosine similarity scores, one for each internship.
    """
    if not candidate_text.strip():
        return [0.0] * internship_matrix.shape[0]

    candidate_vector = vectorizer.transform([candidate_text])
    cosine_similarities = cosine_similarity(candidate_vector, internship_matrix)

    # cosine_similarities is a 2D array (1xN), so we flatten it to a list of scores
    return cosine_similarities.flatten().tolist()
