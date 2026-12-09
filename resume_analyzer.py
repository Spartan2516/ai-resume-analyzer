"""Compare resume and job-description text using bag-of-words cosine similarity."""
import argparse
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def match_score(resume: str, job_description: str) -> float:
    """Return lexical similarity as a percentage, not a hiring prediction."""
    if not resume.strip() or not job_description.strip():
        raise ValueError("Both documents must contain text.")
    try:
        matrix = CountVectorizer().fit_transform([resume, job_description])
    except ValueError as exc:
        raise ValueError("Documents must contain recognizable words.") from exc
    return round(float(cosine_similarity(matrix)[0, 1]) * 100, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resume", type=Path, nargs="?")
    parser.add_argument("job_description", type=Path, nargs="?")
    args = parser.parse_args()
    if (args.resume is None) != (args.job_description is None):
        parser.error("Provide both text files, or neither to run the example.")
    try:
        resume = args.resume.read_text(encoding="utf-8") if args.resume else "Python developer with experience in HTML, CSS, and data structures."
        job = args.job_description.read_text(encoding="utf-8") if args.job_description else "Looking for software developer with Python, Git, SQL, and algorithms knowledge."
        print(f"Resume Match Score: {match_score(resume, job):.2f}%")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
