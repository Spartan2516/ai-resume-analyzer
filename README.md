# AI Resume Analyzer

A small Python NLP baseline that compares resume text against a job description using bag-of-words vectorization and cosine similarity.

## How it works

1. Convert both documents into word-frequency vectors using scikit-learn's CountVectorizer.
2. Calculate cosine similarity between the vectors.
3. Express the result as a percentage.

This is a lexical similarity score, not an ATS pass probability, hiring prediction or assessment of a person's qualifications. It does not understand semantic equivalence or extract information from PDF files.

## Getting started

Requires Python 3.11 or a compatible Python version.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python resume_analyzer.py
```

On Windows, activate with `.venv\Scripts\activate`.

Compare your own UTF-8 text files:

```bash
python resume_analyzer.py resume.txt job_description.txt
```

Run tests:

```bash
python -m unittest -v
```

The test suite covers identical documents, disjoint vocabulary, partial overlap, empty input and documents without recognizable words.

## Next steps

Explore TF-IDF weighting, semantic embeddings, skill extraction and evaluation on a consented or synthetic dataset. No resume text is transmitted to external services by this CLI.
