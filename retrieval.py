
import requests
import xml.etree.ElementTree as ET


ARXIV_API_URL = "https://export.arxiv.org/api/query"

NAMESPACES = {
    "atom": "http://www.w3.org/2005/Atom"
}

STOPWORDS = {"the", "a", "an", "is", "are", "does", "do", "how", "what",
             "when", "why", "under", "which", "conditions", "compare",
             "comparison", "versus", "vs", "with", "than", "for", "of",
             "in", "on", "and", "or", "to", "be", "produce", "more",
             "accurate", "reliable", "answers", "placing", "available",
             "documents", "directly", "into", "language", "model",
             "context", "window", "beat", "beats", "conditions",
             "produce", "produce", "win", "wins", "better"}

def _build_query(question: str) -> str:
    terms = [
        w.strip("?.,;:").lower()
        for w in question.split()
        if w.strip("?.,;:").lower() not in STOPWORDS and len(w) > 2
    ]
    # Keep the most technical terms; AND them for precision
    return " AND ".join(f"all:{t}" for t in terms[:6])

def search_arxiv(query, max_results=5):
    params = {
        "search_query": _build_query(query),
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    response = requests.get(
        ARXIV_API_URL,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    entries = root.findall("atom:entry", NAMESPACES)

    papers = []

    for entry in entries:
        paper_id = entry.findtext(
            "atom:id", default="", namespaces=NAMESPACES
        )

        title = entry.findtext(
            "atom:title", default="", namespaces=NAMESPACES
        )

        summary = entry.findtext(
            "atom:summary", default="", namespaces=NAMESPACES
        )

        published = entry.findtext(
            "atom:published", default="", namespaces=NAMESPACES
        )

        authors = [
            author.findtext(
                "atom:name", default="", namespaces=NAMESPACES
            )
            for author in entry.findall("atom:author", NAMESPACES)
        ]

        paper = {
            "id": paper_id.strip(),
            "title": " ".join(title.split()),
            "summary": " ".join(summary.split()),
            "published": published,
            "year": int(published[:4]) if len(published) >= 4 else "",
            "authors": authors,
            "url": paper_id.strip()
        }

        papers.append(paper)

    return papers
