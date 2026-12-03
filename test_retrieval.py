
from retrieval import search_arxiv


query = "all:RAG AND all:long AND all:context"

papers = search_arxiv(query, max_results=5)

print(f"\nRetrieved {len(papers)} papers\n")

for paper in papers:
    print("Title:", paper["title"])
    print("Year:", paper["year"])
    print("Authors:", paper["authors"])
    print("URL:", paper["url"])
    print("-" * 60)
