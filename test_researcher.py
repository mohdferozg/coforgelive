from gemini_client import create_client, generate_with_fallback
from retrieval import search_arxiv
from agents import run_researcher

client = create_client()

research_question = (
    "How does Retrieval-Augmented Generation compare "
    "with long-context prompting?"
)

papers = search_arxiv(research_question, max_results=5)

print("Retrieved papers:", len(papers))

result = run_researcher(
    client,
    research_question,
    papers
)

print("\nRESEARCHER OUTPUT:")
print(result)