from gemini_client import create_client
from retrieval import search_arxiv
from agents import run_critic, run_researcher

client = create_client()

research_question = (
    "How does Retrieval-Augmented Generation compare "
    "with long-context prompting?"
)

papers = search_arxiv(research_question, max_results=5)

print("Retrieved papers:", len(papers))

researcher_result = run_researcher(
    client,
    research_question,
    papers
)

print("Hypotheses:", [h["id"] for h in researcher_result["hypotheses"]])

critic_result = run_critic(
    client,
    research_question,
    papers,
    researcher_result
)

print("\nCRITIC OUTPUT:")
print(critic_result)
