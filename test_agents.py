from gemini_client import create_client
from retrieval import search_arxiv
from agents import run_researcher, run_critic, run_synthesizer

client = create_client()

research_question = (
    "How does Retrieval-Augmented Generation compare "
    "with long-context prompting?"
)

papers = search_arxiv(research_question)

print("Retrieved papers:", len(papers))

researcher_data = run_researcher(
    client, research_question, papers
)

print("\nRESEARCHER:")
print(researcher_data)

critic_data = run_critic(
    client, research_question, papers, researcher_data
)

print("\nCRITIC:")
print(critic_data)

synthesizer_data = run_synthesizer(
    client, research_question, papers,
    researcher_data, critic_data
)

print("\nSYNTHESIZER:")
print(synthesizer_data)