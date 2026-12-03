from agents import (
    AgentAPIError,
    AgentResponseError,
    run_critic,
    run_researcher,
    run_synthesizer
)
from retrieval import search_arxiv


class WorkflowError(Exception):
    """Raised when a stage of the research workflow fails."""


def _run_stage(stage_name, agent, *args):
    try:
        return agent(*args)
    except (AgentAPIError, AgentResponseError, ValueError) as error:
        raise WorkflowError(
            f"{stage_name} stage failed: {error}"
        ) from error


def run_research_workflow(client, research_question):
    """Run retrieval, researcher, critic and synthesizer in order.

    Returns a dict with the keys "research_question", "papers",
    "researcher", "critic" and "synthesizer".

    If no papers are retrieved the workflow stops early: "papers" is an
    empty list and the three stage entries are None.

    Raises ValueError for an empty question and WorkflowError when
    retrieval or an agent stage fails, naming the stage in the message.
    """
    if not isinstance(research_question, str) or not research_question.strip():
        raise ValueError("research_question must be a non-empty string")

    research_question = research_question.strip()

    results = {
        "research_question": research_question,
        "papers": [],
        "researcher": None,
        "critic": None,
        "synthesizer": None
    }

    try:
        papers = search_arxiv(research_question)
    except Exception as error:
        raise WorkflowError(
            f"retrieval stage failed: {error}"
        ) from error

    results["papers"] = papers

    if not papers:
        # Nothing to ground the agents on, so stop instead of guessing.
        return results

    results["researcher"] = _run_stage(
        "researcher",
        run_researcher,
        client,
        research_question,
        papers
    )

    results["critic"] = _run_stage(
        "critic",
        run_critic,
        client,
        research_question,
        papers,
        results["researcher"]
    )

    results["synthesizer"] = _run_stage(
        "synthesizer",
        run_synthesizer,
        client,
        research_question,
        papers,
        results["researcher"],
        results["critic"]
    )

    return results

