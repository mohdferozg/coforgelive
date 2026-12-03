import sys

from gemini_client import create_client
from orchestrator import WorkflowError, run_research_workflow


def _print_section(title):
    print()
    print(title)
    print("-" * len(title))


def _format_item(item):
    if isinstance(item, dict):
        paper_id = str(item.get("paper_id", "")).strip()
        text = str(item.get("finding", "")).strip()

        if paper_id and text:
            return f"[{paper_id}] {text}"

        return text or paper_id

    return str(item)


def _print_list(items, empty_text):
    lines = [
        text
        for text in (_format_item(item).strip() for item in items or [])
        if text
    ]

    if not lines:
        print(f"  {empty_text}")
        return

    for line in lines:
        print(f"  - {line}")


def _print_papers(papers):
    _print_section(f"Retrieved papers: {len(papers)}")

    if not papers:
        print("  No papers were retrieved.")
        return

    for index, paper in enumerate(papers, start=1):
        print(f"  {index}. {paper.get('title', '')}")
        print(f"     {paper.get('url', '')}")


def _print_researcher(researcher):
    _print_section("Researcher hypotheses")

    if researcher is None:
        print("  The workflow stopped before the researcher stage.")
        return

    hypotheses = researcher.get("hypotheses") or []

    if not hypotheses:
        print("  No hypotheses were generated.")

    for hypothesis in hypotheses:
        print(
            f"  {hypothesis.get('id', '')}: "
            f"{hypothesis.get('statement', '')}"
        )
        print(f"     Confidence: {hypothesis.get('confidence', '')}")

        for evidence in hypothesis.get("supporting_evidence") or []:
            print(f"     Evidence {_format_item(evidence)}")

        print(f"     Reasoning: {hypothesis.get('reasoning', '')}")

    _print_section("Researcher evidence gaps")
    _print_list(
        researcher.get("evidence_gaps"),
        "No evidence gaps reported."
    )


def _print_critic(critic):
    _print_section("Critic findings")

    if critic is None:
        print("  The workflow stopped before the critic stage.")
        return

    reviews = critic.get("hypothesis_reviews") or []

    if not reviews:
        print("  No hypothesis reviews were produced.")

    for review in reviews:
        print(
            f"  {review.get('hypothesis_id', '')} "
            f"(confidence: {review.get('confidence_assessment', '')})"
        )

        for finding in review.get("contradictory_findings") or []:
            print(f"     Contradiction {_format_item(finding)}")

        for item in review.get("unsupported_inferences") or []:
            print(f"     Unsupported inference: {item}")

        for item in review.get("limitations") or []:
            print(f"     Limitation: {item}")

    _print_section("Evidence sufficiency")
    print(f"  {critic.get('overall_evidence_sufficiency', '')}")

    _print_section("Additional evidence needed")
    _print_list(
        critic.get("additional_evidence_needed"),
        "None listed."
    )


def _print_synthesizer(synthesizer):
    _print_section("Final recommendation")

    if synthesizer is None:
        print("  The workflow stopped before the synthesizer stage.")
        return

    print(f"  {synthesizer.get('recommendation', '')}")

    _print_section("Direct evidence")
    _print_list(
        synthesizer.get("direct_evidence"),
        "No direct evidence was listed."
    )

    _print_section("Inferences")
    _print_list(
        synthesizer.get("inferences"),
        "No inferences were listed."
    )

    _print_section("Contradictions")
    _print_list(
        synthesizer.get("contradictions"),
        "No contradictions were listed."
    )

    _print_section("Uncertainties")
    _print_list(
        synthesizer.get("uncertainties"),
        "No uncertainties were listed."
    )

    _print_section("Overall confidence")
    print(f"  {synthesizer.get('overall_confidence', '')}")


def print_report(results):
    papers = results.get("papers") or []

    print()
    print("=" * 60)
    print("RESEARCH REPORT")
    print("=" * 60)

    _print_section("Research question")
    print(f"  {results.get('research_question', '')}")

    _print_papers(papers)
    _print_researcher(results.get("researcher"))
    _print_critic(results.get("critic"))
    _print_synthesizer(results.get("synthesizer"))


def main():
    try:
        research_question = input("Research question: ")
    except EOFError:
        print("No research question was provided.")
        return 1

    research_question = research_question.strip()

    if not research_question:
        print("A research question is required.")
        return 1

    try:
        client = create_client()
    except RuntimeError as error:
        print(f"Could not initialize the Gemini client: {error}")
        return 1

    try:
        results = run_research_workflow(client, research_question)
    except WorkflowError as error:
        print(f"Research workflow failed: {error}")
        return 1

    if not results["papers"]:
        question = results["research_question"]
        print(
            f"No papers were retrieved for '{question}', so no "
            "recommendation can be produced."
        )
        return 1

    print_report(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
