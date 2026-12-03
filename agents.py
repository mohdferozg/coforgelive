import json
import re

from google.genai import errors

from gemini_client import generate_with_fallback


class AgentAPIError(RuntimeError):
    """Raised when a Gemini API call fails inside an agent."""


class AgentResponseError(RuntimeError):
    """Raised when Gemini returns a response an agent cannot use."""


RESEARCHER_RESPONSE_SCHEMA = """{
  "hypotheses": [
    {
      "id": "H1",
      "statement": "",
      "supporting_evidence": [
        {
          "paper_id": "",
          "finding": ""
        }
      ],
      "reasoning": "",
      "confidence": "low"
    }
  ],
  "evidence_gaps": []
}"""


HYPOTHESIS_KEYS = (
    "id",
    "statement",
    "supporting_evidence",
    "reasoning",
    "confidence"
)


CRITIC_RESPONSE_SCHEMA = """{
  "hypothesis_reviews": [
    {
      "hypothesis_id": "H1",
      "contradictory_findings": [
        {
          "paper_id": "",
          "finding": ""
        }
      ],
      "unsupported_inferences": [],
      "limitations": [],
      "confidence_assessment": "medium"
    }
  ],
  "overall_evidence_sufficiency": "insufficient",
  "additional_evidence_needed": []
}"""


REVIEW_KEYS = (
    "hypothesis_id",
    "contradictory_findings",
    "unsupported_inferences",
    "limitations",
    "confidence_assessment"
)


SYNTHESIZER_RESPONSE_SCHEMA = """{
  "recommendation": "",
  "direct_evidence": [],
  "inferences": [],
  "contradictions": [],
  "uncertainties": [],
  "overall_confidence": "low"
}"""


SYNTHESIZER_KEYS = (
    "recommendation",
    "direct_evidence",
    "inferences",
    "contradictions",
    "uncertainties",
    "overall_confidence"
)


def _format_papers(papers):
    if not papers:
        return "No papers were retrieved."

    blocks = []

    for index, paper in enumerate(papers, start=1):
        blocks.append(
            f"Paper {index}\n"
            f"Paper ID: {paper.get('id', '')}\n"
            f"Title: {paper.get('title', '')}\n"
            f"Abstract: {paper.get('summary', '')}"
        )

    return "\n\n".join(blocks)


def _build_researcher_prompt(research_question, papers):
    return f"""You are a research hypothesis generation agent.

Research question:
{research_question}

Retrieved papers (the only evidence you may use):
{_format_papers(papers)}

Rules:
- Generate hypotheses that answer the research question using only the papers above.
- Only cite paper IDs from the list above. Never invent papers, paper IDs, titles, or findings.
- Every supporting_evidence entry must name the paper_id it comes from and a finding that is actually stated in that paper's abstract.
- Give hypotheses sequential ids "H1", "H2", ... and set confidence to "low", "medium", or "high".
- List missing, weak, or conflicting evidence in evidence_gaps as short strings.
- If the papers do not support any hypothesis, return an empty hypotheses list and explain what evidence is missing in evidence_gaps.

Respond with valid JSON only. No markdown code fences and no extra commentary.
Use exactly this structure:
{RESEARCHER_RESPONSE_SCHEMA}
"""


def _strip_code_fences(text):
    cleaned = text.strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    return cleaned.strip()


def _validate_researcher_data(data):
    if not isinstance(data, dict):
        raise AgentResponseError(
            "Researcher response must be a JSON object, "
            f"got {type(data).__name__}"
        )

    hypotheses = data.get("hypotheses")
    evidence_gaps = data.get("evidence_gaps")

    if not isinstance(hypotheses, list):
        raise AgentResponseError(
            "Researcher response is missing a 'hypotheses' list"
        )

    if not isinstance(evidence_gaps, list):
        raise AgentResponseError(
            "Researcher response is missing an 'evidence_gaps' list"
        )

    for index, hypothesis in enumerate(hypotheses, start=1):
        if not isinstance(hypothesis, dict):
            raise AgentResponseError(
                f"Hypothesis {index} must be a JSON object"
            )

        missing_keys = [
            key for key in HYPOTHESIS_KEYS if key not in hypothesis
        ]

        if missing_keys:
            raise AgentResponseError(
                f"Hypothesis {index} is missing keys: "
                f"{', '.join(missing_keys)}"
            )

        if not isinstance(hypothesis["supporting_evidence"], list):
            raise AgentResponseError(
                f"Hypothesis {index} 'supporting_evidence' must be a list"
            )

    return data


def run_researcher(client, research_question, papers):
    if not isinstance(research_question, str) or not research_question.strip():
        raise ValueError("research_question must be a non-empty string")

    if papers is None:
        papers = []

    prompt = _build_researcher_prompt(research_question.strip(), papers)

    try:
        result = generate_with_fallback(client, prompt)
    except errors.APIError as error:
        raise AgentAPIError(
            "Gemini API error while running the researcher "
            f"(HTTP {error.code}): {error.message or error}"
        ) from error
    except RuntimeError as error:
        raise AgentAPIError(
            "Gemini request failed while running the researcher: "
            f"{error}"
        ) from error

    raw_text = result.get("text", "")

    if not raw_text.strip():
        raise AgentResponseError("Researcher returned an empty response")

    try:
        researcher_data = json.loads(_strip_code_fences(raw_text))
    except json.JSONDecodeError as error:
        raise AgentResponseError(
            "Researcher returned malformed JSON: "
            f"{error.msg} at line {error.lineno} column {error.colno}. "
            f"Response started with: {raw_text[:300]!r}"
        ) from error

    return _validate_researcher_data(researcher_data)


def _build_critic_prompt(research_question, papers, researcher_data):
    researcher_output = json.dumps(researcher_data, indent=2)

    return f"""You are a critical review agent for research hypotheses.

Research question:
{research_question}

Retrieved papers (the only evidence you may use):
{_format_papers(papers)}

Researcher output to review:
{researcher_output}

Rules:
- Review every hypothesis in the researcher output exactly once, one review per hypothesis, reusing its hypothesis id.
- In contradictory_findings, give a paper_id plus a finding from that paper's abstract that conflicts with the hypothesis.
- In unsupported_inferences, list claims in the hypothesis that its cited abstracts do not support.
- In limitations, list scope, data, or methodological caveats that the abstracts reveal.
- Only reference paper IDs from the retrieved papers above. Never invent papers, paper IDs, titles, or findings.
- Only record a contradictory finding when an abstract really conflicts with the hypothesis.
- Set confidence_assessment to "low", "medium", or "high" for how well the retrieved abstracts support that hypothesis.
- Set overall_evidence_sufficiency to "sufficient", "partial", or "insufficient" and say why.
- List the evidence that would settle the open questions in additional_evidence_needed.
- Do not add or review hypotheses that the researcher did not produce.

Respond with valid JSON only. No markdown code fences and no extra commentary.
Use exactly this structure:
{CRITIC_RESPONSE_SCHEMA}
"""


def _hypothesis_ids(researcher_data):
    hypotheses = researcher_data.get("hypotheses")

    if not isinstance(hypotheses, list):
        raise ValueError(
            "researcher_data must contain a 'hypotheses' list"
        )

    hypothesis_ids = []

    for index, hypothesis in enumerate(hypotheses, start=1):
        if not isinstance(hypothesis, dict):
            raise ValueError(
                f"Researcher hypothesis {index} must be a dict"
            )

        hypothesis_id = hypothesis.get("id")

        if not isinstance(hypothesis_id, str) or not hypothesis_id.strip():
            raise ValueError(
                f"Researcher hypothesis {index} has no valid 'id'"
            )

        hypothesis_ids.append(hypothesis_id)

    if len(set(hypothesis_ids)) != len(hypothesis_ids):
        raise ValueError("Researcher hypothesis ids must be unique")

    return hypothesis_ids


def _paper_ids(papers):
    return {paper.get("id") for paper in papers if paper.get("id")}


def _filter_known_paper_findings(hypothesis_id, findings, paper_ids):
    kept = []

    for index, finding in enumerate(findings, start=1):
        if not isinstance(finding, dict):
            raise AgentResponseError(
                f"Review {hypothesis_id} contradictory finding {index} "
                "must be a JSON object"
            )

        missing_keys = [
            key for key in ("paper_id", "finding") if key not in finding
        ]

        if missing_keys:
            raise AgentResponseError(
                f"Review {hypothesis_id} contradictory finding {index} "
                f"is missing keys: {', '.join(missing_keys)}"
            )

        if finding["paper_id"] not in paper_ids:
            raise AgentResponseError(
                f"Critic referenced unknown paper ID: "
                f"{finding['paper_id']!r}"
            )

        kept.append(finding)

    return kept


def _validate_critic_data(data, hypothesis_ids, paper_ids):
    if not isinstance(data, dict):
        raise AgentResponseError(
            "Critic response must be a JSON object, "
            f"got {type(data).__name__}"
        )

    reviews = data.get("hypothesis_reviews")
    evidence_sufficiency = data.get("overall_evidence_sufficiency")
    additional_evidence = data.get("additional_evidence_needed")

    if not isinstance(reviews, list):
        raise AgentResponseError(
            "Critic response is missing a 'hypothesis_reviews' list"
        )

    if (
        not isinstance(evidence_sufficiency, str)
        or not evidence_sufficiency.strip()
    ):
        raise AgentResponseError(
            "Critic response needs a non-empty "
            "'overall_evidence_sufficiency' string"
        )

    if not isinstance(additional_evidence, list):
        raise AgentResponseError(
            "Critic response is missing an "
            "'additional_evidence_needed' list"
        )

    reviewed_ids = set()

    for index, review in enumerate(reviews, start=1):
        if not isinstance(review, dict):
            raise AgentResponseError(
                f"Hypothesis review {index} must be a JSON object"
            )

        missing_keys = [key for key in REVIEW_KEYS if key not in review]

        if missing_keys:
            raise AgentResponseError(
                f"Hypothesis review {index} is missing keys: "
                f"{', '.join(missing_keys)}"
            )

        hypothesis_id = review["hypothesis_id"]

        if not isinstance(hypothesis_id, str):
            raise AgentResponseError(
                f"Hypothesis review {index} 'hypothesis_id' must be a string"
            )

        if hypothesis_id not in hypothesis_ids:
            raise AgentResponseError(
                f"Hypothesis review {index} refers to unknown hypothesis "
                f"{hypothesis_id!r}; the critic may not invent hypotheses"
            )

        if hypothesis_id in reviewed_ids:
            raise AgentResponseError(
                f"Hypothesis {hypothesis_id!r} was reviewed more than once"
            )

        reviewed_ids.add(hypothesis_id)

        for key in (
            "contradictory_findings",
            "unsupported_inferences",
            "limitations"
        ):
            if not isinstance(review[key], list):
                raise AgentResponseError(
                    f"Hypothesis review {hypothesis_id!r} '{key}' "
                    "must be a list"
                )

        if not isinstance(review["confidence_assessment"], str):
            raise AgentResponseError(
                f"Hypothesis review {hypothesis_id!r} "
                "'confidence_assessment' must be a string"
            )

        review["contradictory_findings"] = _filter_known_paper_findings(
            hypothesis_id, review["contradictory_findings"], paper_ids
        )

    unreviewed_ids = [
        hypothesis_id for hypothesis_id in hypothesis_ids
        if hypothesis_id not in reviewed_ids
    ]

    if unreviewed_ids:
        raise AgentResponseError(
            "Critic did not review hypotheses: "
            f"{', '.join(unreviewed_ids)}"
        )

    return data


def _build_insufficient_review(researcher_data):
    evidence_gaps = researcher_data.get("evidence_gaps")

    if not isinstance(evidence_gaps, list):
        evidence_gaps = []

    gaps = [str(gap).strip() for gap in evidence_gaps if str(gap).strip()]

    if gaps:
        sufficiency = (
            "insufficient: the researcher produced no hypotheses, and the "
            "retrieved papers leave these evidence gaps: "
            + "; ".join(gaps)
        )
        additional_evidence = gaps
    else:
        sufficiency = (
            "insufficient: the researcher produced no hypotheses from the "
            "retrieved papers, so there is no evidence-grounded claim to "
            "review"
        )
        additional_evidence = [
            "Retrieve papers that directly measure the outcome described "
            "in the research question"
        ]

    return {
        "hypothesis_reviews": [],
        "overall_evidence_sufficiency": sufficiency,
        "additional_evidence_needed": additional_evidence
    }


def run_critic(client, research_question, papers, researcher_data):
    if not isinstance(research_question, str) or not research_question.strip():
        raise ValueError("research_question must be a non-empty string")

    if not isinstance(researcher_data, dict):
        raise ValueError(
            "researcher_data must be the dict returned by run_researcher"
        )

    if papers is None:
        papers = []

    hypothesis_ids = _hypothesis_ids(researcher_data)

    if not hypothesis_ids:
        # Nothing was hypothesised. Skip the model so it cannot invent
        # hypotheses or reviews and report the insufficiency instead.
        return _build_insufficient_review(researcher_data)

    prompt = _build_critic_prompt(
        research_question.strip(), papers, researcher_data
    )

    try:
        result = generate_with_fallback(client, prompt)
    except errors.APIError as error:
        raise AgentAPIError(
            "Gemini API error while running the critic "
            f"(HTTP {error.code}): {error.message or error}"
        ) from error
    except RuntimeError as error:
        raise AgentAPIError(
            f"Gemini request failed while running the critic: {error}"
        ) from error

    raw_text = result.get("text", "")

    if not raw_text.strip():
        raise AgentResponseError("Critic returned an empty response")

    try:
        critic_data = json.loads(_strip_code_fences(raw_text))
    except json.JSONDecodeError as error:
        raise AgentResponseError(
            "Critic returned malformed JSON: "
            f"{error.msg} at line {error.lineno} column {error.colno}. "
            f"Response started with: {raw_text[:300]!r}"
        ) from error

    return _validate_critic_data(
        critic_data, hypothesis_ids, _paper_ids(papers)
    )


def _build_synthesizer_prompt(
    research_question, papers, researcher_data, critic_data
):
    researcher_output = json.dumps(researcher_data, indent=2)
    critic_output = json.dumps(critic_data, indent=2)

    return f"""You are a synthesis agent that writes a final research recommendation.

Research question:
{research_question}

Retrieved papers (the only evidence you may use):
{_format_papers(papers)}

Researcher output to synthesize:
{researcher_output}

Critic output to synthesize:
{critic_output}

Rules:
- Write a qualified recommendation that answers the research question and says how strong the underlying evidence is.
- In direct_evidence, list only findings that the retrieved abstracts actually state, and name the paper_id of each one.
- In inferences, list conclusions that go beyond the abstracts and label them as inferences rather than findings.
- In contradictions, carry over the conflicts the critic identified, naming the paper_id where the critic did.
- In uncertainties, list the unsupported inferences, limitations, and evidence gaps the critic identified.
- Only reference paper IDs from the retrieved papers above. Never invent papers, paper IDs, findings, or conclusions that the abstracts and critic output do not support.
- Set overall_confidence to "low", "medium", or "high" to match the strength of the evidence and the critic's assessment.
- If the researcher produced no hypotheses, or the critic reports insufficient evidence, say in the recommendation that no reliable recommendation can be made and explain why.
- Do not hide evidence that contradicts the recommendation.

Respond with valid JSON only. No markdown code fences and no extra commentary.
Use exactly this structure:
{SYNTHESIZER_RESPONSE_SCHEMA}
"""


def _critic_list(critic_data, key):
    reviews = critic_data.get("hypothesis_reviews")

    if not isinstance(reviews, list):
        return []

    items = []

    for review in reviews:
        if not isinstance(review, dict):
            continue

        values = review.get(key)

        if isinstance(values, list):
            items.extend(values)

    return items


def _format_contradictions(critic_data):
    contradictions = []

    for finding in _critic_list(critic_data, "contradictory_findings"):
        if isinstance(finding, dict):
            paper_id = str(finding.get("paper_id", "")).strip()
            text = str(finding.get("finding", "")).strip()

            if paper_id and text:
                contradictions.append(f"{paper_id}: {text}")
            elif text:
                contradictions.append(text)
        elif str(finding).strip():
            contradictions.append(str(finding).strip())

    return contradictions


def _format_critic_items(critic_data, key):
    items = []

    for item in _critic_list(critic_data, key):
        text = str(item).strip()

        if text:
            items.append(text)

    return items


def _critic_reports_insufficient_evidence(critic_data):
    sufficiency = critic_data.get("overall_evidence_sufficiency")

    if not isinstance(sufficiency, str) or not sufficiency.strip():
        return True

    return "insufficient" in sufficiency.lower()


def _build_insufficient_synthesis(researcher_data, critic_data, has_hypotheses):
    reasons = []

    if not has_hypotheses:
        reasons.append("the researcher produced no hypotheses")

        evidence_gaps = researcher_data.get("evidence_gaps")

        if isinstance(evidence_gaps, list):
            reasons.extend(
                str(gap).strip() for gap in evidence_gaps if str(gap).strip()
            )

    sufficiency = critic_data.get("overall_evidence_sufficiency")

    if isinstance(sufficiency, str) and sufficiency.strip():
        reasons.append(
            f"the critic assessed the evidence as {sufficiency.strip()}"
        )
    elif has_hypotheses:
        reasons.append("the critic did not assess the evidence sufficiency")

    uncertainties = (
        _format_critic_items(critic_data, "unsupported_inferences")
        + _format_critic_items(critic_data, "limitations")
    )

    if not uncertainties:
        additional_evidence = critic_data.get("additional_evidence_needed")

        if isinstance(additional_evidence, list):
            uncertainties = [
                str(item).strip()
                for item in additional_evidence
                if str(item).strip()
            ]

    return {
        "recommendation": (
            "No reliable recommendation can be made because "
            + "; ".join(reasons)
        ),
        "direct_evidence": [],
        "inferences": [],
        "contradictions": _format_contradictions(critic_data),
        "uncertainties": uncertainties,
        "overall_confidence": "low"
    }


def _validate_synthesizer_data(synthesizer_data):
    if not isinstance(synthesizer_data, dict):
        raise AgentResponseError(
            "Synthesizer response must be a JSON object, "
            f"got {type(synthesizer_data).__name__}"
        )

    missing_keys = [
        key for key in SYNTHESIZER_KEYS if key not in synthesizer_data
    ]

    if missing_keys:
        raise AgentResponseError(
            "Synthesizer response is missing keys: "
            f"{', '.join(missing_keys)}"
        )

    recommendation = synthesizer_data["recommendation"]

    if not isinstance(recommendation, str):
        raise AgentResponseError(
            "Synthesizer 'recommendation' must be a string"
        )

    if not recommendation.strip():
        raise AgentResponseError(
            "Synthesizer returned an empty recommendation"
        )

    for key in (
        "direct_evidence",
        "inferences",
        "contradictions",
        "uncertainties"
    ):
        if not isinstance(synthesizer_data[key], list):
            raise AgentResponseError(
                f"Synthesizer '{key}' must be a list"
            )

    overall_confidence = synthesizer_data["overall_confidence"]

    if not isinstance(overall_confidence, str):
        raise AgentResponseError(
            "Synthesizer 'overall_confidence' must be a string"
        )

    if not overall_confidence.strip():
        raise AgentResponseError(
            "Synthesizer returned an empty overall_confidence"
        )

    return synthesizer_data


def run_synthesizer(client, research_question, papers, researcher_data, critic_data):
    if not isinstance(research_question, str) or not research_question.strip():
        raise ValueError("research_question must be a non-empty string")

    if not isinstance(researcher_data, dict):
        raise ValueError(
            "researcher_data must be the dict returned by run_researcher"
        )

    if not isinstance(critic_data, dict):
        raise ValueError(
            "critic_data must be the dict returned by run_critic"
        )

    if papers is None:
        papers = []

    hypothesis_ids = _hypothesis_ids(researcher_data)

    if not hypothesis_ids or _critic_reports_insufficient_evidence(critic_data):
        # There is nothing reliable to recommend. Answer deterministically
        # so the model cannot invent a recommendation from weak evidence.
        return _build_insufficient_synthesis(
            researcher_data, critic_data, bool(hypothesis_ids)
        )

    prompt = _build_synthesizer_prompt(
        research_question.strip(), papers, researcher_data, critic_data
    )

    try:
        result = generate_with_fallback(client, prompt)
    except errors.APIError as error:
        raise AgentAPIError(
            "Gemini API error while running the synthesizer "
            f"(HTTP {error.code}): {error.message or error}"
        ) from error
    except RuntimeError as error:
        raise AgentAPIError(
            f"Gemini request failed while running the synthesizer: {error}"
        ) from error

    raw_text = result.get("text", "")

    if not raw_text.strip():
        raise AgentResponseError("Synthesizer returned an empty response")

    try:
        synthesizer_data = json.loads(_strip_code_fences(raw_text))
    except json.JSONDecodeError as error:
        raise AgentResponseError(
            "Synthesizer returned malformed JSON: "
            f"{error.msg} at line {error.lineno} column {error.colno}. "
            f"Response started with: {raw_text[:300]!r}"
        ) from error

    return _validate_synthesizer_data(synthesizer_data)

