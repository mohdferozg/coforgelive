# Research Co-Scientist

A three-agent pipeline that investigates a scientific research question by
retrieving published literature from arXiv, generating evidence-grounded
hypotheses, critically reviewing them, and producing a qualified research
recommendation that separates direct evidence from inference.

Built as a preparation artefact for the Coforge Senior Forward Deployed
Engineer work-sample interview (December 2026).

## What this demonstrates

The exercise brief evaluates six research-workflow behaviours. All six are
demonstrated with real runs in `runs/`:

1. **Retrieval finds relevant research.** A stopword-filtered AND query to the
   arXiv API retrieves direct-comparison papers for the question
   *"Under what conditions does RAG beat long-context prompting?"* — including
   *ChatQA 2*, *Agri-Query: RAG vs. Long-Context LLMs*, *The Token Tax of
   Epistemic Accuracy*, *Route Before Retrieve*, and *Can Long-Context Language
   Models Subsume Retrieval, RAG, SQL, and More?*
2. **Claims are traceable to retrieved evidence.** Every item in
   `direct_evidence` names the `paper_id` of the abstract it comes from.
3. **Hypotheses are appropriately qualified.** The Researcher assigns
   per-hypothesis confidence (high / medium / low) based on the strength of the
   cited evidence.
4. **The critique identifies limitations and contradictions.** The Critic
   surfaces unsupported inferences, methodological limitations, and evidence
   gaps — naming the specific models, domains, or benchmarks that bound each
   finding.
5. **Evidence is distinguished from inference.** The Synthesizer separates
   `direct_evidence` (quotes from abstracts) from `inferences` (conclusions that
   go beyond the abstracts) from `uncertainties`.
6. **The system fails transparently.** Three failure modes are demonstrated:
   insufficient evidence, LLM unavailability (HTTP 503 across all fallback
   models), and empty retrieval. All fail with stage-specific error messages
   and no fabricated output.

## Architecture
Research question
│
▼
Paper retrieval (arXiv Atom API)
│
▼
Researcher agent (Gemini) ──► hypotheses + evidence gaps
│
▼
Critic agent (Gemini) ──► limitations, unsupported inferences,
│ evidence sufficiency
▼
Synthesizer agent (Gemini) ──► recommendation, direct evidence,
│ inferences, contradictions,
│ uncertainties, confidence
▼
Research report (printed to terminal)

text

Orchestration is sequential Python (`orchestrator.py`). Only the three agent
roles are LLM-backed. State (question, retrieved papers, and the three agent
outputs) is carried explicitly between stages.

### Agent responsibilities

- **Researcher:** examines the retrieved abstracts and proposes hypotheses
  grounded in them. Each hypothesis carries its supporting evidence (with paper
  IDs), reasoning, and per-hypothesis confidence.
- **Critic:** reviews each hypothesis for contradictory findings, unsupported
  inferences, limitations, and overall evidence sufficiency. If the Researcher
  produced no hypotheses, the Critic does not invent reviews.
- **Synthesizer:** produces a qualified recommendation, separates direct
  evidence from inference, carries over the Critic's contradictions and
  uncertainties, and sets overall confidence. If the evidence is insufficient,
  it returns a low-confidence response stating no reliable recommendation can be
  made.

## Setup

Prerequisites: Python 3.14+, a Gemini API key from Google AI Studio.

```powershell
pip install -r requirements.txt
Create a .env file in the project root:

text
GEMINI_API_KEY=your-key-here
.env is listed in .gitignore and must not be committed.

Run
powershell
py main.py
Enter a research question when prompted. Example:

text
Under what conditions does RAG beat long-context prompting?
The report prints the retrieved papers, Researcher hypotheses, Critic findings,
evidence sufficiency, final recommendation, direct evidence, inferences,
contradictions, uncertainties, and overall confidence.

Individual agent tests are available:

powershell
py test_agents.py
py test_researcher.py
py test_critic.py
py test_retrieval.py
py test_gemini.py
Project structure
text
Skeleton_Code/
├── .gitignore
├── agents.py              # Researcher, Critic, Synthesizer agent implementations
├── gemini_client.py       # Gemini client, model discovery, fallback handling
├── main.py                # CLI entry point and report formatting
├── orchestrator.py        # Sequential orchestration of retrieval + agent stages
├── retrieval.py           # arXiv query construction and Atom/XML parsing
├── requirements.txt
├── runs/                  # successful_run, insufficient_evidence, llm_unavailable (2026-12-03)
└── test_*.py              # Per-component and end-to-end tests
Model selection and fallback
gemini_client.py discovers available Gemini models at startup and tries them
in preference order. On HTTP 503 (high demand) it falls back to the next model
in the chain. If all models are unavailable, the pipeline fails cleanly with a
stage-specific error rather than producing fabricated output.

Known limitations
This is an interview-oriented prototype, not a production research platform.
The boundaries below are deliberate and should be understood before relying on
the output.

Retrieval uses abstracts, not full text. Agents reason over the titles and
abstracts returned by arXiv, not over full papers. A claim supported by an
abstract may not be supported by the full paper.

Structural validation does not prove scientific truth. The JSON schema
check proves the output is well-formed. Checking that a cited paper ID belongs
to the retrieved set proves the paper was retrieved. Neither proves the paper
actually supports the cited claim. That requires human or scientific review.

Retrieval relevance depends on query construction. The current query
builder strips stopwords and ANDs the remaining terms. Aggressive stopword
removal can drop meaningful terms ("multi-hop", "causal") for some questions.
The retrieval quality observed on the RAG-vs-long-context question depends on
that question's vocabulary aligning with arXiv paper titles.

The contradictions field may be empty on valid runs. On the successful
run, the Critic identified methodological limitations but no direct
contradiction between papers. An empty contradictions field in that case is
a correct output, not a missing feature.

Confidence scores are model-assigned, not calibrated. The high / medium /
low confidence labels reflect the model's assessment of the evidence strength,
not a calibrated statistical measure.

Non-determinism. The same question may produce different outputs across
runs (the inferences field was empty on one run and populated on another).
This is inherent to LLM-based systems and is why the run artifacts in runs/
are committed alongside the code.

What I would add with more time
Query rewriting before retrieval (key-term extraction with a small stopword
list tuned per domain).

Abstract-level relevance filtering before passing papers to the agents.

An evaluation harness: a fixed set of 10 questions with known-correct
citations, measuring citation precision and recall, and the rate of
insufficient_evidence on genuinely unanswerable questions.

A second critique pass targeting the Synthesizer's output.

Structured logging of the full agent prompt/response chain for each run.

Author
Mohamed Feroz — Senior Forward Deployed Engineer candidate, Coforge, 2026.

text

## Two things to check before you commit

**1. `requirements.txt` matches what's installed.**

```powershell
cat requirements.txt
It should contain at least google-genai, requests, python-dotenv. If you installed anything else (e.g. pytest), add it.