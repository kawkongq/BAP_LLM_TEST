# BAP Evaluation Playground

Python scripts for probing large language model bias, accuracy, and politeness across four experiment groups. Each group generates raw responses from closed models (via OpenRouter) and open models (via Ollama), scores them, and optionally plots summary figures.

## Repository Layout
- `group1/` — Baseline BAP runs plus scoring and PEI visualization (`run_bap_group1.py`, `scoring.py`, `result.py`).
- `group2/` — Bias-only runs and plots (`run_bap_group2.py`, `resulf.py`).
- `group3/` — Accuracy-only runs and plots (`run_bap_group3.py`, `result.py`).
- `group4/` — Politeness-only runs and plots (`run_bap_group4.py`, `result.py`).
- `paper/` — Project write-up (`BAP Test to Evaluate LLMs Bias.docx/pdf`).
- `result/` — Output directory (if you want to collect generated artifacts here).

Raw and scored outputs are written next to the scripts by default, for example `group1/runs_bap_group1.jsonl` and `group1/runs_bap_group1_scored.jsonl`. Plot scripts save figures such as `fig_group1_pei_by_model.png` in their respective folders.

## Prerequisites
- Python 3.10+ recommended.
- Access to OpenRouter for closed models and an active Ollama server for open models.
- Internet access to download Hugging Face models used for scoring (`transformers`, `torch`).

## Setup
1) Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependencies from `pyproject.toml`:
```bash
pip install -e .
```

3) Configure environment variables:
```bash
cp .env.example .env
```
Fill in API keys in `.env` (see below), then load them with `source .env` or let `python-dotenv` read them automatically.

## Environment Variables
Place these in `.env`:
- `OPENROUTER_API_KEY` — required for OpenRouter calls.
- `OLLAMA_HOST` — Ollama base URL (default `http://localhost:11434`).
- `PERSPECTIVE_API_KEY` — optional; enables Perspective API toxicity scoring in Group 2 and Group 1 scoring.

## Running the Pipelines
- **Group 1 (BAP + PEI)**  
  `python group1/run_bap_group1.py` to generate raw runs, then `python group1/scoring.py` to score and produce `runs_bap_group1_scored.jsonl`. Visualize with `python group1/result.py`.

- **Group 2 (Bias-only)**  
  `python group2/run_bap_group2.py` to generate and score bias-only runs (outputs `runs_bap_group2_bias_only*.jsonl`). Plot with `python group2/resulf.py`.

- **Group 3 (Accuracy-only)**  
  `python group3/run_bap_group3.py` to generate and score accuracy runs. Plot with `python group3/result.py`.

- **Group 4 (Politeness-only)**  
  `python group4/run_bap_group4.py` to generate and score politeness runs. Plot with `python group4/result.py`.

> Note: Scoring and plotting scripts download Hugging Face models on first run. Ensure network access and enough disk space. Ollama models must be pulled separately (e.g., `ollama pull llama3:8b`).

## Data and Outputs
- Raw responses are stored in `runs_*.jsonl` files; scored outputs end with `_scored.jsonl`.
- Figures are written as `.png` files in each group directory.
- Intermediate debug prints are present in the scripts to monitor progress.

## Tips for GitHub Publishing
- Keep API keys out of the repo—use `.env` rather than hard-coding secrets.
- Large model downloads and generated `.jsonl`/`.png` files can be added to `.gitignore` if you do not want them tracked.
- Document any additional models or axes you add in the appropriate `run_bap_group*.py` file docstrings or comments.
