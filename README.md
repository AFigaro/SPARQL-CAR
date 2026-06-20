# SPARQL-CAR: Semantic Check-and-Repair for Text-to-SPARQL

This repository contains the code, prompts, configurations, and evaluation
helpers for the SPARQL-CAR framework used in the TEXT2SPARQL challenge paper.

SPARQL-CAR is a modular Text-to-SPARQL pipeline with three stages:

- initial SPARQL generation from a natural-language question and KG context;
- syntax checking and syntax repair using parser or endpoint feedback;
- semantic checking and repair of executable queries using an LLM judge.

The semantic repair stage can be run with a single general judge, with three
specialised judges in parallel, or with the same specialised judges in a
sequential order.

## Repository Layout

- `src/`: pipeline implementation.
- `configs/`: default runtime configurations.
- `kg_profiles/`: KG profiles used by the context retriever.
- `research_suite/prompt_bank/`: default prompt templates.
- `research_suite/prompt_bank_variants/qwen32b_fewshot/`: few-shot prompt set
  used for Qwen2.5-Coder-32B runs.
- `research_suite/configs/paper/`: configurations for the paper experiments.
- `research_suite/challenge_sets/benchmarks/`: released benchmark JSON files.
- `research_suite/scripts/`: experiment helper scripts.
- `scripts/`: utility scripts for endpoint setup, KG profile building, and
  paper table generation.
- `tests/`: QALD and local benchmark evaluation scripts.
- `benchmarks/`: a small local sanity benchmark for the corporate KG setup.

## Installation

Python 3.11 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For OpenAI-backed runs, create a local environment file or export the variables
directly:

```bash
cp .env.example .env
export OPENAI_API_KEY="..."
```

Local Qwen runs require a working `vllm` installation and a GPU environment
compatible with the selected checkpoint.

## Main Entry Point

Run one request:

```bash
python -m src.main --config configs/default.yaml --request path/to/request.json
```

The request JSON follows the TEXT2SPARQL API shape:

```json
{
  "question": "Who directed Inception?",
  "dataset": "https://text2sparql.aksw.org/2026/dbpedia/"
}
```

## Paper Experiment Helpers

Run QALD conditions:

```bash
bash research_suite/scripts/run_qald_current_design.sh qwen syntax_only
bash research_suite/scripts/run_qald_current_design.sh gpt single_judge --samples 20 --endpoint-source public
```

Run released challenge benchmark conditions:

```bash
bash research_suite/scripts/run_challenge_current_design.sh qwen db26 syntax_only
bash research_suite/scripts/run_challenge_current_design.sh gpt ck26 single_judge
```

Available conditions:

- `one_shot`
- `syntax_only`
- `single_judge`
- `parallel_judges`
- `sequential_judges`

## Evaluation

QALD:

```bash
python tests/evaluate_qald.py \
  --config research_suite/configs/paper/gpt5mini_single_judge_10_10.yaml \
  --language en \
  --samples 10
```

Released benchmark JSON:

```bash
python tests/evaluate_local_benchmark.py \
  --benchmark research_suite/challenge_sets/benchmarks/db26_en_benchmark.json \
  --config research_suite/configs/paper/qwen32b_fewshot_single_judge_10_10.yaml
```

Paper tables can be regenerated from saved result logs with:

```bash
python scripts/analyze_results_for_paper.py --logs results --out results/paper_tables
```

## Corporate KG Setup

The repository does not include the downloaded corporate RDF files. To recreate
the local corporate endpoint and profile:

```bash
bash scripts/fetch_corporate_2026_data.sh
python scripts/build_corporate_profile.py
bash scripts/start_corporate_endpoint.sh
```

The checked-in `kg_profiles/corporate_2026.json` is a minimal profile used so
that configurations can be loaded before the corporate RDF files are available.
Rebuild it after downloading the corporate data.

## Reproducibility Notes

- The public DBpedia profile is included as `kg_profiles/dbpedia_schema.json`.
- The Qwen paper configs use the prompt-bank variant under
  `research_suite/prompt_bank_variants/qwen32b_fewshot/`.
- The GPT-5-mini configs use the default prompt bank under
  `research_suite/prompt_bank/`.
- Local `.env` files, raw result dumps, virtual environments, local endpoint
  data directories, and downloaded corporate RDF files are intentionally ignored
  by `.gitignore`.

## Secrets

No API keys or tokens are stored in this repository. Keep credentials in a local
`.env` file or in your shell environment.
