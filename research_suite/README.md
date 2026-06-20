# Research Suite

This folder contains the experiment-facing assets for the SPARQL-CAR paper.

## Included

- `configs/paper/`: paper-run configs for Qwen2.5-Coder-32B and GPT-5-mini
- `prompt_bank/`: default prompt templates
- `prompt_bank_variants/qwen32b_fewshot/`: Qwen few-shot prompt set used in the reported runs
- `scripts/run_qald_current_design.sh`: QALD runner
- `scripts/run_challenge_current_design.sh`: released challenge benchmark runner
- `scripts/derive_one_shot_from_syntax.py`: derive `one_shot` from the saved syntax-only outputs
- `scripts/monitor_results.py`: simple progress monitor
- `challenge_sets/benchmarks/`: released benchmark JSONs used by the local evaluator

## Data and Runtime Notes

- Raw result dumps are not versioned in this repository.
- Machine-local launchers and endpoint proxy configs are not required for the
  public runners.
- Downloaded corporate RDF files are rebuilt locally with the scripts in
  `scripts/`.

## Conditions

- `one_shot`
- `syntax_only`
- `single_judge`
- `parallel_judges`
- `sequential_judges`
