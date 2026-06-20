# Prompt Bank

This directory contains the default prompt templates used by the GPT-5-mini
paper runs and by the default runtime configuration.

## Included Templates

- `generation/base.txt`
- `judges/general/base.txt`
- `judges/grounding/base.txt`
- `judges/structure/base.txt`
- `judges/constraint/base.txt`
- `repair/syntax_fix.txt`
- `repair/local_edit.txt`

These files are referenced by `src/prompts.py` and by the GPT-5-mini paper configs.

## Qwen Few-Shot Variant

The paper runs for Qwen2.5-Coder-32B use a separate prompt set:

```text
research_suite/prompt_bank_variants/qwen32b_fewshot/
```

That variant is included in this repository as well.
