# inclusion-bench
![results](examples/results.png)
benchmark language models on vocabulary-constrained generation. models output structured json word arrays for precise validation.

in the run pictured (1,027 trials), 23.7% of stories met every constraint. average vocabulary compliance was 90.8% and target inclusion 98.0%.

## setup

```bash
git clone https://github.com/pmazumder3927/inclusion-bench.git
cd inclusion-bench
pip install -r requirements.txt
```

set your openrouter api key:
```bash
echo "OPENROUTER_API_KEY=sk-or-..." > .env
```

## usage

### interactive mode

```bash
python -m vocab_story_bench --interactive
```

walks you through language selection, vocabulary sizes, model configuration, and benchmark execution.

### command line

```bash
# fetch vocabulary data
python -m vocab_story_bench fetch --langs en es fr --top 3000

# run benchmark
python -m vocab_story_bench run \
  --languages en es fr \
  --vocab-sizes 1000 2000 \
  --models-config configs/models.yaml \
  --trials 3

# visualize existing results
python -m vocab_story_bench viz outputs/parallel_*/details.jsonl

# retry rows that came back empty and merge them in
python -m vocab_story_bench rerun-failed outputs/parallel_*/details.jsonl
```

`run` also takes `--num-targets` (default 5), `--story-length` (default 150), `--parallel` (default 8) and `--output-dir`. `--languages all` runs all 12: `en es fr de it pt ru zh_cn ja ko ar hi`. word lists come from [FrequencyWords](https://github.com/hermitdave/FrequencyWords).

## models

configure models in `configs/models.yaml`:

```yaml
models:
  # gpt-5 with reasoning levels
  - model: openai/gpt-5
    label: gpt5-low
    params:
      reasoning_effort: low

  - model: openai/gpt-5
    label: gpt5-high
    params:
      reasoning_effort: high

  # claude 4
  - model: anthropic/claude-opus-4.1
    label: claude-4-opus

  # grok
  - model: x-ai/grok-4
    label: grok-4

  # open models
  - model: qwen/qwen3-8b:free
    label: qwen3-8b
```

all models accessed through openrouter's unified api. see [openrouter.ai/models](https://openrouter.ai/models) for available models.

## how it works

1. models receive a constrained vocabulary (e.g., top 1000 words in a language) and some target words
2. they generate stories using only those words
3. output is structured json: `{"words": ["the", "child", "found", "..."]}`
4. validation checks vocabulary compliance and target word inclusion
5. results aggregated across languages and models

each run writes `outputs/parallel_<timestamp>/` with `details.jsonl` (trial by trial), `summary.json` (aggregates) and `dashboard.html`.

### metrics

- compliance: percentage of words within allowed vocabulary
- target inclusion: ratio of required words present
- pass rate: trials meeting all constraints
- execution time: median response time
- coverage: vocabulary utilization

## license

mit
