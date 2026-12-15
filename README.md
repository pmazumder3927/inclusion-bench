# inclusion-bench

![results dashboard](examples/results.png)

can an llm write a story using only a language's most common words? mostly no.

- **the test.** each model gets a top-n frequency word list plus a few target words, and has to write a story that uses only the list and includes every target. 12 languages.
- **no fuzzy grading.** models answer as a json array of words, so checking compliance is a lookup, not a tokenizer argument.
- **one key, many models.** everything goes through openrouter, runs in parallel, and ends in a plotly dashboard like the one above.

in the run pictured (1,027 trials) 23.7% of stories met every constraint. average vocabulary compliance was 90.8%, target inclusion 98.0%.

## quickstart

```bash
pip install -r requirements.txt
python -m vocab_story_bench --interactive
```

needs `OPENROUTER_API_KEY` in your environment or a `.env` file. interactive mode walks you through languages, vocabulary sizes, models and trial counts, then runs.

## command line

```bash
# fetch vocabulary data
python -m vocab_story_bench fetch --langs en es fr --top 3000

# run benchmark
python -m vocab_story_bench run \
  --languages en es fr \
  --vocab-sizes 1000 2000 \
  --models-config configs/models.yaml \
  --trials 3

# rebuild the dashboard from an existing run
python -m vocab_story_bench viz outputs/parallel_*/details.jsonl

# retry rows that came back empty and merge them in
python -m vocab_story_bench rerun-failed outputs/parallel_*/details.jsonl
```

`run` also takes `--num-targets` (default 5), `--story-length` (default 150 words), `--parallel` (default 8) and `--output-dir`. `--languages all` runs everything.

languages: `en es fr de it pt ru zh_cn ja ko ar hi`. word lists come from the [FrequencyWords](https://github.com/hermitdave/FrequencyWords) frequency lists and are downloaded on demand.

## models

`configs/models.yaml` is a list of openrouter model ids, each with an optional label and params:

```yaml
models:
  - model: openai/gpt-5
    label: gpt5-low
    params:
      reasoning_effort: low

  - model: anthropic/claude-opus-4.1
    label: claude-4-opus

  - model: qwen/qwen3-8b:free
    label: qwen3-8b
```

the checked-in config has gpt-5 at three reasoning levels, grok-4, claude sonnet 4 / opus 4.1, three qwen3 sizes and gpt-oss 20b / 120b. add any model from [openrouter.ai/models](https://openrouter.ai/models).

## how it works

1. the model receives a constrained vocabulary (e.g. the top 1000 words in a language) and the target words
2. it writes a story as structured json: `{"words": ["the", "child", "found", "..."]}`
3. validation checks every word against the vocabulary and checks the targets are present
4. results are aggregated per model and per language

each run writes `outputs/parallel_<timestamp>/` with `details.jsonl` (trial by trial), `summary.json` (aggregates) and `dashboard.html`.

### metrics

- **compliance**: share of words inside the allowed vocabulary
- **target inclusion**: share of required words present
- **pass rate**: trials meeting every constraint
- **time**: median response time

## license

mit
