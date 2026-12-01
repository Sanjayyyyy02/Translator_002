# FLORES-200 evaluation

This standalone benchmark runner evaluates the existing locally cached
`facebook/nllb-200-distilled-600M` model. It does not import Flask's `app.py`,
change model files, train, or fine-tune anything.

## Access and licence

The official `facebook/flores` repository is gated for evaluation use. Accept
its conditions on the Hugging Face dataset page while signed in, then provide a
Hugging Face token through `huggingface-cli login` or the `HF_TOKEN` environment
variable. The runner uses the token only for the dataset client. It never reads
the hidden `test` split; `config.json` pins the public `devtest` split.

FLORES data and its derivatives are subject to the repository's terms. Keep the
downloaded source/reference text and generated benchmark files private unless
the dataset terms explicitly permit sharing them.

## Install

From the project root, with the app environment active:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r evaluation/flores200/requirements.txt --index-url https://pypi.org/simple
```

The evaluation requirements add only Hugging Face `datasets` and SacreBLEU;
SentencePiece, PyTorch, and Transformers are already project dependencies.

## Run

The default is a 20-row smoke run for English-to-Tamil. Smoke results are
stored separately and are never presented as full benchmark scores.

```powershell
python evaluation/flores200/evaluate_flores200.py --mode smoke
python evaluation/flores200/evaluate_flores200.py --mode smoke --pair Tamil-Kannada
python evaluation/flores200/evaluate_flores200.py --mode full --pair English-German
python evaluation/flores200/evaluate_flores200.py --mode full
```

`--mode full` evaluates all 1,012 `devtest` rows for each selected direction.
Use `--pair <configured-id>` for one direction, `--batch-size N` to change
batching, and `--device cpu` or `--device cuda` to select hardware. The default
batch size is 4 on CPU and 8 on CUDA. A full ten-direction CPU run can take a
long time. The script reuses one model instance for all requested directions.

Translation inputs are the raw FLORES sentences: benchmark sentence boundaries
are already set, so application slang expansion, punctuation guessing, and
other `app.py` preprocessing are intentionally omitted. Generation mirrors the
application's beam size and length cap (`num_beams=4`, `max_length=256`) with
sampling disabled. Indic-to-Indic directions go directly from source code to
target code in NLLB.

## Dataset layout and checks

English-centric directions load the matching hyphenated pair configuration.
Tamil-to-Kannada and Kannada-to-Tamil load the `all` configuration and select
`sentence_tam_Taml` and `sentence_kan_Knda`. Each selected configuration must
contain the requested columns and exactly 1,012 `devtest` rows. If access is
gated, a code is missing, or row counts differ, the runner stops with a clear
error instead of substituting data.

The official FLORES-200 SentencePiece model is fetched to `dataset/` when first
needed, checked by SentencePiece, and SHA-256 recorded. If it cannot be fetched
or validated, the run continues with chrF++ and standard BLEU while spBLEU is
recorded as `NOT COMPUTED`; no alternate tokenizer is substituted.

## Metrics and output

- **chrF++:** SacreBLEU `CHRF` with `word_order=2` (character order 6).
- **spBLEU:** both hypotheses and references are encoded with the official
  FLORES-200 SentencePiece model; SacreBLEU corpus BLEU then scores those pieces
  with `tokenize=none`. The recorded signature and SPM hash make the external
  tokenization explicit.
- **Standard BLEU:** SacreBLEU corpus BLEU using tokenizer `13a`.

Corpus metrics are emitted only when every selected row has a hypothesis and
reference. Per-direction files are written under `sources/`, `references/`,
`hypotheses/`, `examples/` (up to ten successful rows), and `logs/`. A JSONL checkpoint is flushed after each batch;
successful rows are reused on resume and failed rows are retried. Failures are
logged and remain blank in the aligned hypothesis file, with the score withheld
until the pair completes.

Full-run CSV/JSON results and score-only SVG charts are written under
`results/`; smoke artifacts are under `results/smoke/`. The error-analysis CSV
keeps low sentence-level chrF++ examples and mechanical script/punctuation
flags for human review. Automatic metric overlap is not a semantic correctness
judgment; grammar and word order still require a person to inspect examples.

The paired FLORES parquet/config schema and the 1,012-row `devtest` size follow
the official dataset card. The official FLORES-200 README documents chrF++ and
the SentencePiece preprocessing used for spBLEU.
