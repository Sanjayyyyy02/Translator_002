"""Run a resumable FLORES-200 benchmark without importing the Flask app."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape


HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.json"
DATASET_DIR = HERE / "dataset"
OUTPUT_FIELDS = [
    "source_language", "target_language", "language_pair", "sentence_count",
    "chrF++", "spBLEU", "standard_BLEU", "total_inference_time",
    "average_inference_time", "failed_sentences", "status",
]


class EvaluationError(Exception):
    """A user-facing error that should stop evaluation without a traceback."""


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    if config.get("split") != "devtest":
        raise EvaluationError("Only the public devtest split is allowed.")
    return config


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--pair", help="Configured direction, for example Tamil-Kannada")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--list-pairs", action="store_true")
    return parser.parse_args()


def select_pairs(config, requested_pair):
    pairs = config["language_pairs"]
    if not requested_pair:
        return pairs
    selected = [pair for pair in pairs if pair["id"].casefold() == requested_pair.casefold()]
    if not selected:
        choices = ", ".join(pair["id"] for pair in pairs)
        raise EvaluationError(f"Unknown pair {requested_pair!r}. Configured pairs: {choices}")
    return selected


def dataset_config(pair):
    """FLORES has pair configs for English pairs and one all-language config otherwise."""
    english_code = "eng_Latn"
    if english_code in (pair["source_code"], pair["target_code"]):
        other_code = pair["target_code"] if pair["source_code"] == english_code else pair["source_code"]
        return f"{english_code}-{other_code}"
    return "all"


def load_pair_rows(config, pair, token):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise EvaluationError(
            "Missing benchmark package 'datasets'. Install evaluation/flores200/requirements.txt."
        ) from error

    config_name = dataset_config(pair)
    try:
        dataset = load_dataset(
            config["dataset_id"],
            name=config_name,
            split=config["split"],
            revision=config.get("dataset_revision") or "main",
            token=True if token else None,
        )
    except Exception as error:
        message = str(error)
        lowered = message.lower()
        if any(term in lowered for term in ("gated", "401", "403", "unauthorized", "access")):
            raise EvaluationError(
                "FLORES access was denied. Accept the dataset conditions while signed in, "
                "then run `huggingface-cli login` or set HF_TOKEN. Original message: " + message
            ) from error
        raise EvaluationError(f"Could not load {config['dataset_id']} {config_name}/{config['split']}: {message}") from error

    source_column = f"sentence_{pair['source_code']}"
    reference_column = f"sentence_{pair['target_code']}"
    columns = set(dataset.column_names)
    missing = [column for column in (source_column, reference_column) if column not in columns]
    if missing:
        raise EvaluationError(
            f"Config {config_name!r} is missing expected columns {missing}; "
            f"actual columns are {sorted(columns)}."
        )

    actual_count = len(dataset)
    if actual_count != config["expected_sentences"]:
        raise EvaluationError(
            f"Expected {config['expected_sentences']} rows in {config['split']}, got {actual_count}."
        )

    rows = []
    for index, item in enumerate(dataset):
        source = item[source_column]
        reference = item[reference_column]
        if not isinstance(source, str) or not isinstance(reference, str):
            raise EvaluationError(f"Non-text sentence at row {index + 1} in {config_name}.")
        if "\n" in source or "\r" in source or "\n" in reference or "\r" in reference:
            raise EvaluationError(f"Embedded line break at row {index + 1}; refusing to break file alignment.")
        rows.append({
            "id": str(item.get("id", index + 1)),
            "source": source,
            "reference": reference,
        })

    return rows, config_name, getattr(dataset, "_fingerprint", None), sorted(columns)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_spm_model(config):
    """Fetch and validate the official tokenizer; failure disables only spBLEU."""
    model_path = DATASET_DIR / "flores200_sacrebleu_tokenizer_spm.model"
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not model_path.is_file():
        partial_path = model_path.with_suffix(model_path.suffix + ".part")
        request = urllib.request.Request(
            config["flores_spm_url"], headers={"User-Agent": "FLORES-200-evaluator/1.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response, partial_path.open("wb") as output:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
            partial_path.replace(model_path)
        except (OSError, urllib.error.URLError) as error:
            partial_path.unlink(missing_ok=True)
            return None, f"Official FLORES SPM download failed: {error}"

    try:
        import sentencepiece as sentencepiece
        processor = sentencepiece.SentencePieceProcessor(model_file=str(model_path))
        if processor.get_piece_size() < 1000:
            return None, "Official SPM validation failed: unexpectedly small vocabulary."
    except Exception as error:
        return None, f"Official FLORES SPM validation failed: {error}"

    return (model_path, processor), None


class Translator:
    """Keep one local model and tokenizer for the entire evaluation process."""

    def __init__(self, config, requested_device, batch_size):
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as error:
            raise EvaluationError("PyTorch and Transformers must be installed from the project requirements.") from error

        self.torch = torch
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise EvaluationError("CUDA was requested but is not available.")
        self.device = requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_id = config["model_id"]
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_id, src_lang="eng_Latn", local_files_only=True
            )
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id, local_files_only=True
            )
        except OSError as error:
            raise EvaluationError(
                f"The existing model {model_id} is not fully cached locally. "
                "This evaluator will not download model weights."
            ) from error

        self.model.to(self.device)
        self.model.eval()
        self.beams = config["generation"]["num_beams"]
        self.max_length = config["generation"]["max_length"]
        self.batch_size = batch_size
        self.model_revision = getattr(self.model.config, "_commit_hash", None)
        if not self.model_revision:
            try:
                from huggingface_hub import try_to_load_from_cache
                cached_config = try_to_load_from_cache(model_id, "config.json")
                if cached_config:
                    snapshot = Path(cached_config).parent
                    if snapshot.parent.name == "snapshots":
                        self.model_revision = snapshot.name
            except Exception:
                self.model_revision = None

    def translate_batch(self, sentences, source_code, target_code):
        self.tokenizer.src_lang = source_code
        encoded = self.tokenizer(
            sentences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        target_id = self.tokenizer.convert_tokens_to_ids(target_code)
        with self.torch.inference_mode():
            sequences = self.model.generate(
                **encoded,
                forced_bos_token_id=target_id,
                num_beams=self.beams,
                max_length=self.max_length,
                do_sample=False,
            )
        return self.tokenizer.batch_decode(sequences, skip_special_tokens=True)


def read_progress(progress_path):
    latest = {}
    if not progress_path.exists():
        return latest
    with progress_path.open(encoding="utf-8") as progress_file:
        for line in progress_file:
            try:
                record = json.loads(line)
                latest[record["id"]] = record
            except (json.JSONDecodeError, KeyError):
                continue
    return latest


def recorded_inference_seconds(progress_path):
    total = 0.0
    if not progress_path.exists():
        return total
    with progress_path.open(encoding="utf-8") as progress_file:
        for line in progress_file:
            try:
                total += float(json.loads(line).get("seconds", 0))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    return total


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for line in lines:
            output_file.write(line + "\n")


def append_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        output_file.flush()
        os.fsync(output_file.fileno())


def pair_paths(run_root, pair_id):
    safe_id = pair_id.replace("/", "_")
    return {
        "source": run_root / "sources" / f"{safe_id}.txt",
        "reference": run_root / "references" / f"{safe_id}.txt",
        "hypothesis": run_root / "hypotheses" / f"{safe_id}.txt",
        "examples": run_root / "examples" / f"{safe_id}.csv",
        "progress": run_root / "logs" / f"{safe_id}.progress.jsonl",
        "errors": run_root / "logs" / f"{safe_id}.errors.jsonl",
        "metadata": run_root / "logs" / f"{safe_id}.metadata.json",
    }


def evaluate_rows(rows, pair, translator, paths, mode, dataset_info):
    checkpoint_info = {
        "mode": mode,
        "pair": pair,
        "rows": len(rows),
        "dataset_revision": dataset_info["revision"],
        "dataset_config": dataset_info["config"],
        "dataset_fingerprint": dataset_info["fingerprint"],
    }
    if paths["metadata"].exists():
        try:
            old_info = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise EvaluationError(f"Cannot read resume metadata for {pair['id']}: {error}") from error
        if old_info != checkpoint_info:
            raise EvaluationError(
                f"Resume metadata for {pair['id']} does not match this dataset/configuration. "
                "Move the old run directory aside before starting a different run."
            )
    else:
        paths["metadata"].parent.mkdir(parents=True, exist_ok=True)
        paths["metadata"].write_text(
            json.dumps(checkpoint_info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    write_lines(paths["source"], [row["source"] for row in rows])
    write_lines(paths["reference"], [row["reference"] for row in rows])

    latest = read_progress(paths["progress"])
    completed = {key: value for key, value in latest.items() if value.get("status") == "ok"}
    pending = [row for row in rows if row["id"] not in completed]
    print(f"{pair['id']}: {len(rows)} selected; {len(completed)} already complete; {len(pending)} pending")

    total_started = time.perf_counter()
    inferred_seconds = recorded_inference_seconds(paths["progress"])
    errors_this_run = []
    for start in range(0, len(pending), translator.batch_size):
        batch = pending[start:start + translator.batch_size]
        batch_started = time.perf_counter()
        try:
            predictions = translator.translate_batch(
                [row["source"] for row in batch], pair["source_code"], pair["target_code"]
            )
            if len(predictions) != len(batch):
                raise RuntimeError(f"Model returned {len(predictions)} outputs for {len(batch)} inputs.")
            elapsed = time.perf_counter() - batch_started
            share = elapsed / max(1, len(batch))
            records = []
            for row, hypothesis in zip(batch, predictions):
                record = {
                    "id": row["id"], "status": "ok", "source": row["source"],
                    "reference": row["reference"], "hypothesis": hypothesis, "seconds": share,
                }
                completed[row["id"]] = record
                records.append(record)
            append_records(paths["progress"], records)
            inferred_seconds += elapsed
        except Exception as error:
            elapsed = time.perf_counter() - batch_started
            error_records = []
            for row in batch:
                record = {
                    "id": row["id"], "status": "error", "source": row["source"],
                    "reference": row["reference"], "hypothesis": "", "error": repr(error),
                    "seconds": elapsed / max(1, len(batch)),
                }
                latest[row["id"]] = record
                errors_this_run.append(record)
                error_records.append(record)
            append_records(paths["progress"], error_records)
            append_records(paths["errors"], error_records)
            inferred_seconds += elapsed

        completed_now = len(completed)
        rate = completed_now / max(0.001, time.perf_counter() - total_started)
        remaining = max(0, len(rows) - completed_now)
        eta_seconds = remaining / rate if rate else 0
        print(
            f"  {completed_now}/{len(rows)} complete; {len(rows) - completed_now - len(errors_this_run)} pending; "
            f"ETA {eta_seconds / 60:.1f} min; current failures {len(errors_this_run)}"
        )
        write_lines(paths["hypothesis"], [
            completed.get(row["id"], {}).get("hypothesis", "") for row in rows
        ])

    # Re-read the checkpoint so the latest retry outcome controls status.
    latest = read_progress(paths["progress"])
    completed = {key: value for key, value in latest.items() if value.get("status") == "ok"}
    failed = [row for row in rows if row["id"] not in completed]
    write_lines(paths["hypothesis"], [
        completed.get(row["id"], {}).get("hypothesis", "") for row in rows
    ])
    paths["examples"].parent.mkdir(parents=True, exist_ok=True)
    with paths["examples"].open("w", newline="", encoding="utf-8") as examples_file:
        writer = csv.DictWriter(examples_file, fieldnames=["dataset_id", "source", "reference", "hypothesis"])
        writer.writeheader()
        examples_written = 0
        for row in rows:
            done = completed.get(row["id"])
            if done:
                writer.writerow({
                    "dataset_id": row["id"], "source": row["source"],
                    "reference": row["reference"], "hypothesis": done["hypothesis"],
                })
                examples_written += 1
                if examples_written >= 10:
                    break
    sources = [row["source"] for row in rows]
    references = [row["reference"] for row in rows]
    hypotheses = [completed.get(row["id"], {}).get("hypothesis", "") for row in rows]
    if not (len(sources) == len(references) == len(hypotheses)):
        raise EvaluationError(f"Internal alignment error for {pair['id']}.")

    return {
        "rows": rows,
        "sources": sources,
        "references": references,
        "hypotheses": hypotheses,
        "completed": completed,
        "failed": failed,
        "attempted_sentences": len(latest),
        "inference_seconds": inferred_seconds,
        "elapsed_this_run": time.perf_counter() - total_started,
    }


def compute_metrics(result, spm):
    try:
        import sacrebleu
        from sacrebleu.metrics import BLEU, CHRF
    except ImportError as error:
        raise EvaluationError(
            "Missing benchmark package 'sacrebleu'. Install evaluation/flores200/requirements.txt."
        ) from error

    if result["failed"]:
        return {
            "chrF++": None, "spBLEU": None, "standard_BLEU": None,
            "chrF++_signature": None, "spBLEU_signature": None,
            "standard_BLEU_signature": None,
            "spBLEU_status": "NOT COMPUTED: pair has failed sentences",
            "sacrebleu_version": sacrebleu.__version__,
        }

    references = result["references"]
    hypotheses = result["hypotheses"]
    if len(references) != len(hypotheses):
        raise EvaluationError("Reference and hypothesis line counts differ; metrics withheld.")

    chrf_metric = CHRF(word_order=2)
    chrf = chrf_metric.corpus_score(hypotheses, [references])
    bleu_metric = BLEU(tokenize="13a")
    standard_bleu = bleu_metric.corpus_score(hypotheses, [references])
    clamp_score = lambda value: max(0.0, min(100.0, value))
    metrics = {
        "chrF++": clamp_score(chrf.score),
        "spBLEU": None,
        "standard_BLEU": clamp_score(standard_bleu.score),
        "chrF++_signature": chrf_metric.get_signature().format(),
        "spBLEU_signature": None,
        "standard_BLEU_signature": bleu_metric.get_signature().format(),
        "spBLEU_status": None,
        "sacrebleu_version": sacrebleu.__version__,
    }

    if spm:
        processor = spm[1]
        tokenized_hypotheses = [" ".join(processor.encode(text, out_type=str)) for text in hypotheses]
        tokenized_references = [" ".join(processor.encode(text, out_type=str)) for text in references]
        spbleu_metric = BLEU(tokenize="none")
        spbleu = spbleu_metric.corpus_score(tokenized_hypotheses, [tokenized_references])
        metrics["spBLEU"] = clamp_score(spbleu.score)
        metrics["spBLEU_signature"] = spbleu_metric.get_signature().format()
        metrics["spBLEU_status"] = "COMPUTED with official FLORES-200 SentencePiece on both sides"
    else:
        metrics["spBLEU_status"] = "NOT COMPUTED: official FLORES-200 SentencePiece model unavailable"
    return metrics


SCRIPT_RANGES = {
    "eng_Latn": ((0x0041, 0x024F),), "deu_Latn": ((0x0041, 0x024F),),
    "tam_Taml": ((0x0B80, 0x0BFF),), "kan_Knda": ((0x0C80, 0x0CFF),),
    "bho_Deva": ((0x0900, 0x097F),),
}


def script_flag(text, language_code):
    ranges = SCRIPT_RANGES.get(language_code)
    if not text or not ranges:
        return ""
    if any(start <= ord(character) <= end for character in text for start, end in ranges):
        return ""
    return "no_expected_script_character_detected"


def punctuation_flag(reference, hypothesis):
    endings = ".!?।"
    if reference.rstrip().endswith(tuple(endings)) and not hypothesis.rstrip().endswith(tuple(endings)):
        return "reference_ending_punctuation_missing_in_hypothesis"
    return ""


def write_error_analysis(pair, result, spm, run_root):
    rows = []
    if result["failed"]:
        for row in result["failed"]:
            rows.append({
                "language_pair": pair["id"], "dataset_id": row["id"],
                "source": row["source"], "reference": row["reference"],
                "hypothesis": "", "sentence_chrF++": "", "flag": "inference_failed",
                "human_review_required": "yes", "review_note": "",
            })
    else:
        try:
            from sacrebleu.metrics import CHRF
            metric = CHRF(word_order=2)
            ranked = []
            for row, reference, hypothesis in zip(
                result["rows"], result["references"], result["hypotheses"]
            ):
                score = max(0.0, min(100.0, metric.sentence_score(hypothesis, [reference]).score))
                flags = [
                    script_flag(hypothesis, pair["target_code"]),
                    punctuation_flag(reference, hypothesis),
                ]
                ranked.append((score, row, reference, hypothesis, [flag for flag in flags if flag]))
            for score, row, reference, hypothesis, flags in sorted(ranked, key=lambda item: item[0])[:50]:
                rows.append({
                    "language_pair": pair["id"], "dataset_id": row["id"],
                    "source": row["source"], "reference": reference,
                    "hypothesis": hypothesis, "sentence_chrF++": round(score, 4),
                    "flag": ";".join(flags) or "low_overlap_review_candidate",
                    "human_review_required": "yes", "review_note": "",
                })
        except ImportError:
            return

    output_path = run_root / "error_analysis.csv"
    existing = []
    if output_path.exists():
        with output_path.open(newline="", encoding="utf-8") as input_file:
            existing = [row for row in csv.DictReader(input_file) if row.get("language_pair") != pair["id"]]
    fields = [
        "language_pair", "dataset_id", "source", "reference", "hypothesis",
        "sentence_chrF++", "flag", "human_review_required", "review_note",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(rows)


def result_row(pair, result, metrics):
    complete = not result["failed"]
    count = len(result["rows"])
    return {
        "source_language": pair["source_language"],
        "target_language": pair["target_language"],
        "language_pair": pair["id"],
        "sentence_count": count,
        "chrF++": "" if metrics["chrF++"] is None else f"{metrics['chrF++']:.4f}",
        "spBLEU": "" if metrics["spBLEU"] is None else f"{metrics['spBLEU']:.4f}",
        "standard_BLEU": "" if metrics["standard_BLEU"] is None else f"{metrics['standard_BLEU']:.4f}",
        "total_inference_time": f"{result['inference_seconds']:.3f}",
        "average_inference_time": f"{result['inference_seconds'] / max(1, result['attempted_sentences']):.6f}",
        "failed_sentences": len(result["failed"]),
        "status": "complete" if complete else "incomplete",
    }


def save_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as input_file:
            existing = {item["language_pair"]: item for item in csv.DictReader(input_file)}
    existing[row["language_pair"]] = row
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(existing[key] for key in sorted(existing))


def save_json(path, config, pair, result, metrics, dataset_info, translator, spm):
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "id": config["dataset_id"], "revision": dataset_info["revision"],
            "config": dataset_info["config"], "split": config["split"],
            "fingerprint": dataset_info["fingerprint"],
            "available_sentences": dataset_info["available_sentences"],
            "evaluated_sentences": len(result["rows"]),
            "schema_columns": dataset_info["columns"],
        },
        "language_pair": pair,
        "model": {"id": config["model_id"], "revision": translator.model_revision},
        "generation": {
            **config["generation"], "batch_size": translator.batch_size,
            "device": translator.device, "mode": dataset_info["mode"],
        },
        "metrics": metrics,
        "official_flores_spm": {
            "path": str(spm[0]) if spm else None,
            "sha256": sha256_file(spm[0]) if spm else None,
            "status": metrics["spBLEU_status"],
        },
        "runtime": {
            "python": sys.version, "platform": platform.platform(),
            "torch": translator.torch.__version__,
            "total_inference_seconds": result["inference_seconds"],
            "wall_seconds_this_run": result["elapsed_this_run"],
            "failed_sentences": len(result["failed"]),
        },
        "alignment": {
            "source_lines": len(result["sources"]),
            "reference_lines": len(result["references"]),
            "hypothesis_lines": len(result["hypotheses"]),
            "verified_equal": len(result["sources"]) == len(result["references"]) == len(result["hypotheses"]),
        },
    }
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def write_bar_chart(path, title, ylabel, items):
    """Create a dependency-free SVG chart from actual computed scores."""
    if not items:
        return False
    width = max(900, 120 * len(items) + 180)
    height = 650
    left, right, top, bottom = 90, 30, 90, 210
    chart_height = height - top - bottom
    chart_width = width - left - right
    bar_width = chart_width / len(items) * 0.62
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fffefa"/>',
        f'<text x="{width / 2}" y="42" text-anchor="middle" font-family="Arial" font-size="24" font-weight="bold">{escape(title)}</text>',
    ]
    for tick in range(0, 101, 20):
        y = top + chart_height * (100 - tick) / 100
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#d7ddd8"/>')
        svg.append(f'<text x="{left-12}" y="{y+5:.1f}" text-anchor="end" font-family="Arial" font-size="13">{tick}</text>')
    svg.append(f'<text x="24" y="{top + chart_height/2}" transform="rotate(-90 24 {top + chart_height/2})" text-anchor="middle" font-family="Arial" font-size="16">{escape(ylabel)}</text>')
    for index, (label, value) in enumerate(items):
        x_center = left + chart_width * (index + 0.5) / len(items)
        bar_height = chart_height * max(0.0, min(100.0, value)) / 100
        y = top + chart_height - bar_height
        svg.append(f'<rect x="{x_center-bar_width/2:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" fill="#1f7166"/>')
        svg.append(f'<text x="{x_center:.1f}" y="{y-8:.1f}" text-anchor="middle" font-family="Arial" font-size="13">{value:.2f}</text>')
        label_y = top + chart_height + 18
        svg.append(f'<text x="{x_center:.1f}" y="{label_y}" transform="rotate(45 {x_center:.1f} {label_y})" text-anchor="start" font-family="Arial" font-size="13">{escape(label)}</text>')
    svg.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(svg), encoding="utf-8")
    return True


def generate_charts(csv_path, chart_dir, pairs_by_id):
    if not csv_path.exists():
        return
    with csv_path.open(newline="", encoding="utf-8") as input_file:
        rows = list(csv.DictReader(input_file))
    metrics = (("chrF++", "chrF++", "chrfpp_by_pair.svg"),
               ("spBLEU", "spBLEU", "spbleu_by_pair.svg"),
               ("standard_BLEU", "Standard BLEU (13a)", "standard_bleu_by_pair.svg"))
    for field, title, filename in metrics:
        actual = [(row["language_pair"], float(row[field])) for row in rows if row.get(field)]
        write_bar_chart(chart_dir / filename, f"FLORES-200 {title} by direction", title + " (0–100)", actual)

    for field, title, filename in metrics:
        grouped = {"English → Indic": [], "Indic → English": []}
        for row in rows:
            if not row.get(field):
                continue
            pair = pairs_by_id[row["language_pair"]]
            value = float(row[field])
            if pair["source_code"] == "eng_Latn" and pair["target_code"] not in ("eng_Latn", "deu_Latn"):
                grouped["English → Indic"].append(value)
            elif pair["target_code"] == "eng_Latn" and pair["source_code"] != "deu_Latn":
                grouped["Indic → English"].append(value)
        summary = [(label, sum(values) / len(values)) for label, values in grouped.items() if values]
        write_bar_chart(chart_dir / f"directional_{filename}", f"Directional mean {title} (pair corpus scores)", title + " (0–100)", summary)

    indic_rows = []
    for row in rows:
        pair = pairs_by_id[row["language_pair"]]
        if pair["source_code"] not in ("eng_Latn", "deu_Latn") and pair["target_code"] not in ("eng_Latn", "deu_Latn") and row.get("chrF++"):
            indic_rows.append((row["language_pair"], float(row["chrF++"])))
    write_bar_chart(chart_dir / "indic_to_indic_chrfpp.svg", "Indic-to-Indic chrF++ by direction", "chrF++ (0–100)", indic_rows)


def resolve_dataset_revision(config, token):
    try:
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(config["dataset_id"], revision=config.get("dataset_revision") or "main", token=token or None)
        return info.sha
    except Exception:
        # Keep the configured branch recorded when Hub metadata cannot be read.
        return config.get("dataset_revision") or "main"


def run():
    arguments = parse_arguments()
    config = load_config()
    if arguments.list_pairs:
        for pair in config["language_pairs"]:
            print(f"{pair['id']}: {pair['source_code']} -> {pair['target_code']}")
        return 0
    if arguments.batch_size is not None and arguments.batch_size < 1:
        raise EvaluationError("Batch size must be at least 1.")

    pairs = select_pairs(config, arguments.pair)
    if arguments.mode == "smoke" and not arguments.pair:
        pairs = pairs[:1]
    try:
        from huggingface_hub import get_token
        token = get_token()
    except ImportError:
        token = os.environ.get("HF_TOKEN")
    revision = resolve_dataset_revision(config, token)
    config["dataset_revision"] = revision

    run_root = HERE / "results" if arguments.mode == "full" else HERE / "results" / "smoke"
    run_root.mkdir(parents=True, exist_ok=True)
    first_rows, first_config, first_fingerprint, first_columns = load_pair_rows(config, pairs[0], token)
    if arguments.mode == "smoke":
        first_rows = first_rows[:20]
    if len(first_rows) != 20 and arguments.mode == "smoke":
        raise EvaluationError(f"Smoke test needs 20 examples, dataset returned {len(first_rows)}.")

    device = arguments.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError as error:
            raise EvaluationError("Install PyTorch from the project requirements first.") from error
    default_batch = config["generation"]["default_cuda_batch_size"] if device == "cuda" else config["generation"]["default_cpu_batch_size"]
    batch_size = arguments.batch_size or default_batch
    translator = Translator(config, device, batch_size)
    spm, spm_error = get_spm_model(config)
    if spm_error:
        print("spBLEU will be NOT COMPUTED:", spm_error)

    pairs_by_id = {pair["id"]: pair for pair in config["language_pairs"]}
    csv_path = run_root / "flores200_results.csv"
    json_path = run_root / "flores200_results.json"
    results = []

    for index, pair in enumerate(pairs):
        if index == 0:
            rows, name, fingerprint, columns = first_rows, first_config, first_fingerprint, first_columns
        else:
            rows, name, fingerprint, columns = load_pair_rows(config, pair, token)
        paths = pair_paths(run_root, pair["id"])
        dataset_info = {
            "revision": revision, "config": name, "fingerprint": fingerprint,
            "available_sentences": config["expected_sentences"],
            "columns": columns, "mode": arguments.mode,
        }
        result = evaluate_rows(rows, pair, translator, paths, arguments.mode, dataset_info)
        metrics = compute_metrics(result, spm)
        row = result_row(pair, result, metrics)
        save_csv(csv_path, row)
        write_error_analysis(pair, result, spm, run_root)
        pair_json = run_root / "results" / f"{pair['id']}.json"
        save_json(pair_json, config, pair, result, metrics, dataset_info, translator, spm)
        results.append({"pair": pair, "result": result, "metrics": metrics, "row": row})
        print(
            f"{pair['id']}: status={row['status']}, rows={row['sentence_count']}, "
            f"chrF++={row['chrF++'] or 'NOT COMPUTED'}, "
            f"spBLEU={row['spBLEU'] or 'NOT COMPUTED'}, "
            f"standard BLEU={row['standard_BLEU'] or 'NOT COMPUTED'}"
        )

    generate_charts(csv_path, run_root / "charts", pairs_by_id)
    with csv_path.open(newline="", encoding="utf-8") as input_file:
        saved_score_rows = list(csv.DictReader(input_file))
    saved_pair_results = []
    for score_row in saved_score_rows:
        pair_json = run_root / "results" / f"{score_row['language_pair']}.json"
        detail = json.loads(pair_json.read_text(encoding="utf-8")) if pair_json.exists() else {}
        saved_pair_results.append({"scores": score_row, "metadata": detail})
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": arguments.mode,
        "dataset_id": config["dataset_id"], "dataset_revision": revision,
        "split": config["split"], "model_id": config["model_id"],
        "model_revision": translator.model_revision,
        "language_pairs": [pair["id"] for pair in config["language_pairs"]],
        "generation": {
            **config["generation"], "batch_size": translator.batch_size,
            "device": translator.device,
        },
        "evaluated_pairs_this_run": [item["pair"]["id"] for item in results],
        "scores": saved_pair_results,
        "runtime": {
            "python": sys.version, "platform": platform.platform(),
            "torch": translator.torch.__version__,
            "total_inference_seconds": sum(item["result"]["inference_seconds"] for item in results),
        },
        "results_csv": str(csv_path),
        "metric_notes": "All scores are corpus-level. Smoke scores are not final benchmark results.",
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")
    print(f"Charts: {run_root / 'charts'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(run())
    except EvaluationError as error:
        print(f"Evaluation stopped: {error}", file=sys.stderr)
        raise SystemExit(2)
