#%% Task 1: imports, paths, and download function (run first)
"""Tasks 1-3: download fold1, prepare NER data, and fine-tune BERT.

Install: python -m pip install --use-pep517 datasets transformers torch accelerate evaluate seqeval
Run: python Sequence_Labeling_TM_code.py (or run all #%% cells in order).
Paths are relative to this script; interactive cells use the working directory.

Data: https://github.com/alexbrandsen/Archaeo-NER-data-English/tree/main/5-folds-test-train-val-split/fold1
Alignment, Trainer, and metrics reused from:
https://huggingface.co/learn/llm-course/chapter7/2
"""

import json
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlopen
import time


BASE_URL= (
    "https://raw.githubusercontent.com/alexbrandsen/"
    "Archaeo-NER-data-English/main/5-folds-test-train-val-split/fold1"
)
#Interactive cells may not define __file__; in that case open this project
# as the working directory before running the cells.
PROJECT_DIR =Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = PROJECT_DIR / "data" / "fold1"
FILENAMES = ("train.txt","val.txt", "test.txt")
MODEL_CHECKPOINT = "bert-base-cased"
PROCESSED_DIR = DATA_DIR.parent / "processed"
OUTPUT_DIR= PROJECT_DIR / "outputs"
# Saved Colab run that the report quotes (scored with --evaluate-only).
RESULTS_DIR = PROJECT_DIR / "results"


def download_data():
    """Download the original fold1 files; skip existing nonempty files."""
    DATA_DIR.mkdir(parents=True,exist_ok=True)

    for filename in FILENAMES:
        destination =DATA_DIR / filename
        if destination.is_file() and destination.stat().st_size > 0:
            print(f"Already exists: {destination}")
            continue

        print(f"Downloading {filename}...", flush=True)
        with urlopen(f"{BASE_URL}/{filename}", timeout= 60) as response:
            content = response.read()
        if not content.strip():
            raise ValueError(f"Downloaded file is empty: {filename}")

        #Write only after the download finishes successfully.
        destination.write_bytes(content)
        print(f"Saved {destination} ({len(content):,} bytes)")


#%% Task 2: conversion and alignment functions (run second)
def read_iob( path):
    """Read word/POS/NER rows into sentences of tokens and BIO tags; ignore POS."""
    sentences = []
    words, tags = [],[]
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start = 1):
            if not line.strip():
                if words:
                    sentences.append({"tokens":words, "ner_tags": tags})
                    words, tags = [], []
                continue

            columns= line.split()
            if len(columns) != 3:
                raise ValueError(f"{path}:{line_number}: expected word, POS, NER")
            word,_pos, tag = columns
            if tag != "O" and (not tag.startswith(("B-", "I-")) or not tag[2:]):
                raise ValueError(f"{path}:{line_number}: invalid BIO label {tag}")
            words.append(word)
            tags.append( tag)

    #These files do not end with a blank line: keep the last sentence too.
    if words:
        sentences.append({"tokens": words, "ner_tags":tags})
    if not sentences:
        raise ValueError(f"No sentences found in {path}")
    return sentences


# Reused from the Week 8 tutorial.
def align_labels_with_tokens(labels, word_ids):
    new_labels = []
    current_word = None
    for word_id in word_ids:
        if word_id != current_word:
            # Start of a new word!
            current_word = word_id
            label = -100 if word_id is None else labels[word_id]
            new_labels.append(label)
        elif word_id is None:
            # Special token
            new_labels.append(-100)
        else:
            # Same word as previous token
            label = labels[word_id]
            # If the label is B-XXX we change it to I-XXX
            if label % 2 == 1:
                label += 1
            new_labels.append(label)
    return new_labels


def prepare_data():
    """Convert, align, and save datasets, tokenizer, and label mappings.

    Return (raw_datasets, tokenized_datasets, tokenizer, label_names).
    """
    from datasets import ClassLabel, Dataset,DatasetDict, Features, Sequence, Value
    from transformers import AutoTokenizer

    sentences ={
        "train": read_iob(DATA_DIR / "train.txt"),
        "validation":read_iob(DATA_DIR / "val.txt"),
        "test": read_iob(DATA_DIR / "test.txt"),
    }

    # Use one label mapping for all splits, derived from training data only.
    entity_types = sorted( {
        tag[2:] for sentence in sentences["train"]
        for tag in sentence["ner_tags"] if tag != "O"
    })
    # B labels must have odd IDs, followed by their I label, for tutorial alignment.
    label_names = ["O"]+ [
        prefix + entity for entity in entity_types for prefix in ("B-", "I-")
    ]
    label2id = {label:index for index, label in enumerate(label_names)}
    features = Features({
        "tokens": Sequence(Value("string")),
        "ner_tags": Sequence(ClassLabel(names = label_names)),
    })
    raw_datasets = DatasetDict()
    for split, examples in sentences.items():
        encoded_examples=[]
        for sentence in examples:
            unknown = set(sentence["ner_tags"])- set(label2id)
            if unknown:
                raise ValueError(f"{split}: labels absent from training: {unknown}")
            encoded_examples.append({
                "tokens": sentence["tokens"],
                "ner_tags" : [label2id[tag] for tag in sentence["ner_tags"]],
            })
        raw_datasets[split] = Dataset.from_list(encoded_examples, features =features)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_CHECKPOINT,use_fast=True,
        cache_dir=str(DATA_DIR.parent.parent / ".cache" / "huggingface"),
    )

    # Reused from the tutorial, including truncation for long inputs.
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(
            examples["tokens"], truncation=True, is_split_into_words=True
        )
        all_labels = examples["ner_tags"]
        new_labels = []
        for i, labels in enumerate(all_labels):
            word_ids = tokenized_inputs.word_ids(i)
            new_labels.append(align_labels_with_tokens(labels, word_ids))
        tokenized_inputs["labels"] = new_labels
        return tokenized_inputs

    tokenized_datasets= raw_datasets.map(
        tokenize_and_align_labels, batched=True,
        remove_columns=raw_datasets["train"].column_names,
    )

    PROCESSED_DIR.mkdir(parents= True, exist_ok=True)
    raw_datasets.save_to_disk(str(PROCESSED_DIR / "raw_datasets"))
    tokenized_datasets.save_to_disk( str(PROCESSED_DIR / "tokenized_datasets"))
    tokenizer.save_pretrained(str(PROCESSED_DIR / "tokenizer"))
    (PROCESSED_DIR / "label_mapping.json").write_text(
        json.dumps({
            "model_checkpoint": MODEL_CHECKPOINT,
            "label_names":label_names,
            "label2id": label2id,
            "id2label": {index: label for index,label in enumerate(label_names)},
            "alignment": "all_subtokens; B-to-I for continuation subtokens; special tokens=-100",
        }, indent=2)+ "\n", encoding="utf-8",
    )

    print(f"Labels: {label_names}")
    for split, dataset in raw_datasets.items():
        word_count = sum( len(row["tokens"]) for row in dataset)
        print(
            f"{split}: {len(dataset):,} sentences, {word_count:,} words, "
            f"{len(tokenized_datasets[split]):,} model input sequences"
        )
    print(f"Task 2 outputs saved to {PROCESSED_DIR}")
    return raw_datasets, tokenized_datasets,tokenizer, label_names


#%% Task 3: fine-tuning and evaluation (Week 8 tutorial)
def fine_tune_model(raw_datasets, tokenized_datasets, tokenizer,label_names):
    """Reuse the tutorial training/evaluation; save test predictions for Tasks 4-6."""
    import evaluate
    import numpy as np
    from transformers import (
        AutoModelForTokenClassification, DataCollatorForTokenClassification,
        Trainer, TrainingArguments, set_seed,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    metric = evaluate.load("seqeval")

    # Reused from the tutorial: scores include all labelled subtokens.
    def compute_metrics(eval_preds):
        logits, labels = eval_preds
        predictions = np.argmax(logits, axis=-1)
        true_labels = [[label_names[l] for l in label if l != -100] for label in labels]
        true_predictions = [
            [label_names[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        all_metrics = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": all_metrics["overall_precision"],
            "recall": all_metrics["overall_recall"],
            "f1": all_metrics["overall_f1"],
            "accuracy": all_metrics["overall_accuracy"],
        }

    id2label = {i: label for i, label in enumerate(label_names)}
    label2id = {v: k for k, v in id2label.items()}
    set_seed(42)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT, id2label=id2label, label2id=label2id,
        cache_dir=str(PROJECT_DIR / ".cache" / "huggingface"),
    )
    # Tutorial settings; eval_strategy is the current name of evaluation_strategy.
    # Save locally instead of uploading to the Hub.
    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        num_train_epochs=3,
        weight_decay=0.01,
        push_to_hub=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    print(f"Training device: {trainer.args.device}")
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR / "model"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "model"))
    (OUTPUT_DIR / "training_args.json").write_text(args.to_json_string(),encoding="utf-8")

    # Assignment addition: evaluate the final model on the held-out test split.
    test_output = trainer.predict(tokenized_datasets["test"], metric_key_prefix ="test")
    test_metrics = test_output.metrics
    predictions = np.argmax(test_output.predictions, axis = -1)

    # Assignment addition: export original-word BIO labels for the teammate.
    # First subtoken only; these word-level records differ from tutorial metrics.
    test_predictions =[]
    for i, row in enumerate(raw_datasets["test"]):
        inputs = tokenizer(row["tokens"], truncation=True,is_split_into_words=True)
        word_ids = inputs.word_ids()
        first_subtokens = [
            j for j, word_id in enumerate(word_ids)
            if word_id is not None and (j == 0 or word_id != word_ids[j-1])
        ]
        if len(first_subtokens) != len(row["tokens"]):
            raise ValueError("Test sentence was truncated; cannot export all word predictions.")
        test_predictions.append({
            "sentence_id": i,
            "tokens" : row["tokens"],
            "true_labels": [label_names[label] for label in row["ner_tags"]],
            "predicted_labels": [label_names[predictions[i,j]] for j in first_subtokens],
        })
    (OUTPUT_DIR / "test_predictions.json").write_text(
        json.dumps(test_predictions, ensure_ascii=False, indent =2) + "\n", encoding="utf-8",
    )
    (OUTPUT_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(test_metrics,indent=2))
    print(f"Task 3 outputs saved to {OUTPUT_DIR}")
    return trainer, test_predictions, test_metrics


#%% Tasks 4-6: entity spans, data statistics, and the extended evaluation
def get_entities(labels):
    """Return the entities of one BIO sequence as (type, first word, last word).

    An I- label that does not continue an entity of its own type opens a new
    entity, the same rule the conlleval script uses.
    """
    entities= []
    start = None
    for i, label in enumerate(list(labels)+ ["O"]):
        if start is not None and label == "I-" + labels[start][2:]:
            continue
        if start is not None:
            entities.append((labels[start][2:], start, i-1))
            start = None
        if label != "O":
            start = i
    return entities


def data_statistics(raw_datasets, tokenizer,label_names):
    """Report section 'Data': entities per type and split, O share, long entities."""
    entity_types = sorted({label[2:] for label in label_names if label != "O"})
    statistics ={}
    for split, dataset in raw_datasets.items():
        sentences = [[label_names[tag] for tag in row["ner_tags"]] for row in dataset]
        entities = [entity for labels in sentences for entity in get_entities( labels)]
        word_count = sum(len(labels) for labels in sentences)
        #Without truncation, to count the sentences that the 512 limit cuts off.
        words = [row["tokens"] for row in dataset]
        lengths = [len(ids) for ids in tokenizer(words, is_split_into_words =True)["input_ids"]]
        statistics[split] = {
            "sentences": len(sentences),
            "words":word_count,
            "entities": len(entities),
            "entities_per_type": {t: sum(e[0] == t for e in entities) for t in entity_types},
            "O_share": sum(labels.count("O") for labels in sentences) / word_count,
            "multi_word_entities": sum(last > first for _, first,last in entities),
            "truncated_sentences": sum(n > tokenizer.model_max_length for n in lengths),
        }
    (PROCESSED_DIR / "data_statistics.json").write_text(
        json.dumps(statistics, indent=2) + "\n",encoding="utf-8",
    )
    print(f"{'type':<6}"+ "".join(f"{split:>12}" for split in statistics))
    for entity_type in entity_types:
        print(f"{entity_type:<6}" + "".join(
            f"{s['entities_per_type'][entity_type]:>6} ({s['entities_per_type'][entity_type] / s['entities']:.1%})"
            for s in statistics.values()
        ))
    for split,s in statistics.items():
        print(
            f"{split}: {s['entities']:,} entities, {s['multi_word_entities']:,} multi-word, "
            f"O share {s['O_share']:.1%}, truncated sentences {s['truncated_sentences']}"
        )
    return statistics


def precision_recall_f1(correct, predicted, true):
    """Scores from counts; a score with an empty denominator is 0."""
    precision = correct / predicted if predicted else 0.0
    recall= correct / true if true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,"support": true}


def evaluate_predictions(predictions_file):
    """Tasks 4-6 on the word-level test predictions exported in Task 3."""
    rows = json.loads(Path(predictions_file).read_text(encoding = "utf-8"))
    true_labels = [label for row in rows for label in row["true_labels"]]
    pred_labels = [label for row in rows for label in row["predicted_labels"]]
    entity_types = sorted({label[2:] for label in true_labels+pred_labels if label != "O"})

    # Task 4: every B- and I- label, one original word at a time.
    label_scores = { }
    for label in (prefix + t for t in entity_types for prefix in ("B-", "I-")):
        correct = sum(t == p == label for t, p in zip(true_labels,pred_labels))
        label_scores[label] = precision_recall_f1(
            correct, pred_labels.count(label), true_labels.count(label)
        )

    # Tasks 4 and 5: a full entity is found only when its type and both ends match,
    # so every word of it has the right label.
    true_entities, pred_entities = set(),set()
    for i, row in enumerate(rows):
        true_entities.update((i,)+ e for e in get_entities(row["true_labels"]))
        pred_entities.update((i,) + e for e in get_entities(row["predicted_labels"]))
    entity_scores = {}
    for entity_type in entity_types:
        true_set = {e for e in true_entities if e[1] == entity_type }
        pred_set = {e for e in pred_entities if e[1] == entity_type}
        entity_scores[entity_type] = precision_recall_f1(
            len(true_set & pred_set), len(pred_set),len(true_set)
        )

    #Task 6: micro pools the counts of all entities, macro averages the per-type F1.
    micro = precision_recall_f1(
        len(true_entities & pred_entities), len(pred_entities), len(true_entities)
    )
    macro_f1 =sum(s["f1"] for s in entity_scores.values()) / len(entity_scores)

    print(f"{'type':<5}{'B- P/R/F':>22}{'I- P/R/F':>22}{'entity P/R/F':>22}{'n':>6}")
    for t in entity_types:
        cells = [label_scores["B-"+t], label_scores["I-" + t], entity_scores[t]]
        print(f"{t:<5}" + "".join(
            f"{c['precision']:>8.3f}{c['recall']:>7.3f}{c['f1']:>7.3f}" for c in cells
        )+ f"{entity_scores[t]['support']:>6}")
    print(
        f"All entities (micro): P {micro['precision']:.3f} R {micro['recall']:.3f} "
        f"F1 {micro['f1']:.3f}; macro F1 {macro_f1:.3f}"
    )
    evaluation = {
        "label_scores": label_scores,
        "entity_scores":entity_scores,
        "micro": micro,
        "macro_f1": macro_f1,
    }
    output_file= Path(predictions_file).with_name("evaluation_metrics.json")
    output_file.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    print(f"Tasks 4-6 outputs saved to {output_file}")
    return evaluation


#%% Run Tasks 1-2 (run the definition cells above first)
if __name__ == "__main__":
    try:
        download_data()
        raw_datasets, tokenized_datasets, tokenizer, label_names= prepare_data()
        data_statistics(raw_datasets, tokenizer, label_names)
    except (URLError, OSError, ValueError, ImportError) as error:
        sys.exit(f"Data preparation failed: {error}")


#%% Run Task 3 (requires the outputs from the preceding cell)
# --evaluate-only skips the fine-tuning and scores the saved run in results/.
if __name__ == "__main__" and "--evaluate-only" not in sys.argv:
    start= time.time()
  
    trainer, test_predictions, test_metrics = fine_tune_model(
        raw_datasets, tokenized_datasets, tokenizer, label_names,
    )
    end = time.time()
    print("The program takes %s seconds" % (end - start))

    # Keep the time and the GPU with the scores of the same run, so the report can quote them.
    import torch
    test_metrics["fine_tune_and_test_seconds"] = round(end - start, 1)
    test_metrics["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    (OUTPUT_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8",
    )


#%% Run Tasks 4-6 (needs test_predictions.json from Task 3 or from results/)
if __name__ == "__main__":
    predictions_dir = RESULTS_DIR if "--evaluate-only" in sys.argv else OUTPUT_DIR
    evaluation = evaluate_predictions( predictions_dir / "test_predictions.json")
# %%
