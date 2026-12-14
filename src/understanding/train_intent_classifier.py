import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from datasets import Dataset

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    set_seed
)


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "intent"

MODEL_DIR = ROOT / "models" / "intent_classifier"

EVALUATION_DIR = ROOT / "evaluation"

CHECKPOINT_DIR = ROOT / "models" / "intent_checkpoints"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


MODEL_NAME = "prajjwal1/bert-tiny"

SEED = 42

MAX_LENGTH = 128

LABELS = [
    "exact",
    "semantic",
    "temporal",
    "relationship",
    "general"
]

LABEL2ID = {
    label: index
    for index, label in enumerate(LABELS)
}

ID2LABEL = {
    index: label
    for label, index in LABEL2ID.items()
}


def load_dataset(split):

    df = pd.read_csv(DATA_DIR / f"{split}.csv")

    df["labels"] = df["label"].map(LABEL2ID)

    return Dataset.from_pandas(
        df[["query", "labels"]],
        preserve_index=False
    )


def compute_metrics(eval_prediction):

    logits, labels = eval_prediction

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=list(range(len(LABELS))),
            average="macro",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy_score(
            labels,
            predictions
        ),
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def main():

    set_seed(SEED)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Loading tokenizer and model...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL
    )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Model parameters:", parameter_count)

    train_dataset = load_dataset("train")

    validation_dataset = load_dataset("validation")

    print("Training examples:", len(train_dataset))

    print(
        "Validation examples:",
        len(validation_dataset)
    )

    def tokenize(batch):

        return tokenizer(
            batch["query"],
            truncation=True,
            max_length=MAX_LENGTH
        )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["query"]
    )

    validation_dataset = validation_dataset.map(
        tokenize,
        batched=True,
        remove_columns=["query"]
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    training_args = TrainingArguments(

        output_dir=str(CHECKPOINT_DIR),

        learning_rate=5e-5,

        per_device_train_batch_size=16,

        per_device_eval_batch_size=16,

        num_train_epochs=10,

        weight_decay=0.01,

        warmup_ratio=0.1,

        optim="adamw_torch",

        eval_strategy="epoch",

        save_strategy="epoch",

        logging_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="f1",

        greater_is_better=True,

        save_total_limit=2,

        seed=SEED,

        data_seed=SEED,

        fp16=torch.cuda.is_available(),

        dataloader_num_workers=0,

        report_to="none"
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=validation_dataset,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics
    )

    print("\n========== TRAINING ==========")

    start = perf_counter()

    training_result = trainer.train()

    training_seconds = perf_counter() - start

    print("\n========== VALIDATION ==========")

    validation_metrics = trainer.evaluate()

    print(validation_metrics)

    print("\nSaving best model...")

    trainer.save_model(str(MODEL_DIR))

    tokenizer.save_pretrained(str(MODEL_DIR))

    history = pd.DataFrame(
        trainer.state.log_history
    )

    history.to_csv(
        EVALUATION_DIR / "intent_training_history.csv",
        index=False
    )

    report = {
        "base_model": MODEL_NAME,
        "device": device,
        "parameter_count": parameter_count,
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "epochs": 10,
        "batch_size": 16,
        "learning_rate": 5e-5,
        "weight_decay": 0.01,
        "training_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "training_seconds": training_seconds,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_f1": trainer.state.best_metric,
        "training_metrics": training_result.metrics,
        "validation_metrics": validation_metrics,
        "label2id": LABEL2ID
    }

    with open(
        EVALUATION_DIR / "intent_training_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n========== SUMMARY ==========")

    print(f"Training time: {training_seconds:.2f} seconds")

    print(
        "Best validation F1:",
        trainer.state.best_metric
    )

    print("Model saved to:", MODEL_DIR)

    print("Training completed successfully.")


if __name__ == "__main__":
    main()