"""Fine-tune a local ViT checkpoint on Oxford 102 Flowers.

Defaults target this machine (RTX 5050, 8 GB): bf16, batch size 8, 5 epochs.
Nothing is pushed to the Hugging Face Hub.

Smoke test:
    uv run python experiments/vit-flowers/train.py ^
        --output_dir experiments/vit-flowers/outputs/smoke ^
        --max_train_samples 64 --max_eval_samples 32 --num_train_epochs 1

Full run:
    uv run python experiments/vit-flowers/train.py
"""

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForImageClassification,
    DefaultDataCollator,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
)
from transformers.trainer import EvalPrediction

from preprocessing import build_transforms


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = EXPERIMENT_DIR / "models" / "vit-base-patch16-224-in21k"
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "outputs" / "finetuned"
DATASET_NAME = "pufanyi/flowers102"

logger = logging.getLogger(__name__)


@dataclass
class DataTrainingArguments:
    dataset_name: str = field(default=DATASET_NAME, metadata={"help": "Hub dataset id."})
    dataset_config_name: str | None = field(default=None, metadata={"help": "Dataset config name."})
    max_train_samples: int | None = field(
        default=None, metadata={"help": "Truncate the training split (smoke tests)."}
    )
    max_eval_samples: int | None = field(
        default=None,
        metadata={"help": "Truncate validation and test splits (smoke tests)."},
    )
    image_column_name: str = field(default="image")
    label_column_name: str = field(default="label")


@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        default=str(DEFAULT_MODEL_DIR),
        metadata={"help": "Local checkpoint directory or Hub model id."},
    )
    ignore_mismatched_sizes: bool = field(
        default=True,
        metadata={"help": "Replace the ImageNet-21k head with a 102-way flower head."},
    )


def resolve_label_column(dataset, requested: str) -> str:
    columns = dataset["train"].column_names
    if requested in columns:
        return requested
    for candidate in ("label", "labels", "class", "fine_label"):
        if candidate in columns:
            logger.info("Label column %r not found, using %r", requested, candidate)
            return candidate
    raise ValueError(f"Label column {requested!r} not found. Columns: {columns}")


def label_names_for(dataset, label_col: str) -> list[str]:
    feature = dataset["train"].features[label_col]
    if hasattr(feature, "names") and feature.names:
        return list(feature.names)
    unique = sorted(set(dataset["train"][label_col]))
    return [str(label) for label in unique]


def truncate(dataset, split: str, limit: int | None):
    if limit is None or split not in dataset:
        return
    count = min(limit, len(dataset[split]))
    dataset[split] = dataset[split].select(range(count))
    logger.info("Truncated %s to %s samples", split, count)


DEFAULT_TRAINING_ARGS = [
    "--output_dir",
    str(DEFAULT_OUTPUT_DIR),
    "--num_train_epochs",
    "5",
    "--learning_rate",
    "2e-5",
    "--per_device_train_batch_size",
    "8",
    "--per_device_eval_batch_size",
    "8",
    "--bf16",
    "--eval_strategy",
    "epoch",
    "--save_strategy",
    "epoch",
    "--metric_for_best_model",
    "eval_accuracy",
    "--greater_is_better",
    "True",
    "--load_best_model_at_end",
    "--save_total_limit",
    "2",
    "--warmup_steps",
    "0.1",
    "--weight_decay",
    "0.01",
    "--dataloader_num_workers",
    "0",
    "--no_remove_unused_columns",
    "--report_to",
    "none",
    "--do_train",
    "--do_eval",
    "--seed",
    "42",
    "--logging_steps",
    "20",
]


def main():
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
    # User flags come last so they override these defaults (smoke tests pass epochs and sample caps).
    sys.argv = [sys.argv[0], *DEFAULT_TRAINING_ARGS, *sys.argv[1:]]
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    logger.setLevel(logging.INFO)
    logger.info(
        "device=%s cuda=%s bf16=%s",
        training_args.device,
        torch.cuda.is_available(),
        training_args.bf16,
    )

    dataset = load_dataset(data_args.dataset_name, data_args.dataset_config_name)
    label_col = resolve_label_column(dataset, data_args.label_column_name)
    names = label_names_for(dataset, label_col)
    id2label = dict(enumerate(names))
    label2id = {name: index for index, name in id2label.items()}
    logger.info("Classes: %s", len(names))

    sample_label = dataset["train"][0][label_col]
    if isinstance(sample_label, str):
        for split_name in list(dataset.keys()):
            dataset[split_name] = dataset[split_name].map(
                lambda example: {label_col: label2id[example[label_col]]}
            )

    dataset["train"] = dataset["train"].shuffle(seed=training_args.seed)
    truncate(dataset, "train", data_args.max_train_samples)
    truncate(dataset, "validation", data_args.max_eval_samples)
    truncate(dataset, "test", data_args.max_eval_samples)

    model_path = model_args.model_name_or_path
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Local model not found at {model_path}. Download it before training."
        )

    config = AutoConfig.from_pretrained(
        model_path,
        num_labels=len(names),
        label2id=label2id,
        id2label=id2label,
    )
    model = AutoModelForImageClassification.from_pretrained(
        model_path,
        config=config,
        ignore_mismatched_sizes=model_args.ignore_mismatched_sizes,
    )
    image_processor = AutoImageProcessor.from_pretrained(model_path)
    train_transforms = build_transforms(image_processor, is_training=True)
    eval_transforms = build_transforms(image_processor, is_training=False)
    image_col = data_args.image_column_name

    def preprocess(examples, transforms):
        return {
            "pixel_values": [transforms(image.convert("RGB")) for image in examples[image_col]],
            "labels": examples[label_col],
        }

    dataset["train"].set_transform(lambda examples: preprocess(examples, train_transforms))
    for split_name in ("validation", "test"):
        if split_name in dataset:
            dataset[split_name].set_transform(lambda examples: preprocess(examples, eval_transforms))

    def compute_metrics(eval_pred: EvalPrediction):
        predictions = np.argmax(eval_pred.predictions, axis=1)
        return {"accuracy": float(accuracy_score(eval_pred.label_ids, predictions))}

    # Transformers 5 saves ViT weights under the old encoder.layer names by default.
    # Trainer then reloads checkpoints with a raw state_dict, which only matches the
    # current vit.layers parameter names when we skip that legacy rewrite.
    original_save = model.save_pretrained

    def save_pretrained(*args, **kwargs):
        kwargs["save_original_format"] = False
        return original_save(*args, **kwargs)

    model.save_pretrained = save_pretrained

    eval_dataset = dataset["validation"] if training_args.do_eval and "validation" in dataset else None
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"] if training_args.do_train else None,
        eval_dataset=eval_dataset,
        processing_class=image_processor,
        data_collator=DefaultDataCollator(),
        compute_metrics=compute_metrics,
    )

    if training_args.do_train:
        train_result = trainer.train()
        trainer.save_model()
        image_processor.save_pretrained(training_args.output_dir)
        trainer.log_metrics("train", train_result.metrics)
        trainer.save_metrics("train", train_result.metrics)
        trainer.save_state()

    if training_args.do_eval and "test" in dataset:
        metrics = trainer.evaluate(eval_dataset=dataset["test"], metric_key_prefix="test")
        trainer.log_metrics("test", metrics)
        trainer.save_metrics("test", metrics)

    trainer.create_model_card(
        finetuned_from="google/vit-base-patch16-224-in21k",
        dataset=data_args.dataset_name,
        tags=["image-classification", "vision", "vit"],
    )


if __name__ == "__main__":
    main()
