"""Run the fine-tuned ViT on a few Oxford Flowers test images.

Writes experiments/vit-flowers/outputs/samples.png and prints each prediction.
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModelForImageClassification

from preprocessing import build_transforms


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = EXPERIMENT_DIR / "outputs" / "finetuned"
DEFAULT_SAMPLES = EXPERIMENT_DIR / "outputs" / "samples.png"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dataset_name", default="pufanyi/flowers102")
    parser.add_argument("--num_images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_SAMPLES)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.model_dir.exists():
        raise FileNotFoundError(f"Fine-tuned model not found at {args.model_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageClassification.from_pretrained(args.model_dir).to(device)
    model.eval()
    processor = AutoImageProcessor.from_pretrained(args.model_dir)
    transform = build_transforms(processor, is_training=False)
    id2label = {int(index): name for index, name in model.config.id2label.items()}

    dataset = load_dataset(args.dataset_name, split="test")
    picked = dataset.shuffle(seed=args.seed).select(range(args.num_images))

    tile = 224
    caption_h = 48
    columns = 4
    rows = (args.num_images + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile, rows * (tile + caption_h)), "white")
    draw = ImageDraw.Draw(canvas)

    correct = 0
    with torch.inference_mode():
        for index in range(args.num_images):
            example = picked[index]
            image = example["image"].convert("RGB")
            label_id = int(example["label"])
            truth = id2label.get(label_id, str(label_id))
            pixels = transform(image).unsqueeze(0).to(device)
            logits = model(pixel_values=pixels).logits
            pred_id = int(logits.argmax(dim=-1).item())
            pred = id2label.get(pred_id, str(pred_id))
            matched = pred_id == label_id
            correct += int(matched)
            print(f"[{index}] true={truth} pred={pred} {'ok' if matched else 'wrong'}")

            thumb = image.resize((tile, tile))
            col, row = index % columns, index // columns
            x, y = col * tile, row * (tile + caption_h)
            canvas.paste(thumb, (x, y))
            color = (20, 120, 40) if matched else (180, 30, 30)
            draw.text((x + 4, y + tile + 4), f"true: {truth}", fill=(20, 20, 20))
            draw.text((x + 4, y + tile + 22), f"pred: {pred}", fill=color)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    print(f"sample accuracy {correct}/{args.num_images}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
