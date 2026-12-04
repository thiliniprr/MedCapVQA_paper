# evaluation.py
import torch
from PIL import Image
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


@torch.no_grad()
def generate_captions(
    model,
    processor,
    images: List[Image.Image],
    max_new_tokens: int = 128,
    num_beams: int = 5,
    device: str = "cuda",
) -> List[str]:
    """Generate captions for a batch of images."""
    model.eval()

    inputs = processor(
        images=images,
        return_tensors="pt",
    ).to(device, torch.bfloat16)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        early_stopping=True,
        repetition_penalty=1.5,
        length_penalty=1.0,
    )

    captions = processor.batch_decode(generated_ids, skip_special_tokens=True)
    return [c.strip() for c in captions]


@torch.no_grad()
def evaluate_on_samples(
    model,
    processor,
    eval_dataset,
    num_samples: int = 10,
    device: str = "cuda",
):
    """Quick qualitative evaluation on a few samples."""
    model.eval()
    results = []

    for i in range(min(num_samples, len(eval_dataset))):
        example = eval_dataset.examples[i]
        image = example["image"].convert("RGB")
        ground_truth = example.get("caption", "N/A")

        caption = generate_captions(
            model, processor, [image], device=device
        )[0]

        results.append({
            "index": i,
            "ground_truth": ground_truth,
            "generated": caption,
        })

        logger.info(f"\n--- Sample {i} ---")
        logger.info(f"  GT:  {ground_truth}")
        logger.info(f"  Gen: {caption}")

    return results