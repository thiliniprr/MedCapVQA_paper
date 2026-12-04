# inference.py — Generate captions for new images

import os  # ── FIX: was missing, used in os.path.exists() at bottom
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, BitsAndBytesConfig
from model import MedGemmaCaptionGenerator, EmbeddingProjector
from pathlib import Path
import json


def load_trained_model(checkpoint_dir, model_config):
    """Load the trained projector + LoRA adapter."""
    checkpoint_dir = Path(checkpoint_dir)

    # Load saved config
    with open(checkpoint_dir / 'model_config.json') as f:
        saved_config = json.load(f)

    vision_dim = saved_config['vision_dim']

    # Create model (loads base LM + LoRA)
    model = MedGemmaCaptionGenerator(model_config, vision_dim)

    # Load LoRA adapter
    from peft import PeftModel
    model.lm = PeftModel.from_pretrained(
        model.lm,
        str(checkpoint_dir / 'lm_adapter')
    )

    # Load projector weights
    model.projector.load_state_dict(
        torch.load(checkpoint_dir / 'projector.pt',
                    map_location='cpu')
    )

    model.eval()
    print("Model loaded successfully!")
    return model


def encode_single_image(image, vision_model, processor, device='cuda:0'):
    """
    Encode a single new image using the vision encoder.
    Same process as encode_images.py but for one image.
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe this image."}
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=text, images=[image], return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = vision_model(
            **inputs, output_hidden_states=True, return_dict=True
        )

    hidden = outputs.hidden_states[-1]
    # Pool image tokens
    pooled = hidden[:, :257, :].mean(dim=1)  # (1, hidden_dim)

    return pooled


def generate_caption(image_path, vision_model, processor,
                     caption_model, device='cuda:0'):
    """Full pipeline: image → embedding → caption."""

    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image = image.resize((224, 224), Image.LANCZOS)

    # Encode image
    embedding = encode_single_image(
        image, vision_model, processor, device
    )

    # Generate caption
    caption = caption_model.generate(
        embedding, max_new_tokens=128
    )

    return caption[0]


# ════════════════════════════════════════════════════════════
# Main inference script
# ════════════════════════════════════════════════════════════

if __name__ == '__main__':
    from config import model_config

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # ── Step 1: Load vision encoder (for encoding new images) ──
    print("Loading vision encoder...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    vision_model = AutoModel.from_pretrained(
        model_config['model_name'],
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    vision_model.eval()

    processor = AutoProcessor.from_pretrained(
        model_config['model_name'],
        trust_remote_code=True
    )

    # ── Step 2: Load trained caption model ──
    print("Loading trained caption model...")

    caption_model = load_trained_model(
        checkpoint_dir='./outputs_medgemma_finetuned/best_model',
        model_config=model_config
    )

    # ── Step 3: Generate captions ──
    test_images = [
        'test_images/xray_001.jpg',
        'test_images/ct_scan_002.png',
        'test_images/mri_003.jpg',
    ]

    print("\nGenerating captions:")
    print("=" * 60)

    for img_path in test_images:
        if not os.path.exists(img_path):
            print(f"  ⚠ Image not found: {img_path}")
            continue

        caption = generate_caption(
            img_path, vision_model, processor,
            caption_model, device
        )

        print(f"\n  Image   : {img_path}")
        print(f"  Caption : {caption}")

    print("\n" + "=" * 60)