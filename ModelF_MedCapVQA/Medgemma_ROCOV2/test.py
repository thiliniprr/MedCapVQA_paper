# save as debug_model2.py
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    AutoImageProcessor,
    BitsAndBytesConfig,
)
from PIL import Image

model_name = 'google/medgemma-4b-it'
device = 'cuda:0'

processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForImageTextToText.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

dummy_img = Image.new('RGB', (224, 224), (128, 128, 128))

# ── Method A: Use image_processor directly (bypass text requirement) ──
print("=" * 60)
print("Method A: image_processor directly")
print("=" * 60)
try:
    if hasattr(processor, 'image_processor'):
        img_proc = processor.image_processor
        print(f"  Image processor type: {type(img_proc).__name__}")
        img_inputs = img_proc(images=[dummy_img], return_tensors='pt')
        print(f"  Keys: {list(img_inputs.keys())}")
        for k, v in img_inputs.items():
            if hasattr(v, 'shape'):
                print(f"  {k}: {v.shape} {v.dtype}")
        
        pixel_values = img_inputs['pixel_values'].to(device)
        
        vision_tower = model.model.vision_tower
        with torch.no_grad():
            out = vision_tower(pixel_values)
        
        print(f"\n  Vision tower output type: {type(out).__name__}")
        if hasattr(out, 'pooler_output'):
            po = out.pooler_output
            print(f"  pooler_output: {po.shape if po is not None else None}")
        if hasattr(out, 'last_hidden_state'):
            lhs = out.last_hidden_state
            print(f"  last_hidden_state: {lhs.shape if lhs is not None else None}")
            if lhs is not None:
                print(f"  last_hidden_state range: [{lhs.min():.4f}, {lhs.max():.4f}]")
                print(f"  NaN: {torch.isnan(lhs).any()}")
                # Mean pool
                pooled = lhs.mean(dim=1)
                print(f"  Mean pooled: {pooled.shape}")
                print(f"  Pooled range: [{pooled.min():.4f}, {pooled.max():.4f}]")
        if isinstance(out, tuple):
            for i, o in enumerate(out):
                if o is not None and hasattr(o, 'shape'):
                    print(f"  tuple[{i}]: {o.shape}")
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()

# ── Method B: Use SiglipImageProcessor directly ──
print(f"\n{'=' * 60}")
print("Method B: SiglipImageProcessor")
print("=" * 60)
try:
    from transformers import SiglipImageProcessor
    siglip_proc = SiglipImageProcessor.from_pretrained(model_name)
    img_inputs = siglip_proc(images=[dummy_img], return_tensors='pt')
    print(f"  Keys: {list(img_inputs.keys())}")
    for k, v in img_inputs.items():
        if hasattr(v, 'shape'):
            print(f"  {k}: {v.shape} {v.dtype}")
    
    pixel_values = img_inputs['pixel_values'].to(device)
    vision_tower = model.model.vision_tower
    with torch.no_grad():
        out = vision_tower(pixel_values)
    
    print(f"  Output type: {type(out).__name__}")
    if hasattr(out, 'last_hidden_state') and out.last_hidden_state is not None:
        print(f"  last_hidden_state: {out.last_hidden_state.shape}")
        print(f"  NaN: {torch.isnan(out.last_hidden_state).any()}")
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()

# ── Method C: processor with proper image token in text ──
print(f"\n{'=' * 60}")
print("Method C: processor with <image> token")
print("=" * 60)
try:
    # Find image token
    for token in ['<image>', '<img>', '[IMG]', '<|image|>']:
        if token in processor.tokenizer.get_vocab():
            print(f"  Image token found: {token}")
            break
    else:
        token = '<image>'
        print(f"  Trying default: {token}")
    
    inputs = processor(
        text=[f"{token}\nDescribe this image"],
        images=[dummy_img],
        return_tensors='pt',
    )
    print(f"  Keys: {list(inputs.keys())}")
    for k, v in inputs.items():
        if hasattr(v, 'shape'):
            print(f"  {k}: {v.shape} {v.dtype}")
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()

# ── Method D: get_image_features ──
print(f"\n{'=' * 60}")
print("Method D: model.get_image_features")
print("=" * 60)
try:
    if hasattr(processor, 'image_processor'):
        img_inputs = processor.image_processor(
            images=[dummy_img], return_tensors='pt'
        )
        pixel_values = img_inputs['pixel_values'].to(device)
    
    if hasattr(model, 'get_image_features'):
        with torch.no_grad():
            features = model.get_image_features(pixel_values)
        if features is not None:
            print(f"  Shape: {features.shape}")
            print(f"  Range: [{features.min():.4f}, {features.max():.4f}]")
            print(f"  NaN: {torch.isnan(features).any()}")
        else:
            print(f"  Returned None")
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()

# ── Method E: mm_projector on vision output ──
print(f"\n{'=' * 60}")
print("Method E: vision_tower → multi_modal_projector")
print("=" * 60)
try:
    if hasattr(processor, 'image_processor'):
        img_inputs = processor.image_processor(
            images=[dummy_img], return_tensors='pt'
        )
        pixel_values = img_inputs['pixel_values'].to(device)
    
    vision_tower = model.model.vision_tower
    mm_proj = model.model.multi_modal_projector
    
    print(f"  Vision tower: {type(vision_tower).__name__}")
    print(f"  MM projector: {type(mm_proj).__name__}")
    
    with torch.no_grad():
        vis_out = vision_tower(pixel_values)
        
        if hasattr(vis_out, 'last_hidden_state') and vis_out.last_hidden_state is not None:
            hidden = vis_out.last_hidden_state
        elif isinstance(vis_out, tuple):
            hidden = vis_out[0]
        else:
            hidden = vis_out
        
        print(f"  Vision hidden: {hidden.shape}")
        
        projected = mm_proj(hidden)
        print(f"  Projected: {projected.shape}")
        print(f"  Range: [{projected.min():.4f}, {projected.max():.4f}]")
        print(f"  NaN: {torch.isnan(projected).any()}")
        
        # Mean pool to get single vector
        pooled = projected.mean(dim=1)
        print(f"  Pooled: {pooled.shape}")
        print(f"  Pooled range: [{pooled.min():.4f}, {pooled.max():.4f}]")
        
except Exception as e:
    print(f"  Error: {e}")
    import traceback
    traceback.print_exc()

print(f"\n{'=' * 60}")
print("DONE")
print("=" * 60)