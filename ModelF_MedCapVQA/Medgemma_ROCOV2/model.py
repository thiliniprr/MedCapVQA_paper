"""
Model that takes pre-encoded vision embeddings and generates captions.
Only the language model is loaded and fine-tuned (with LoRA).
No vision encoder needed — saves significant GPU memory.

FIXES:
    - Gemma3 nested config (hidden_size)
    - token_type_ids required by Gemma3
    - dtype mismatch between projector and LM
    - torch_dtype deprecation
"""

import torch
import torch.nn as nn
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)


# ════════════════════════════════════════════════════════════
# Helper: Extract config values from any model
# ════════════════════════════════════════════════════════════

def get_hidden_size(model):
    """
    Extract LM hidden size. Handles:
        - Standard: config.hidden_size
        - Gemma3/MedGemma: config.text_config.hidden_size
        - Fallback: embedding layer inspection
    """
    config = model.config

    if hasattr(config, 'hidden_size') and config.hidden_size is not None:
        return config.hidden_size

    if hasattr(config, 'text_config'):
        tc = config.text_config
        if hasattr(tc, 'hidden_size') and tc.hidden_size is not None:
            return tc.hidden_size

    if hasattr(config, 'd_model') and config.d_model is not None:
        return config.d_model

    try:
        embed = model.get_input_embeddings()
        if embed is not None:
            return embed.weight.shape[1]
    except Exception:
        pass

    for attr in ['hidden_size', 'dim', 'embed_dim', 'model_dim']:
        for sub in [config] + [
            getattr(config, a, None) for a in dir(config)
            if not a.startswith('_')
        ]:
            if sub is not None and hasattr(sub, attr):
                val = getattr(sub, attr)
                if isinstance(val, int) and val > 0:
                    return val

    raise ValueError(
        f"Cannot find hidden_size in {type(config).__name__}"
    )


# ════════════════════════════════════════════════════════════
# Embedding Projector
# ════════════════════════════════════════════════════════════

class EmbeddingProjector(nn.Module):
    """
    Projects vision embeddings into LM embedding space.
    Vision embedding → MLP → Virtual Tokens
    """

    def __init__(self, vision_dim, lm_dim, num_virtual_tokens=8):
        super().__init__()
        self.num_virtual_tokens = num_virtual_tokens
        self.lm_dim = lm_dim

        self.projector = nn.Sequential(
            nn.Linear(vision_dim, lm_dim * 2),
            nn.GELU(),
            nn.LayerNorm(lm_dim * 2),
            nn.Linear(lm_dim * 2, lm_dim * num_virtual_tokens),
            nn.LayerNorm(lm_dim * num_virtual_tokens),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, vision_embedding):
        """
        Args:
            vision_embedding: (batch, vision_dim)
        Returns:
            virtual_tokens: (batch, num_virtual_tokens, lm_dim)
        """
        batch_size = vision_embedding.shape[0]
        projected = self.projector(vision_embedding)
        virtual_tokens = projected.view(
            batch_size, self.num_virtual_tokens, self.lm_dim
        )
        return virtual_tokens


# ════════════════════════════════════════════════════════════
# Main Model
# ════════════════════════════════════════════════════════════

class MedGemmaCaptionGenerator(nn.Module):

    def __init__(self, model_config, vision_dim):
        super().__init__()
        self.config = model_config
        self.vision_dim = vision_dim

        model_name = model_config['model_name']
        print(f"\nLoading language model: {model_name}")

        # ════════════════════════════════════════════════════
        # Determine safe compute dtype based on GPU
        # V100 (compute 7.0): float16 overflows Gemma attention
        #   → must use float32
        # A100+ (compute 8.0+): bfloat16 is safe and fast
        # ════════════════════════════════════════════════════
        if torch.cuda.is_available():
            capability = torch.cuda.get_device_capability()
            compute = capability[0] * 10 + capability[1]

            if compute >= 80:
                # A100, H100 — use bfloat16 (no overflow risk)
                safe_compute_dtype = torch.bfloat16
                safe_torch_dtype = torch.bfloat16
                print(f"  GPU compute {capability[0]}.{capability[1]} "
                      f"→ using bfloat16")
            else:
                # V100, T4 — must use float32 (Gemma overflows fp16)
                safe_compute_dtype = torch.float32
                safe_torch_dtype = torch.float32
                print(f"  GPU compute {capability[0]}.{capability[1]} "
                      f"→ using float32 (Gemma attention overflows fp16)")
        else:
            safe_compute_dtype = torch.float32
            safe_torch_dtype = torch.float32

        # Override config values to prevent NaN
        # (user may have set 'float16' which is unsafe on V100)
        print(f"  Config bnb_4bit_compute_dtype: "
              f"{model_config.get('bnb_4bit_compute_dtype', 'float16')}")
        print(f"  Safe compute dtype: {safe_compute_dtype}")

        # ── 4-bit quantization ──
        if model_config.get('use_qlora', True):
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=model_config.get(
                    'bnb_4bit_quant_type', 'nf4'
                ),
                # FIX: Use safe dtype instead of config value
                bnb_4bit_compute_dtype=safe_compute_dtype,
                bnb_4bit_use_double_quant=model_config.get(
                    'bnb_4bit_use_double_quant', True
                ),
            )
        else:
            bnb_config = None

        # ── Load LM ──
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            # FIX: Use safe dtype instead of hardcoded float16
            torch_dtype=safe_torch_dtype,
            attn_implementation="eager",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Extract hidden size (Gemma3 nested config) ──
        lm_dim = get_hidden_size(self.lm)
        self.lm_dim = lm_dim
        print(f"  LM hidden size: {lm_dim}")
        print(f"  Config type   : {type(self.lm.config).__name__}")

        # ── Check if model needs token_type_ids ──
        self.needs_token_type_ids = self._check_token_type_ids()
        print(f"  Needs token_type_ids: {self.needs_token_type_ids}")

        # ── Prepare for k-bit training ──
        if model_config.get('use_qlora', True):
            self.lm = prepare_model_for_kbit_training(
                self.lm,
                use_gradient_checkpointing=model_config.get(
                    'gradient_checkpointing', True
                ),
            )

        # ── Apply LoRA ──
        lora_config = LoraConfig(
            r=model_config.get('lora_r', 16),
            lora_alpha=model_config.get('lora_alpha', 32),
            lora_dropout=model_config.get('lora_dropout', 0.05),
            target_modules=self._find_target_modules(model_config),
            bias='none',
            task_type=TaskType.CAUSAL_LM,
        )
        self.lm = get_peft_model(self.lm, lora_config)

        # ── Gradient checkpointing ──
        if model_config.get('gradient_checkpointing', True):
            self.lm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={
                    "use_reentrant": False
                }
            )

        # ── Projector ──
        num_virtual = model_config.get('num_virtual_tokens', 8)
        self.num_virtual_tokens = num_virtual
        self.projector = EmbeddingProjector(
            vision_dim=vision_dim,
            lm_dim=lm_dim,
            num_virtual_tokens=num_virtual,
        )

        # Move projector to same device as LM, keep float32 for stability
        device = next(self.lm.parameters()).device
        self.projector = self.projector.to(device).to(torch.float32)

        # Store the safe compute dtype for forward pass
        self.safe_compute_dtype = safe_compute_dtype

        # Determine LM compute dtype (for logging)
        self.lm_dtype = next(
            p.dtype for p in self.lm.parameters()
            if p.requires_grad
        )
        print(f"  LM trainable dtype  : {self.lm_dtype}")
        print(f"  BNB compute dtype   : {safe_compute_dtype}")
        print(f"  Projector dtype     : float32")

        self._print_summary()

    # ═══════════════════════════════════════════════════════
    # Rest of the class stays the same EXCEPT the forward()
    # method — add a NaN guard after LM forward
    # ═══════════════════════════════════════════════════════

    def _check_token_type_ids(self):
        """Check if the model requires token_type_ids."""
        import inspect

        try:
            sig = inspect.signature(self.lm.forward)
            if 'token_type_ids' in sig.parameters:
                return True
        except (ValueError, TypeError):
            pass

        config = self.lm.config
        model_type = getattr(config, 'model_type', '').lower()

        if 'gemma3' in model_type or 'gemma_3' in model_type:
            return True

        if hasattr(config, 'text_config'):
            tc_type = getattr(
                config.text_config, 'model_type', ''
            ).lower()
            if 'gemma3' in tc_type or 'gemma_3' in tc_type:
                return True

        return False

    def _find_target_modules(self, model_config):
        """Find valid LoRA target modules."""
        requested = model_config.get('lora_target_modules', [
            'q_proj', 'k_proj', 'v_proj', 'o_proj',
            'gate_proj', 'up_proj', 'down_proj',
        ])

        model_modules = set()
        for name, _ in self.lm.named_modules():
            parts = name.split('.')
            if parts:
                model_modules.add(parts[-1])

        valid = [m for m in requested if m in model_modules]
        invalid = [m for m in requested if m not in model_modules]

        if invalid:
            print(f"  ⚠ LoRA targets not found: {invalid}")

        if not valid:
            print("  ⚠ Auto-detecting linear layers...")
            for name, module in self.lm.named_modules():
                if isinstance(module, nn.Linear):
                    mod_name = name.split('.')[-1]
                    if mod_name not in ['lm_head']:
                        valid.append(mod_name)
            valid = list(set(valid))[:7]

        print(f"  LoRA targets: {valid}")
        return valid

    def _print_summary(self):
        """Print parameter breakdown."""
        lm_total = sum(p.numel() for p in self.lm.parameters())
        lm_train = sum(
            p.numel() for p in self.lm.parameters()
            if p.requires_grad
        )
        proj_total = sum(
            p.numel() for p in self.projector.parameters()
        )
        proj_train = sum(
            p.numel() for p in self.projector.parameters()
            if p.requires_grad
        )

        total = lm_total + proj_total
        trainable = lm_train + proj_train

        print(f"\n  Parameter Summary:")
        print(f"    LM (LoRA)   : {lm_total:>14,} total | "
              f"{lm_train:>10,} trainable")
        print(f"    Projector   : {proj_total:>14,} total | "
              f"{proj_train:>10,} trainable")
        print(f"    Total       : {total:>14,} total | "
              f"{trainable:>10,} trainable")
        print(f"    Trainable % : {100 * trainable / total:.2f}%")

        if torch.cuda.is_available():
            mem = torch.cuda.memory_allocated() / 1e9
            print(f"    GPU memory  : {mem:.2f} GB")

    def _create_token_type_ids(self, total_seq_len, num_virtual,
                                batch_size, device):
        """
        Create token_type_ids for Gemma3/MedGemma.
        """
        token_type_ids = torch.zeros(
            batch_size, total_seq_len,
            dtype=torch.long, device=device,
        )
        return token_type_ids

    def forward(self, vision_embedding_pooled, labels,
                attention_mask=None, **kwargs):
        """
        Training forward pass.
        """
        device = next(self.lm.parameters()).device

        vision_embedding_pooled = vision_embedding_pooled.to(device)
        labels = labels.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # ── Project vision embeddings (float32 for stability) ──
        virtual_tokens = self.projector(
            vision_embedding_pooled.float()
        )

        # ── Get text embeddings ──
        text_embeds = self.lm.get_input_embeddings()(
            labels.clamp(min=0)
        )

        # ── Cast virtual tokens to match text embeddings dtype ──
        virtual_tokens = virtual_tokens.to(text_embeds.dtype)

        # ── NaN check after projector (debug) ──
        if torch.isnan(virtual_tokens).any():
            print(f"  ⚠ NaN in virtual_tokens after projector!")
            print(f"    Input range: [{vision_embedding_pooled.min():.4f}, "
                  f"{vision_embedding_pooled.max():.4f}]")
            print(f"    Projector output range before cast: "
                  f"[{self.projector(vision_embedding_pooled.float()).min():.4f}, "
                  f"{self.projector(vision_embedding_pooled.float()).max():.4f}]")

        # ── Concatenate: [virtual_tokens; text_embeddings] ──
        inputs_embeds = torch.cat(
            [virtual_tokens, text_embeds], dim=1
        )

        # ── Build attention mask ──
        num_virtual = virtual_tokens.shape[1]
        batch_size = labels.shape[0]
        total_seq_len = inputs_embeds.shape[1]

        virtual_mask = torch.ones(
            batch_size, num_virtual,
            dtype=torch.long, device=device,
        )

        if attention_mask is not None:
            full_attention_mask = torch.cat(
                [virtual_mask, attention_mask], dim=1
            )
        else:
            text_mask = torch.ones(
                batch_size, labels.shape[1],
                dtype=torch.long, device=device,
            )
            full_attention_mask = torch.cat(
                [virtual_mask, text_mask], dim=1
            )

        # ── Build labels: -100 for virtual positions ──
        virtual_labels = torch.full(
            (batch_size, num_virtual), -100,
            dtype=torch.long, device=device,
        )
        full_labels = torch.cat(
            [virtual_labels, labels], dim=1
        )

        # ── Forward kwargs ──
        forward_kwargs = {
            'inputs_embeds': inputs_embeds,
            'attention_mask': full_attention_mask,
            'labels': full_labels,
        }

        if self.needs_token_type_ids:
            token_type_ids = self._create_token_type_ids(
                total_seq_len=total_seq_len,
                num_virtual=num_virtual,
                batch_size=batch_size,
                device=device,
            )
            forward_kwargs['token_type_ids'] = token_type_ids

        # ── Forward through LM ──
        outputs = self.lm(**forward_kwargs)

        return outputs

    @torch.no_grad()
    def generate(self, vision_embedding_pooled,
                 max_new_tokens=128, **gen_kwargs):
        """Generate captions from vision embeddings."""
        self.lm.eval()
        device = next(self.lm.parameters()).device
        vision_embedding_pooled = vision_embedding_pooled.to(device)

        virtual_tokens = self.projector(
            vision_embedding_pooled.float()
        )

        batch_size = virtual_tokens.shape[0]

        bos_id = (
            self.tokenizer.bos_token_id
            or self.tokenizer.pad_token_id
        )
        bos_tokens = torch.full(
            (batch_size, 1), bos_id,
            dtype=torch.long, device=device,
        )
        bos_embeds = self.lm.get_input_embeddings()(bos_tokens)

        virtual_tokens = virtual_tokens.to(bos_embeds.dtype)

        inputs_embeds = torch.cat(
            [virtual_tokens, bos_embeds], dim=1
        )

        total_seq_len = inputs_embeds.shape[1]

        attention_mask = torch.ones(
            batch_size, total_seq_len,
            dtype=torch.long, device=device,
        )

        defaults = {
            'max_new_tokens': max_new_tokens,
            'num_beams': self.config.get('num_beams', 3),
            'no_repeat_ngram_size': self.config.get(
                'no_repeat_ngram_size', 3
            ),
            'repetition_penalty': self.config.get(
                'repetition_penalty', 1.2
            ),
            'early_stopping': True,
        }
        defaults.update(gen_kwargs)

        generate_kwargs = {
            'inputs_embeds': inputs_embeds,
            'attention_mask': attention_mask,
            **defaults,
        }

        if self.needs_token_type_ids:
            token_type_ids = self._create_token_type_ids(
                total_seq_len=total_seq_len,
                num_virtual=self.num_virtual_tokens,
                batch_size=batch_size,
                device=device,
            )
            generate_kwargs['token_type_ids'] = token_type_ids

        generated = self.lm.generate(**generate_kwargs)

        captions = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )

        return [c.strip() for c in captions]

    def save(self, save_path):
        """Save LoRA adapter + projector."""
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)

        self.lm.save_pretrained(save_path / 'lm_adapter')
        self.tokenizer.save_pretrained(save_path / 'lm_adapter')

        torch.save(
            self.projector.state_dict(),
            save_path / 'projector.pt',
        )

        import json
        with open(save_path / 'model_config.json', 'w') as f:
            json.dump({
                'vision_dim': self.vision_dim,
                'lm_dim': self.lm_dim,
                'num_virtual_tokens': self.config.get(
                    'num_virtual_tokens', 8
                ),
                'model_name': self.config['model_name'],
                'needs_token_type_ids': self.needs_token_type_ids,
            }, f, indent=2)

        print(f"  Model saved to: {save_path}")

    def load(self, load_path):
        """Load LoRA adapter + projector."""
        load_path = Path(load_path)

        from peft import PeftModel
        self.lm = PeftModel.from_pretrained(
            self.lm, str(load_path / 'lm_adapter')
        )

        self.projector.load_state_dict(
            torch.load(
                load_path / 'projector.pt',
                map_location='cpu',
                weights_only=False,
            )
        )

        print(f"  Model loaded from: {load_path}")