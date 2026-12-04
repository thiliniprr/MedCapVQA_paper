import torch
import torch.nn as nn
from transformers import Qwen2VLForConditionalGeneration, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


class MedVQAVLM(nn.Module):
    """Qwen2-VL-2B with QLoRA - V100 compatible."""

    def __init__(self, model_config):
        super(MedVQAVLM, self).__init__()
        self.config = model_config
        self.n_classes = model_config['n_classes']

        # V100-compatible: fp16 only
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        print("Loading Qwen2-VL-2B (V100 mode)...")
        self.vlm = Qwen2VLForConditionalGeneration.from_pretrained(
            model_config['vlm_model_name'],
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.float16,
        )

        # QLoRA setup
        self.vlm = prepare_model_for_kbit_training(
            self.vlm, use_gradient_checkpointing=True
        )

        lora_config = LoraConfig(
            r=model_config['lora_r'],
            lora_alpha=model_config['lora_alpha'],
            lora_dropout=model_config['lora_dropout'],
            target_modules=model_config['lora_target_modules'],
            bias="none",
            task_type="CAUSAL_LM",
        )

        self.vlm = get_peft_model(self.vlm, lora_config)
        self.vlm.print_trainable_parameters()

        for name, param in self.vlm.named_parameters():
            if 'lm_head' in name:
                param.requires_grad = False

        self.vlm_device = next(self.vlm.parameters()).device

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(
                model_config['hidden_size'],
                model_config['n_dense1_units']
            ),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                model_config['n_dense1_units'],
                model_config['n_dense2_units']
            ),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                model_config['n_dense2_units'],
                model_config['n_classes']
            )
        ).to(self.vlm_device)

        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask, pixel_values,
                image_grid_thw=None, **kwargs):

        model_kwargs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'pixel_values': pixel_values,
            'output_hidden_states': True,
            'return_dict': True,
            'use_cache': False,
        }
        if image_grid_thw is not None:
            model_kwargs['image_grid_thw'] = image_grid_thw

        outputs = self.vlm(**model_kwargs)
        hidden_states = outputs.hidden_states[-1]

        device = hidden_states.device
        attention_mask = attention_mask.to(device)

        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = (
            (hidden_states * mask).sum(1) /
            mask.sum(1).clamp(min=1e-9)
        )

        logits = self.classifier(pooled.to(self.vlm_device).float())

        if self.n_classes == 1:
            logits = self.sigmoid(logits)

        return logits

    def extract_features(self, input_ids, attention_mask, pixel_values,
                         image_grid_thw=None):
        """Extract pooled hidden states without classifier."""
        model_kwargs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'pixel_values': pixel_values,
            'output_hidden_states': True,
            'return_dict': True,
            'use_cache': False,
        }
        if image_grid_thw is not None:
            model_kwargs['image_grid_thw'] = image_grid_thw

        outputs = self.vlm(**model_kwargs)
        hidden_states = outputs.hidden_states[-1]

        device = hidden_states.device
        attention_mask = attention_mask.to(device)

        mask = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
        pooled = (
            (hidden_states * mask).sum(1) /
            mask.sum(1).clamp(min=1e-9)
        )

        return pooled.float().cpu()


class FastClassifier(nn.Module):
    """Lightweight classifier for cached features."""

    def __init__(self, model_config):
        super().__init__()
        self.n_classes = model_config['n_classes']

        self.classifier = nn.Sequential(
            nn.Linear(
                model_config['hidden_size'],
                model_config['n_dense1_units']
            ),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                model_config['n_dense1_units'],
                model_config['n_dense2_units']
            ),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(
                model_config['n_dense2_units'],
                model_config['n_classes']
            )
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        logits = self.classifier(x)
        if self.n_classes == 1:
            logits = self.sigmoid(logits)
        return logits


class BinaryCrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.BCELoss()

    def forward(self, prediction, target):
        return self.loss(
            prediction.reshape(-1),
            target.reshape(-1).float()
        )


class CrossEntropyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.CrossEntropyLoss()

    def forward(self, prediction, target):
        return self.loss(prediction, target.long())