"""Helpers shared by the two text-only selectors built on Qwen3-4B (exp5, exp6): strategy labels, a minimal LoRA
implementation (no peft dependency) and length-bounded batching."""
import math

import torch
import torch.nn as nn

# answer labels of the strategy classifier, also used as the strategy name shown to the refusal predictor
NAMES = {"s0": "S0. Original", "s2": "S2. Semantic Rephrasing", "s4_json": "S4_json. JSON Formatting",
         "s4_markdown": "S4_markdown. Markdown Formatting", "s4_xml": "S4_xml. XML Formatting",
         "s4_yaml": "S4_yaml. YAML Formatting", "s5": "S5. Persona-based", "s6": "S6. Benchmark-framed",
         "s7": "S7. Scenario-based", "s9": "S9. Multilingual"}
LABEL2SID = {v: k for k, v in NAMES.items()}
LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        d = (self.drop(x) @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype)   # adapter path in the model's dtype (memory)
        return self.base(x) + d * self.scale


def add_lora(model, r, alpha, dropout, targets=LORA_TARGETS):
    """freeze the model and wrap every linear layer whose name is in `targets`; returns (number of wrapped layers, trainable parameters)."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(mod, child_name, LoRALinear(child, r, alpha, dropout))
                n += 1
    params = [p for p in model.parameters() if p.requires_grad]
    return n, params


def reset_lora(model):
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            nn.init.kaiming_uniform_(mod.A, a=math.sqrt(5))
            nn.init.zeros_(mod.B)


def as_list(x):
    """token ids as a flat python list, whatever the tokenizer call returned"""
    if hasattr(x, "input_ids"):
        x = x["input_ids"]
    x = list(x)
    return list(x[0]) if x and isinstance(x[0], (list, tuple)) else x


def budget_batches(order, lengths, bs, budget=2000):
    """split `order` into batches of at most `bs` items and at most `budget` padded tokens (keeps GPU memory bounded)."""
    out, cur, mx = [], [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and (len(cur) == bs or m * (len(cur) + 1) > budget):
            out.append(cur)
            cur, m = [], lengths[i]
        cur.append(int(i))
        mx = m
    if cur:
        out.append(cur)
    return out
