"""Fusion architectures over precomputed unimodal logits."""
from typing import Any
import torch
from torch import nn
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
class LogitFusion(nn.Module):
    def __init__(self, modalities, hidden_dim=16):
        super().__init__(); self.modalities=tuple(modalities)
        self.weights=nn.Parameter(torch.zeros(2,len(modalities)))
        self.bias=nn.Parameter(torch.zeros(2))
        self.residual=nn.ModuleList([nn.Sequential(nn.Linear(2*len(modalities),hidden_dim),nn.GELU(),nn.Linear(hidden_dim,1)) for _ in range(2)])
        with torch.no_grad(): self.weights[:,0]=1.0
        for head in self.residual: nn.init.zeros_(head[-1].weight); nn.init.zeros_(head[-1].bias)
    def forward(self,batch):
        values=torch.stack([batch.inputs[f'{m}_logits'][:,0].float() for m in self.modalities],1)
        base=values[:,0,:]; logits=base* self.weights[:,0].unsqueeze(0)
        for i,m in enumerate(self.modalities[1:],1): logits=logits+values[:,i,:]*self.weights[:,i].unsqueeze(0)
        flat=values.flatten(1); delta=torch.cat([h(flat) for h in self.residual],1); return ModelOutput(preds=logits+self.bias+delta,aux={'base_logits':base,'delta':delta})
@MODELS.register('carewsm_logit_fusion')
def carewsm_logit_fusion(context:Any|None=None,**params): del context; return LogitFusion(**params)


class LogitCrossModalAttention(nn.Module):
    """AV-012 M2 block with frozen unimodal logits as its only inputs.

    The architecture keeps the M2 mechanism: one token per modality, projected
    to a common space, followed by task-specific cross-modal multi-head
    attention and a residual correction to the audio logit anchor. No encoder
    checkpoint is loaded.
    """

    def __init__(self, modalities, hidden_dim=64, heads=4):
        super().__init__()
        self.modalities = tuple(modalities)
        self.projections = nn.ModuleDict(
            {name: nn.Sequential(nn.LayerNorm(2), nn.Linear(2, hidden_dim), nn.GELU())
             for name in self.modalities}
        )
        self.attention = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
        self.queries = nn.Parameter(torch.zeros(2, 1, hidden_dim))
        self.norm = nn.LayerNorm(hidden_dim)
        self.delta_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(2)])
        for head in self.delta_heads + self.gates:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, batch):
        values = {
            name: batch.inputs[f"{name}_logits"][:, 0].float()
            for name in self.modalities
        }
        tokens = torch.stack(
            [self.projections[name](values[name]) for name in self.modalities], dim=1
        )
        base_logits = values["audio"]
        deltas = []
        for task, query in enumerate(self.queries):
            expanded = query.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            attended, _ = self.attention(expanded, tokens, tokens)
            context = self.norm(attended[:, 0])
            delta = self.delta_heads[task](context)
            delta = delta * torch.sigmoid(self.gates[task](context))
            deltas.append(delta)
        correction = torch.cat(deltas, dim=1)
        return ModelOutput(
            preds=base_logits + correction,
            aux={"base_logits": base_logits, "delta": correction},
        )


@MODELS.register('carewsm_logit_cross_attention')
def carewsm_logit_cross_attention(context: Any | None = None, **params: Any):
    del context
    return LogitCrossModalAttention(**params)
