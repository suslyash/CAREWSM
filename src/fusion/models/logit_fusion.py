"""Fusion over precomputed unimodal logits, without loading model checkpoints."""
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
