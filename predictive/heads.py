"""Reference-conditioned prediction in the frozen vision tower's merged space."""
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

from .data import GRID, SIZE

Y, X = np.indices((GRID, GRID))
GROUP = (Y//2 % 2)*2 + X//2 % 2
COVER = np.arange(4)[:, None, None] == GROUP


def views(image):
    # Mask before the ViT, including its global attention. No clean query in context.
    mask = COVER.repeat(SIZE//GRID, 1).repeat(SIZE//GRID, 2)
    return [Image.fromarray(a) for a in np.where(mask[..., None], 127, np.asarray(image)).astype('uint8')]


class Normality(nn.Module):
    def __init__(self, dim=3584, hidden=512, layers=4, topk=16, direct=False, spatial=False):
        super().__init__()
        self.topk = topk
        self.register_buffer('cover', torch.tensor(COVER.reshape(4, -1)))
        self.position = nn.Parameter(torch.randn(GRID**2, hidden)*.02)
        # R4 only. Encode rows and columns independently at periods 32,16,8,4.
        spatial_code = None
        if spatial:
            assert hidden % 16 == 0
            xy = torch.tensor(np.stack((Y,X),-1).reshape(-1,2,1),dtype=torch.float32)
            phase = xy * (torch.pi/GRID) * torch.tensor([1.,2.,4.,8.])
            code = torch.cat([phase.sin(),phase.cos()],-1).flatten(1)
            spatial_code = .5*code.repeat(1,hidden//16)
        self.register_buffer('spatial', spatial_code)
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden))
        self.blocks = nn.ModuleList([
            nn.TransformerDecoderLayer(hidden, 8, 4*hidden, dropout=0.,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.predict = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, dim))
        self.residual = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.loc = nn.Linear(hidden, 1)
        self.evidence = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, dim), nn.LayerNorm(dim))

        # Initialize the shared heads identically across ablations.
        self.direct = direct
        if direct:
            del self.project, self.blocks, self.predict

    def forward(self, obs, masked, ref):
        pred = ref.float() if self.direct else self.normal(masked, ref)
        delta = F.layer_norm(obs.float(), (obs.size(-1),)) - F.layer_norm(pred, (obs.size(-1),))
        return self.readout(pred, delta)

    def normal(self, masked, ref):
        # masked is B x 4 x 256 x D. Each view attends only to itself and the reference.
        x = self.project(masked.flatten(0, 1)) + self.position
        memory = (self.project(ref) + self.position).repeat_interleave(4, 0)
        for block in self.blocks:
            x = block(x, memory)
        b = len(masked)
        selected = (x.reshape(b, 4, GRID**2, -1) * self.cover[None, :, :, None]).sum(1)
        return self.predict(selected).float()

    def readout(self, pred, delta):
        h = self.residual(delta)
        logits = self.loc(h).squeeze(-1).float()
        idx = logits.topk(self.topk, dim=1).indices
        position = self.position if self.spatial is None else self.position + self.spatial
        local = (h + position).gather(1, idx[..., None].expand(-1, -1, h.size(-1)))
        tokens = self.evidence(torch.cat((local, h.mean(1, keepdim=True)), 1))
        return pred, h, logits, tokens


def localization(logits, labels):
    ce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
    focal = ((1 - (-ce).exp()).square() * ce).mean()
    p = logits.sigmoid()
    dice = (2*(p*labels).sum(-1)+1) / (p.sum(-1)+labels.sum(-1)+1)
    return focal + 1 - dice.mean()


def synthetic_losses(obs, pred, h, logits, mask):
    # Samples ordered clean1, defect1, clean2, defect2. Target is always the paired clean teacher.
    teacher = obs[::2].float().repeat_interleave(2, 0)
    err = 1 - F.cosine_similarity(pred, teacher, dim=-1)
    weights = 1 + 4*mask
    prediction = (err*weights).sum(-1).mean()/weights.sum()
    pooled = (h.float()*mask[None, :, None]).sum(1)/mask.sum().clamp_min(1)
    same = F.cosine_similarity(pooled[1], pooled[3], dim=0)
    other = F.cosine_similarity(pooled[::2], pooled[1::2], dim=-1)
    inv = 1 - same + F.relu(other - .2).mean()
    labels = torch.stack([mask*0, mask]*2)
    return dict(pred=prediction, inv=inv, loc=localization(logits, labels))


def exchange_loss(full, swapped):
    """Normal should score lower and anomalous higher with their own evidence."""
    improvement = (full-swapped)*full.new_tensor([-1., 1.])
    return F.relu(1.-improvement).mean()
