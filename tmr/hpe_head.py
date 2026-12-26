"""Direct 22-joint HPE head built on frozen RT-Mesh features and parameters."""
import torch
import torch.nn as nn

PARAM_DIM = 79


class JointHead(nn.Module):
    def __init__(self, feature_dim: int = 1024, param_dim: int = PARAM_DIM,
                 hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.feat_norm = nn.LayerNorm(feature_dim)
        self.feat = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.param = nn.Sequential(
            nn.Linear(param_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + 128, 256),
            nn.GELU(),
            nn.Linear(256, 66),
        )
        self.register_buffer("param_mean", torch.zeros(param_dim))
        self.register_buffer("param_std", torch.ones(param_dim))

    def forward(self, features, params):
        p_norm = (params - self.param_mean.view(1, -1)) / self.param_std.view(1, -1)
        x = torch.cat([self.feat(self.feat_norm(features)), self.param(p_norm)], dim=1)
        return self.head(x).view(-1, 22, 3)
