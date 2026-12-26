"""Lightweight temporal motion refiner operating on frozen RT-Mesh output."""
import torch
import torch.nn as nn


PARAM_DIM = 79  # 10 betas + 63 pose_body + 3 root_orient + 3 trans


class TemporalMotionRefiner(nn.Module):
    def __init__(
        self,
        feature_dim: int = 1024,
        param_dim: int = PARAM_DIM,
        window: int = 8,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window = window
        self.param_dim = param_dim

        self.feat_norm = nn.LayerNorm(feature_dim)
        self.feat_proj = nn.Sequential(
            nn.Linear(feature_dim, d_model),
            nn.GELU(),
        )
        self.param_proj = nn.Sequential(
            nn.Linear(param_dim, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos_embed, mean=0.0, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, param_dim)
        # Start from an identity refinement: refined = base + 0.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Filled from training data before optimization.
        self.register_buffer("param_mean", torch.zeros(param_dim))
        self.register_buffer("param_std", torch.ones(param_dim))

    def forward(self, features, params):
        """features: (B,L,1024), params: (B,L,79) -> refined (B,79), delta (B,79)."""
        L = params.shape[1]
        if L > self.window:
            features = features[:, -self.window:]
            params = params[:, -self.window:]
            L = self.window
        p_norm = (params - self.param_mean.view(1, 1, -1)) / self.param_std.view(1, 1, -1)
        tokens = (
            self.feat_proj(self.feat_norm(features))
            + self.param_proj(p_norm)
            + self.pos_embed[:, :L]
        )
        encoded = self.encoder(tokens)
        delta = self.head(self.head_norm(encoded[:, -1]))
        refined = params[:, -1] + delta
        return refined, delta
