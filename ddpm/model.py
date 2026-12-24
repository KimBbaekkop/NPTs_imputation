from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union, cast
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim
from torch import Tensor
import math

ModuleType = Union[str, Callable[..., nn.Module]]


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, embedding_dim: int, max_period: int = 10000):
        super().__init__()
        if embedding_dim < 2:
            raise ValueError(
                f'embedding_dim >= 2, embedding_dim: {embedding_dim}'
            )

        self.embedding_dim = embedding_dim
        self.max_period = max_period


    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2

        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / half_dim
        )

        arguments = timesteps.float().unsqueeze(1) * frequencies.unsqueeze(0)

        embedding = torch.cat(
            [
                torch.cos(arguments),
                torch.sin(arguments),
            ],
            dim=1,
        )

        if self.embedding_dim % 2 == 1:
            embedding = F.pad(embedding, (0, 1))

        return embedding


# Every reported model was trained with the PyTorch block below (_FallbackBlock,
# nn.MultiheadAttention): timm was not installed in that environment. The optional
# timm Block is therefore disabled, so the architecture does not depend on whether
# timm happens to be installed.
TimmBlock = None


class ScalarTokenEmbedding(nn.Module):

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels=1,
            out_channels=embedding_dim,
            kernel_size=1,
            stride=1,
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.unsqueeze(1)).transpose(1, 2)


class _FallbackMlp(nn.Module):

    def __init__(self, embedding_dim: int, mlp_ratio: float, dropout: float):
        super().__init__()
        hidden_dim = int(embedding_dim * mlp_ratio)
        self.fc1 = nn.Linear(embedding_dim, hidden_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embedding_dim)
        self.drop2 = nn.Dropout(dropout)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class _FallbackBlock(nn.Module):

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=True,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.mlp = _FallbackMlp(embedding_dim, mlp_ratio, dropout)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        attention_output, _ = self.attention(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        x = x + attention_output
        x = x + self.mlp(self.norm2(x))
        return x


def make_transformer_block(
    embedding_dim: int,
    num_heads: int,
    mlp_ratio: float,
    dropout: float,
) -> nn.Module:
    if TimmBlock is not None:
        return TimmBlock(
            dim=embedding_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=True,
            proj_drop=dropout,
            attn_drop=dropout,
            norm_layer=lambda dim: nn.LayerNorm(dim, eps=1e-6),
        )

    return _FallbackBlock(
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        dropout=dropout,
    )


class TransformerDiffusion(nn.Module):
    """
    Transformer-based epsilon predictor for conditional tabular diffusion.

    Each numerical/model-input feature token is composed as:

        value embedding
      + feature embedding
      + timestep embedding
      + missing-mask embedding

    missing_mask convention:
        1 = missing / currently being imputed
        0 = observed conditioning value

    The explicit missing-mask embedding is important because, especially near
    t=0, a noised missing value can be numerically close to a clean observed
    value. The model should not have to infer the conditioning pattern only
    from value magnitude.
    """

    def __init__(
        self,
        in_dim: int,
        embedding_dim: int = 32,
        encoder_depth: int = 4,
        decoder_depth: int = 4,
        num_heads: int = 4,
        decoder_num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim={embedding_dim} must be divisible by num_heads={num_heads}"
            )
        if embedding_dim % decoder_num_heads != 0:
            raise ValueError(
                f"embedding_dim={embedding_dim} must be divisible by "
                f"decoder_num_heads={decoder_num_heads}"
            )

        self.in_dim = in_dim
        self.embedding_dim = embedding_dim
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.num_heads = num_heads
        self.decoder_num_heads = decoder_num_heads
        self.mlp_ratio = mlp_ratio

        # ------------------------------------------------------------------
        # Token conditioning:
        #   value + feature identity + missing-mask state + diffusion time
        # ------------------------------------------------------------------
        self.value_embedding = ScalarTokenEmbedding(embedding_dim)
        self.feature_embedding = nn.Embedding(in_dim, embedding_dim)
        self.missing_mask_embedding = nn.Embedding(2, embedding_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))

        self.time_embedding = SinusoidalTimeEmbedding(embedding_dim)
        self.encoder_time_mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )
        self.decoder_time_mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )

        # ------------------------------------------------------------------
        # Transformer encoder
        # ------------------------------------------------------------------
        self.blocks = nn.ModuleList(
            [
                make_transformer_block(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(encoder_depth)
            ]
        )
        self.norm = nn.LayerNorm(embedding_dim, eps=1e-6)

        # ------------------------------------------------------------------
        # Transformer decoder
        # ------------------------------------------------------------------
        self.decoder_embed = nn.Linear(
            embedding_dim,
            embedding_dim,
            bias=True,
        )
        self.decoder_blocks = nn.ModuleList(
            [
                make_transformer_block(
                    embedding_dim=embedding_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = nn.LayerNorm(embedding_dim, eps=1e-6)

        # Epsilon is unbounded Gaussian noise, so no sigmoid/tanh here.
        self.decoder_pred = nn.Linear(embedding_dim, 1, bias=True)

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.xavier_uniform_(self.value_embedding.proj.weight)
        if self.value_embedding.proj.bias is not None:
            nn.init.constant_(self.value_embedding.proj.bias, 0)

        nn.init.normal_(self.feature_embedding.weight, std=0.02)
        nn.init.normal_(self.missing_mask_embedding.weight, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _validate_inputs(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(
                f"x must have shape (batch_size, feature_count), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.in_dim:
            raise ValueError(
                f"Input feature count {x.shape[1]} != model in_dim {self.in_dim}"
            )
        if timesteps.ndim != 1 or timesteps.shape[0] != x.shape[0]:
            raise ValueError(
                "timesteps must have shape (batch_size,), "
                f"got x={tuple(x.shape)}, timesteps={tuple(timesteps.shape)}"
            )
        if missing_mask.shape != x.shape:
            raise ValueError(
                f"missing_mask shape {tuple(missing_mask.shape)} != x shape {tuple(x.shape)}"
            )

        # Masks may arrive as bool, 0/1 integer, or float from OHE extension.
        mask_ids = (missing_mask > 0.5).long()
        return mask_ids

    def _feature_tokens(
        self,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        feature_ids = torch.arange(self.in_dim, device=device)
        return self.feature_embedding(feature_ids).unsqueeze(0).expand(
            batch_size, -1, -1
        )

    def forward_encoder(
        self,
        x: torch.Tensor,
        mask_ids: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = x.shape[0]

        value_tokens = self.value_embedding(x)
        feature_tokens = self._feature_tokens(batch_size, x.device)
        mask_tokens = self.missing_mask_embedding(mask_ids)

        # Exact conditioning structure requested:
        # value + feature + timestep + missing-mask
        x = (
            value_tokens
            + feature_tokens
            + timestep_embedding.unsqueeze(1)
            + mask_tokens
        )

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        cls_tokens = cls_tokens + timestep_embedding.unsqueeze(1)
        x = torch.cat((cls_tokens, x), dim=1)

        for block in self.blocks:
            x = block(x)

        return self.norm(x)

    def forward_decoder(
        self,
        encoded_tokens: torch.Tensor,
        mask_ids: torch.Tensor,
        timestep_embedding: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = encoded_tokens.shape[0]
        x = self.decoder_embed(encoded_tokens)

        feature_tokens = self._feature_tokens(batch_size, x.device)
        mask_tokens = self.missing_mask_embedding(mask_ids)

        # The CLS token has no feature id and is never "missing", so prepend zeros.
        zeros = torch.zeros(
            batch_size,
            1,
            self.embedding_dim,
            dtype=x.dtype,
            device=x.device,
        )
        decoder_feature_tokens = torch.cat((zeros, feature_tokens.to(x.dtype)), dim=1)
        decoder_mask_tokens = torch.cat((zeros, mask_tokens.to(x.dtype)), dim=1)

        x = (
            x
            + decoder_feature_tokens
            + decoder_mask_tokens
            + timestep_embedding.unsqueeze(1)
        )

        for block in self.decoder_blocks:
            x = block(x)

        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        # Remove CLS token: (B, F, 1) -> (B, F)
        return x[:, 1:, :].squeeze(-1)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        missing_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if missing_mask is None:
            raise ValueError(
                "missing_mask is required. Pass the same 0/1 conditioning mask "
                "used to construct the conditional diffusion input."
            )

        mask_ids = self._validate_inputs(x, timesteps, missing_mask)

        raw_time_embedding = self.time_embedding(timesteps)
        encoder_time_embedding = self.encoder_time_mlp(raw_time_embedding)
        decoder_time_embedding = self.decoder_time_mlp(raw_time_embedding)

        encoded_tokens = self.forward_encoder(
            x,
            mask_ids,
            encoder_time_embedding,
        )
        predicted_noise = self.forward_decoder(
            encoded_tokens,
            mask_ids,
            decoder_time_embedding,
        )
        return predicted_noise
