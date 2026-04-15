import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

try:
    from timm.models.vision_transformer import Attention as TimmAttention
    from timm.models.vision_transformer import Mlp as TimmMlp
except ImportError:
    class TimmAttention(nn.Module):
        def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = True,
            **kwargs,
        ):
            super().__init__()
            self.attn = nn.MultiheadAttention(
                dim,
                num_heads,
                batch_first=True,
                bias=qkv_bias,
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.attn(x, x, x, need_weights=False)
            return out

    class TimmMlp(nn.Module):
        def __init__(
            self,
            in_features: int,
            hidden_features: int,
            act_layer=nn.GELU,
            drop: float = 0.0,
            **kwargs,
        ):
            super().__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.act = act_layer()
            self.drop1 = nn.Dropout(drop)
            self.fc2 = nn.Linear(hidden_features, in_features)
            self.drop2 = nn.Dropout(drop)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop1(x)
            x = self.fc2(x)
            x = self.drop2(x)
            return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PositionGetter:
    def __init__(self):
        self.position_cache: dict[tuple[int, int], torch.Tensor] = {}

    def __call__(
        self,
        batch_size: int,
        height: int,
        width: int,
        device: torch.device,
    ) -> torch.Tensor:
        cache_key = (height, width)
        if cache_key not in self.position_cache:
            y_coords = torch.arange(height, device=device)
            x_coords = torch.arange(width, device=device)
            positions = torch.cartesian_prod(y_coords, x_coords)
            self.position_cache[cache_key] = positions

        cached_positions = self.position_cache[cache_key]
        return cached_positions.view(1, height * width, 2).expand(batch_size, -1, -1)


class RotaryPositionEmbedding2D(nn.Module):
    def __init__(self, frequency: float = 100.0, scaling_factor: float = 1.0):
        super().__init__()
        self.base_frequency = float(frequency)
        self.scaling_factor = float(scaling_factor)
        self.frequency_cache: dict[tuple[int, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def _compute_frequency_components(
        self,
        dim: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = (dim, seq_len, device, dtype)
        if cache_key not in self.frequency_cache:
            exponents = torch.arange(0, dim, 2, device=device).float() / max(dim, 1)
            inv_freq = 1.0 / ((self.base_frequency * self.scaling_factor) ** exponents)
            positions = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            angles = torch.einsum("i,j->ij", positions, inv_freq)
            angles = angles.to(dtype)
            angles = torch.cat((angles, angles), dim=-1)
            self.frequency_cache[cache_key] = (angles.cos(), angles.sin())
        return self.frequency_cache[cache_key]

    @staticmethod
    def _rotate_features(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((-x2, x1), dim=-1)

    def _apply_1d_rope(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        cos_comp: torch.Tensor,
        sin_comp: torch.Tensor,
    ) -> torch.Tensor:
        cos = F.embedding(positions, cos_comp)[:, None, :, :]
        sin = F.embedding(positions, sin_comp)[:, None, :, :]
        return (tokens * cos) + (self._rotate_features(tokens) * sin)

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        assert tokens.size(-1) % 2 == 0, "Feature dimension must be even for 2D RoPE."
        assert positions.ndim == 3 and positions.shape[-1] == 2

        feature_dim = tokens.size(-1) // 2
        max_position = int(positions.max()) + 1
        cos_comp, sin_comp = self._compute_frequency_components(
            feature_dim,
            max_position,
            tokens.device,
            tokens.dtype,
        )

        vertical_features, horizontal_features = tokens.chunk(2, dim=-1)
        vertical_features = self._apply_1d_rope(
            vertical_features,
            positions[..., 0],
            cos_comp,
            sin_comp,
        )
        horizontal_features = self._apply_1d_rope(
            horizontal_features,
            positions[..., 1],
            cos_comp,
            sin_comp,
        )
        return torch.cat((vertical_features, horizontal_features), dim=-1)


class PPDAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        rope: RotaryPositionEmbedding2D | None = None,
        fused_attn: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by num_heads={num_heads}."
            )
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = bool(fused_attn)
        self.rope = rope

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_size,
            num_tokens,
            3,
            self.num_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.rope is not None and pos is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(batch_size, num_tokens, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class PatchEmbed2D(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int = 1):
        super().__init__()
        self.patch_size = int(patch_size)
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        x = self.proj(x)
        grid_hw = (x.shape[-2], x.shape[-1])
        x = x.flatten(2).transpose(1, 2)
        return x, grid_hw


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(
        t: torch.Tensor,
        dim: int,
        max_period: int = 10000,
    ) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / max(half, 1)
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])],
                dim=-1,
            )
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        use_xformers_attention: bool = False,
        qk_norm: bool = False,
        rope: RotaryPositionEmbedding2D | None = None,
        fused_attn: bool = True,
        **block_kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn_accepts_pos = rope is not None or qk_norm
        if self.attn_accepts_pos:
            self.attn = PPDAttention(
                hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                qk_norm=qk_norm,
                rope=rope,
                fused_attn=fused_attn,
                **block_kwargs,
            )
        elif use_xformers_attention:
            try:
                from ray_diffusion.model.memory_efficient_attention import MEAttention

                attn_cls = MEAttention
            except ImportError:
                attn_cls = TimmAttention
            self.attn = attn_cls(
                hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                **block_kwargs,
            )
        else:
            self.attn = TimmAttention(
                hidden_size,
                num_heads=num_heads,
                qkv_bias=True,
                **block_kwargs,
            )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)

        def approx_gelu():
            return nn.GELU(approximate="tanh")

        self.mlp = TimmMlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaLN_modulation(c).chunk(6, dim=1)
        attn_input = modulate(self.norm1(x), shift_msa, scale_msa)
        if self.attn_accepts_pos:
            x = x + gate_msa.unsqueeze(1) * self.attn(attn_input, pos=pos)
        else:
            x = x + gate_msa.unsqueeze(1) * self.attn(attn_input)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size,
            self.patch_size * self.patch_size * self.out_channels,
            bias=True,
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


def build_2d_sincos_position_embedding(
    grid_h: int,
    grid_w: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError(f"Expected positional embedding dim divisible by 4, got {dim}")

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, device=device, dtype=torch.float32),
        torch.arange(grid_w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    omega = torch.arange(dim // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / max(dim // 4, 1)))

    out_y = grid_y.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = grid_x.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat(
        [torch.sin(out_x), torch.cos(out_x), torch.sin(out_y), torch.cos(out_y)],
        dim=1,
    )
    return pos.unsqueeze(0).to(dtype=dtype)


class SpatialDiT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_size: int = 384,
        depth: int = 8,
        num_heads: int = 8,
        patch_size: int = 1,
        mlp_ratio: float = 4.0,
        gradient_checkpointing: bool = False,
        use_xformers_attention: bool = False,
        qk_norm: bool = False,
        rope_frequency: float = 0.0,
        fused_attn: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_size = int(hidden_size)
        self.depth = int(depth)
        self.patch_size = int(patch_size)
        self.gradient_checkpointing = gradient_checkpointing
        self.rope = (
            RotaryPositionEmbedding2D(frequency=rope_frequency)
            if float(rope_frequency) > 0
            else None
        )
        self.position_getter = PositionGetter() if self.rope is not None else None

        self.x_embedder = PatchEmbed2D(
            in_channels=self.in_channels,
            embed_dim=self.hidden_size,
            patch_size=self.patch_size,
        )
        self.blocks = nn.ModuleList(
            [
                DiTBlock(
                    hidden_size=self.hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    use_xformers_attention=use_xformers_attention,
                    qk_norm=qk_norm,
                    rope=self.rope,
                    fused_attn=fused_attn,
                )
                for _ in range(self.depth)
            ]
        )
        self.final_layer = FinalLayer(
            hidden_size=self.hidden_size,
            patch_size=self.patch_size,
            out_channels=self.out_channels,
        )
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def _pad_input(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = x.shape[-2:]
        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        return x, (pad_h, pad_w)

    def _unpatchify(
        self,
        x: torch.Tensor,
        grid_hw: tuple[int, int],
    ) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        grid_h, grid_w = grid_hw
        patch_size = self.patch_size
        expected_tokens = grid_h * grid_w
        if num_tokens != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens for grid {grid_hw}, got {num_tokens}"
            )

        x = x.reshape(
            batch_size,
            grid_h,
            grid_w,
            patch_size,
            patch_size,
            self.out_channels,
        )
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(
            batch_size,
            self.out_channels,
            grid_h * patch_size,
            grid_w * patch_size,
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        orig_h, orig_w = x.shape[-2:]
        x, (pad_h, pad_w) = self._pad_input(x)
        x, grid_hw = self.x_embedder(x)
        pos_embed = build_2d_sincos_position_embedding(
            grid_h=grid_hw[0],
            grid_w=grid_hw[1],
            dim=self.hidden_size,
            device=x.device,
            dtype=x.dtype,
        )
        x = x + pos_embed
        pos = None
        if self.position_getter is not None:
            pos = self.position_getter(
                batch_size=x.shape[0],
                height=grid_hw[0],
                width=grid_hw[1],
                device=x.device,
            )

        for block in self.blocks:
            if self.training and self.gradient_checkpointing:
                x = torch_checkpoint(block, x, c, pos, use_reentrant=False)
            else:
                x = block(x, c, pos)

        x = self.final_layer(x, c)
        x = self._unpatchify(x, grid_hw)
        if pad_h > 0 or pad_w > 0:
            x = x[..., :orig_h, :orig_w]
        return x

