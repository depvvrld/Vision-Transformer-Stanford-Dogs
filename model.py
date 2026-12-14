import math
from collections import OrderedDict

import torch
from torch import nn


class MLPBlock(nn.Sequential):
    """Два полносвязных слоя с GELU и dropout для каждого токена."""
    _version = 2

    def __init__(self, hidden_dim, mlp_dim, dropout):
        # Индексы 0 и 3 должны совпадать с ключами сохранённых весов.
        super().__init__(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        for layer in (self[0], self[3]):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.normal_(layer.bias, std=1e-6)


class EncoderBlock(nn.Module):
    """Один блок трансформера: внимание и MLP с остаточными связями."""

    def __init__(self, hidden_dim, num_heads, mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.num_heads = num_heads
        self.ln_1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=attention_dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.mlp = MLPBlock(hidden_dim, mlp_dim, dropout)

    def forward(self, tokens):
        # Нормализация, затем внимание: Q, K, V получаются из тех же токенов.
        norm = self.ln_1(tokens)
        attention, _ = self.self_attention(norm, norm, norm, need_weights=False)
        x = tokens + self.dropout(attention)
        # Остаточная связь сохраняет входные признаки блока.
        return x + self.mlp(self.ln_2(x))


class Encoder(nn.Module):
    """Позиционные эмбеддинги и последовательность блоков трансформера."""

    def __init__(self, seq_length, num_layers, hidden_dim, num_heads,
                 mlp_dim, dropout, attention_dropout):
        super().__init__()
        self.pos_embedding = nn.Parameter(
            torch.empty(1, seq_length, hidden_dim).normal_(std=0.02)
        )
        self.dropout = nn.Dropout(dropout)
        # Имена encoder_layer_0 ... encoder_layer_11 важны для state_dict.
        self.layers = nn.Sequential(OrderedDict(
            (f'encoder_layer_{i}', EncoderBlock(
                hidden_dim, num_heads, mlp_dim, dropout, attention_dropout
            )) for i in range(num_layers)
        ))
        self.ln = nn.LayerNorm(hidden_dim, eps=1e-6)

    def forward(self, tokens):
        tokens = self.dropout(tokens + self.pos_embedding)
        return self.ln(self.layers(tokens))


class VisionTransformer(nn.Module):
    """ViT-B/16: 224x224, 196 патчей, 12 блоков, 12 голов внимания."""

    def __init__(self, num_classes=1000, dropout=0.0, attention_dropout=0.0):
        super().__init__()
        self.image_size = 224
        self.patch_size = 16
        self.hidden_dim = 768
        self.mlp_dim = 3072
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.num_classes = num_classes
        self.representation_size = None
        self.seq_length = (self.image_size // self.patch_size) ** 2 + 1

        # Свёртка без перекрытия выполняет разбиение и линейную проекцию патчей.
        self.conv_proj = nn.Conv2d(3, self.hidden_dim, kernel_size=self.patch_size,
                                   stride=self.patch_size)
        # Обучаемый токен классификации добавляется перед патчами.
        self.class_token = nn.Parameter(torch.zeros(1, 1, self.hidden_dim))
        self.encoder = Encoder(self.seq_length, 12, self.hidden_dim, 12,
                               self.mlp_dim, dropout, attention_dropout)
        # Внешний код обращается к model.heads.head.
        self.heads = nn.Sequential(OrderedDict([
            ('head', nn.Linear(self.hidden_dim, num_classes)),
        ]))

        # Та же инициализация, что у исходной ViT-B/16 перед заменой головы.
        fan_in = 3 * self.patch_size ** 2
        nn.init.trunc_normal_(self.conv_proj.weight, std=math.sqrt(1 / fan_in))
        nn.init.zeros_(self.conv_proj.bias)
        nn.init.zeros_(self.heads.head.weight)
        nn.init.zeros_(self.heads.head.bias)

    def _process_input(self, x):
        n, c, h, w = x.shape
        if (c, h, w) != (3, self.image_size, self.image_size):
            raise ValueError(f'Ожидается RGB 224x224, получено {tuple(x.shape)}')
        # [B, 3, 224, 224] -> [B, 768, 14, 14] -> [B, 196, 768]
        x = self.conv_proj(x)
        return x.reshape(n, self.hidden_dim, (h // self.patch_size) *
                         (w // self.patch_size)).permute(0, 2, 1)

    def forward(self, x):
        tokens = self._process_input(x)
        cls = self.class_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)  # [B, 197, 768]
        encoded = self.encoder(tokens)
        return self.heads(encoded[:, 0])  # логиты, без softmax
