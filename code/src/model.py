import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


# 位置编码模块
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class CrossStockAttention(nn.Module):
    """股票间交互注意力模块 — 增强版：多头 + 门控 + 残差缩放"""
    def __init__(self, d_model, nhead, dropout=0.1):
        super(CrossStockAttention, self).__init__()
        self.cross_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Gate mechanism: learn how much cross-stock info to mix
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )

        # FFN after attention
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, stock_features):
        # stock_features: [batch, num_stocks, d_model]
        attended, _ = self.cross_attention(stock_features, stock_features, stock_features)

        # Gate: control information flow
        gate_input = torch.cat([stock_features, attended], dim=-1)
        gate_val = self.gate(gate_input)

        # Gated residual connection
        stock_features = self.norm1(stock_features + self.dropout(gate_val * attended))

        # FFN with residual
        ffn_out = self.ffn(stock_features)
        stock_features = self.norm2(stock_features + self.dropout(ffn_out))

        return stock_features


class FeatureAttention(nn.Module):
    """特征注意力模块 — 增强版：多头注意力聚合"""
    def __init__(self, d_model, dropout=0.1):
        super(FeatureAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
            nn.Softmax(dim=1)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch*num_stocks, seq_len, d_model]
        attention_weights = self.attention(x)  # [batch*num_stocks, seq_len, 1]
        attended = torch.sum(x * attention_weights, dim=1)  # [batch*num_stocks, d_model]
        return self.dropout(attended)


class StockTransformer(nn.Module):
    """增强版 StockTransformer：Stock Embedding + BiGRU + 改进 Cross-Attention"""

    def __init__(self, input_dim, config, num_stocks, emb_dim=16):
        super(StockTransformer, self).__init__()
        self.model_type = 'RankingTransformer'
        self.config = config
        self.num_stocks = num_stocks
        self.d_model = config['d_model']

        # ---- Stock Embedding: 学习每只股票的固有特征 ----
        self.stock_emb_dim = config.get('stock_emb_dim', 32)
        self.stock_embedding = nn.Embedding(num_stocks, self.stock_emb_dim)
        self.stock_emb_proj = nn.Linear(self.stock_emb_dim, self.d_model)

        # ---- Input Projection ----
        self.input_proj = nn.Linear(input_dim, config['d_model'])
        self.pos_encoder = PositionalEncoding(config['d_model'], config['dropout'], config['sequence_length'])

        # ---- 时序特征提取: Transformer Encoder ----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'],
            nhead=config['nhead'],
            dim_feedforward=config['dim_feedforward'],
            dropout=config['dropout'],
            batch_first=True
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=config['num_layers'])

        # ---- 时序特征提取: BiGRU 辅助编码 ----
        gru_hidden = config.get('gru_hidden', 128)
        self.gru = nn.GRU(
            input_size=config['d_model'],
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=config['dropout'] if config['num_layers'] > 1 else 0.0,
        )
        # Project GRU output back to d_model
        self.gru_proj = nn.Linear(gru_hidden * 2, config['d_model'])

        # ---- Feature Fusion: Transformer + GRU ----
        self.fusion = nn.Sequential(
            nn.Linear(config['d_model'] * 2, config['d_model']),
            nn.LayerNorm(config['d_model']),
            nn.GELU(),
        )

        # ---- Feature Attention ----
        self.feature_attention = FeatureAttention(config['d_model'], config['dropout'])

        # ---- Cross-Stock Attention (增强版) ----
        self.cross_stock_attention = CrossStockAttention(config['d_model'], config['nhead'], config['dropout'])

        # ---- Ranking Layers ----
        self.ranking_layers = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.LayerNorm(config['d_model']),
            nn.GELU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.LayerNorm(config['d_model'] // 2),
            nn.GELU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'] // 2, config['d_model'] // 4),
            nn.LayerNorm(config['d_model'] // 4),
            nn.GELU(),
            nn.Dropout(config['dropout'] * 0.5),
        )

        # ---- Score Head ----
        self.score_head = nn.Sequential(
            nn.Linear(config['d_model'] // 4, config['d_model'] // 8),
            nn.GELU(),
            nn.Dropout(config['dropout'] * 0.3),
            nn.Linear(config['d_model'] // 8, 1)
        )

        # ---- Initialize weights ----
        self._init_weights()

    def _init_weights(self):
        """初始化模型权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Stock embedding with small values
        nn.init.normal_(self.stock_embedding.weight, mean=0.0, std=0.02)

    def forward(self, src, stock_indices=None):
        """
        src: [batch, num_stocks, seq_len, feature_dim]
        stock_indices: [batch, num_stocks] long tensor, 股票ID索引 (用于 Stock Embedding)
                       无效/填充位置会被 mask 处理，不影响输出
        """
        batch_size, num_stocks, seq_len, feature_dim = src.size()

        # ---- 1. Stock Embedding ----
        if stock_indices is not None:
            # Clamp to safe range (填充位置会被 mask 清零，这里只需避免 index out of bounds)
            safe_indices = stock_indices.long().clamp(0, self.num_stocks - 1)
            stock_emb = self.stock_embedding(safe_indices)          # [batch, num_stocks, stock_emb_dim]
            stock_emb = self.stock_emb_proj(stock_emb)               # [batch, num_stocks, d_model]
        else:
            stock_emb = torch.zeros(batch_size, num_stocks, self.d_model, device=src.device)

        # ---- 2. Reshape & Input Projection ----
        # [batch*num_stocks, seq_len, feature_dim]
        src_reshaped = src.view(batch_size * num_stocks, seq_len, feature_dim)
        src_proj = self.input_proj(src_reshaped)  # [batch*num_stocks, seq_len, d_model]
        src_proj = self.pos_encoder(src_proj)

        # ---- 3. Temporal Encoding ----
        # Transformer
        temporal_features = self.temporal_encoder(src_proj)  # [batch*num_stocks, seq_len, d_model]

        # GRU (bidirectional)
        gru_out, _ = self.gru(src_proj)  # [batch*num_stocks, seq_len, gru_hidden*2]
        gru_out = self.gru_proj(gru_out)  # [batch*num_stocks, seq_len, d_model]

        # ---- 4. Fusion ----
        fused = torch.cat([temporal_features, gru_out], dim=-1)  # [batch*num_stocks, seq_len, d_model*2]
        fused = self.fusion(fused)  # [batch*num_stocks, seq_len, d_model]

        # ---- 5. Feature Attention Aggregation ----
        aggregated_features = self.feature_attention(fused)  # [batch*num_stocks, d_model]

        # ---- 6. Reshape & Add Stock Embedding ----
        stock_features = aggregated_features.view(batch_size, num_stocks, self.d_model)  # [batch, num_stocks, d_model]
        stock_features = stock_features + stock_emb  # Add stock-specific bias

        # ---- 7. Cross-Stock Attention ----
        interactive_features = self.cross_stock_attention(stock_features)  # [batch, num_stocks, d_model]

        # ---- 8. Ranking Head ----
        interactive_features = interactive_features.view(batch_size * num_stocks, self.d_model)
        ranking_features = self.ranking_layers(interactive_features)  # [batch*num_stocks, d_model//4]

        # ---- 9. Score Head ----
        scores = self.score_head(ranking_features)  # [batch*num_stocks, 1]

        # ---- 10. Output ----
        output = scores.view(batch_size, num_stocks)  # [batch, num_stocks]

        return output
