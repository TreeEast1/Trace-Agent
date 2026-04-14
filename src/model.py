import torch
import torch.nn as nn
import numpy as np


class TransformerModel(nn.Module):
    def __init__(self, input_dim=7, d_model=128, nhead=8, num_layers=3,
                 dropout=0.3, num_leak_classes=11, leak_embed_dim=16):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim

        # Leak size embedding (values 0-10, so 11 classes)
        self.leak_embed = nn.Embedding(num_leak_classes, leak_embed_dim)

        # Project continuous features + leak embedding -> d_model
        self.input_proj = nn.Linear(input_dim + leak_embed_dim, d_model)
        self.output_proj = nn.Linear(d_model, input_dim)

        # Learnable positional encoding
        max_len = 2000
        self.pos_encoding = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _embed(self, seq, leak_label):
        """Embed continuous features with leak condition."""
        B, T, _ = seq.shape
        leak_emb = self.leak_embed(leak_label)  # (B, leak_embed_dim)
        leak_emb = leak_emb.unsqueeze(1).expand(-1, T, -1)  # (B, T, leak_embed_dim)
        combined = torch.cat([seq, leak_emb], dim=-1)  # (B, T, input_dim + leak_embed_dim)
        return self.input_proj(combined) + self.pos_encoding[:T]

    def forward(self, src, tgt, leak_label):
        src_emb = self._embed(src, leak_label)
        tgt_emb = self._embed(tgt, leak_label)

        # Causal mask for decoder
        tgt_len = tgt.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len, device=src.device)

        memory = self.encoder(self.dropout(src_emb))
        output = self.decoder(self.dropout(tgt_emb), memory, tgt_mask=tgt_mask)
        return self.output_proj(output)

    def predict_with_uncertainty(self, src, leak_label, horizon=256, n_samples=20):
        """Monte-Carlo dropout inference."""
        self.train()  # keep dropout active
        predictions = []
        for _ in range(n_samples):
            with torch.no_grad():
                memory = self.encoder(self._embed(src, leak_label))
                pred = torch.zeros(src.size(0), horizon, self.input_dim, device=src.device)
                for t in range(horizon):
                    if t == 0:
                        tgt_input = torch.zeros(src.size(0), 1, self.input_dim, device=src.device)
                    else:
                        tgt_input = pred[:, :t]
                    tgt_emb = self._embed(tgt_input, leak_label)
                    tgt_len = tgt_emb.size(1)
                    tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len, device=src.device)
                    # Fix: ensure mask is float type and correct shape
                    tgt_mask = tgt_mask.float()
                    out = self.decoder(tgt_emb, memory, tgt_mask=tgt_mask)
                    pred[:, t] = self.output_proj(out[:, -1])
                predictions.append(pred)
        preds = torch.stack(predictions)
        return preds.mean(dim=0), preds.std(dim=0)

    def extract_attention_weights(self, src, leak_label, layer_idx=-1):
        """
        Extract attention weights from encoder using hooks

        Args:
            src: Input tensor (B, T, F)
            leak_label: Leak size label (B,)
            layer_idx: Which encoder layer to extract from (-1 = last layer)

        Returns:
            attention_weights: (B, num_heads, T, T) attention matrix
        """
        self.eval()
        attention_weights = []

        # Hook into the MultiheadAttention module
        target_layer = self.encoder.layers[layer_idx]

        def hook_fn(module, input, output):
            """
            Hook function to capture attention weights
            For MultiheadAttention, output is (attn_output, attn_weights) when need_weights=True
            """
            if isinstance(output, tuple) and len(output) == 2:
                _, attn_weights = output
                if attn_weights is not None:
                    attention_weights.append(attn_weights.detach())

        # Register forward hook on self_attn module
        hook_handle = target_layer.self_attn.register_forward_hook(hook_fn)

        try:
            # Temporarily modify self_attn to return weights
            # Save original _qkv_same_embed_dim value
            original_need_weights = getattr(target_layer.self_attn, '_need_weights', None)

            # Monkey-patch the self_attn call in TransformerEncoderLayer
            original_layer_forward = target_layer.forward

            def custom_layer_forward(src, src_mask=None, src_key_padding_mask=None, is_causal=False):
                # Call self_attn with need_weights=True
                src2, attn_weights = target_layer.self_attn(
                    src, src, src,
                    attn_mask=src_mask,
                    key_padding_mask=src_key_padding_mask,
                    need_weights=True,
                    average_attn_weights=False  # Get per-head weights
                )
                attention_weights.append(attn_weights.detach())

                # Continue with rest of layer (dropout, add, norm, feedforward)
                src = src + target_layer.dropout1(src2)
                src = target_layer.norm1(src)
                src2 = target_layer.linear2(target_layer.dropout(target_layer.activation(target_layer.linear1(src))))
                src = src + target_layer.dropout2(src2)
                src = target_layer.norm2(src)
                return src

            target_layer.forward = custom_layer_forward

            with torch.no_grad():
                src_emb = self._embed(src, leak_label)
                _ = self.encoder(src_emb)

            if attention_weights:
                # Return the captured attention weights: (B, num_heads, T, T)
                return attention_weights[0].cpu().numpy()
            else:
                return None

        finally:
            # Restore original forward and remove hook
            target_layer.forward = original_layer_forward
            hook_handle.remove()
