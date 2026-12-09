# Research adaptation of cascaded group attention; see README for credits.
# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
import itertools
import paddle
import paddle.nn as nn

__all__ = ['CascadedGroupAttention', 'LocalWindowAttention']


class Conv2d_BN(nn.Sequential):
    """Convolution followed by batch normalization."""
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1, resolution=-10000):
        super().__init__()
        self.add_sublayer('c', nn.Conv2D(
            a, b, ks, stride, pad, dilation, groups, bias_attr=False))  # torch.nn -> nn
        self.add_sublayer('bn', nn.BatchNorm2D(b))  # torch.nn -> nn, BatchNorm2d -> BatchNorm2D
        nn.initializer.Constant(value=bn_weight_init)(self.bn.weight)  # Paddle initializer
        nn.initializer.Constant(value=0)(self.bn.bias)


class CascadedGroupAttention(nn.Layer):
    """Cumulative cascaded group attention with dynamic spatial resolution."""
    
    def __init__(self, dim, key_dim, num_heads=8,
                 attn_ratio=4,
                 resolution=40,  # Kept for compatibility; does not set a fixed spatial bias
                 kernels=[5, 5, 5, 5]):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.d = int(attn_ratio * key_dim)
        self.attn_ratio = attn_ratio

        qkvs = []
        dws = []
        for i in range(num_heads):
            qkvs.append(Conv2d_BN(dim // (num_heads), self.key_dim * 2 + self.d, resolution=resolution))
            dws.append(Conv2d_BN(self.key_dim, self.key_dim, kernels[i], 1, kernels[i] // 2, groups=self.key_dim,
                                 resolution=resolution))
        self.qkvs = nn.LayerList(qkvs)
        self.dws = nn.LayerList(dws)
        self.proj = nn.Sequential(nn.ReLU(), Conv2d_BN(
            self.d * num_heads, dim, bn_weight_init=0, resolution=resolution))

        # Use a learned scalar bias for each attention head
        # rather than a fixed-resolution bias table.
        self.attention_biases = paddle.create_parameter(
            shape=[num_heads, 1],  # Scalar bias per head
            dtype='float32',
            default_initializer=nn.initializer.Constant(value=0.0))

    def forward(self, x):  # x (B,C,H,W)
        B, C, H, W = x.shape
        
        feats_in = paddle.chunk(x, len(self.qkvs), axis=1)
        feats_out = []
        
        prev_input = None  # Previous cumulative input before QKV projection
        
        for i, qkv in enumerate(self.qkvs):
            if i == 0:
                feat = feats_in[0]
            else:
                # Accumulate the current group with the previous cumulative input
                feat = feats_in[i] + prev_input
            
            # Keep the cumulative input for the next group
            prev_input = feat
            
            # QKV projection
            feat = qkv(feat)
            q, k, v = paddle.split(feat.reshape([B, self.key_dim * 2 + self.d, H, W]), [self.key_dim, self.key_dim, self.d], axis=1)
            q = self.dws[i](q)
            q, k, v = q.flatten(2), k.flatten(2), v.flatten(2)
            
            # Attention
            attn = (q.transpose([0, 2, 1]) @ k) * self.scale + self.attention_biases[i]
            attn = paddle.nn.functional.softmax(attn, axis=-1)
            
            feat = (v @ attn.transpose([0, 2, 1])).reshape([B, self.d, H, W])
            feats_out.append(feat)
        
        x = self.proj(paddle.concat(feats_out, 1))
        return x


class LocalWindowAttention(nn.Layer):  # torch.nn.Module -> nn.Layer
    """Local window attention."""
    
    def __init__(self, dim, num_heads=4,
                 attn_ratio=4,
                 resolution=14,
                 window_resolution=7,
                 kernels=[5, 5, 5, 5]):
        super().__init__()
        key_dim = dim // 16  # Key dimension used by this window-attention implementation
        self.dim = dim
        self.num_heads = num_heads
        self.resolution = resolution
        assert window_resolution > 0, 'window_size must be greater than 0'
        self.window_resolution = window_resolution

        self.attn = CascadedGroupAttention(dim, key_dim, num_heads,
                                           attn_ratio=attn_ratio,
                                           resolution=window_resolution,
                                           kernels=kernels)

    def forward(self, x):
        B, C, H, W = x.shape

        if H <= self.window_resolution and W <= self.window_resolution:
            x = self.attn(x)
        else:
            x = x.transpose([0, 2, 3, 1])  # permute -> transpose
            pad_b = (self.window_resolution - H %
                     self.window_resolution) % self.window_resolution
            pad_r = (self.window_resolution - W %
                     self.window_resolution) % self.window_resolution
            padding = pad_b > 0 or pad_r > 0

            if padding:
                x = paddle.nn.functional.pad(x, (0, 0, 0, pad_r, 0, pad_b))  # torch.nn.functional -> paddle.nn.functional

            pH, pW = H + pad_b, W + pad_r
            nH = pH // self.window_resolution
            nW = pW // self.window_resolution
            # window partition, BHWC -> B(nHh)(nWw)C -> BnHnWhwC -> (BnHnW)hwC -> (BnHnW)Chw
            x = x.reshape([B, nH, self.window_resolution, nW, self.window_resolution, C]).transpose([0, 1, 3, 2, 4, 5]).reshape(  # .view -> .reshape, .transpose -> .transpose
                B * nH * nW, self.window_resolution, self.window_resolution, C
            ).transpose([0, 3, 1, 2])  # .permute -> .transpose
            x = self.attn(x)
            # window reverse, (BnHnW)Chw -> (BnHnW)hwC -> BnHnWhwC -> B(nHh)(nWw)C -> BHWC
            x = x.transpose([0, 2, 3, 1]).reshape([B, nH, nW, self.window_resolution, self.window_resolution,  # .permute -> .transpose, .view -> .reshape
                                           C]).transpose([0, 1, 3, 2, 4, 5]).reshape([B, pH, pW, C])  # .transpose -> .transpose, .reshape -> .reshape

            if padding:
                x = x[:, :H, :W]  # No contiguous conversion is needed in Paddle

            x = x.transpose([0, 3, 1, 2])  # .permute -> .transpose

        return x
