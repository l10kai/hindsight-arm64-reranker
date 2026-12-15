import ctypes as C
from pathlib import Path

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

_rotary = C.CDLL(str(Path(__file__).with_name('rope_native.so'))).rotary
_rotary.argtypes = C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t
_rotary.restype = None


# Use the same loaded OpenBLAS and OpenMP runtime as the pinned PyTorch build.
_gemm = C.CDLL('libopenblas.so.0').cblas_sgemm
_exp4 = C.CDLL('libmvec.so.1')._ZGVnN4v_expf
_attention = C.CDLL(str(Path(__file__).with_name('rope_native.so'))).attention
_attention.argtypes = ([C.c_void_p] * 4 + [C.c_int] * 4 + [C.c_long] * 2
                       + [C.c_int, C.c_void_p, C.c_void_p])
_attention.restype = None


def local_attention(x, mask, radius):
    # rotate() already validated the projection. The scratch buffer is per
    # invocation and sized for the widest possible mask, including global keys.
    batch, length, _ = x.shape
    tile = 32
    threads = torch.get_num_threads()
    y = x.new_empty(batch, length, 384)
    scratch = x.new_empty(threads, tile, length)
    _attention(x.data_ptr(), mask.data_ptr(), y.data_ptr(), scratch.data_ptr(),
               batch, length, tile, radius, mask.stride(0), mask.stride(2),
               threads, _gemm, _exp4)
    return y


def rotate(qkv, cos, sin):
    batch, length, width = qkv.shape
    if (width != 1152 or cos.shape != sin.shape or cos.ndim != 3
            or cos.shape[0] not in (1, batch) or cos.shape[1:] != (length, 64)
            or any(x.device.type != 'cpu' or x.dtype != torch.float32 or not x.is_contiguous()
                   for x in (qkv, cos, sin))):
        raise RuntimeError('Unsupported A1 rotary projection or position layout')
    _rotary(qkv.data_ptr(), cos.data_ptr(), sin.data_ptr(), batch * length, cos.size(0) * length)
    return qkv.view(batch, length, 3, 6, 64).transpose(1, 3).unbind(2)


class RotaryAttention(torch.nn.Module):
    def __init__(self, attn, local_sdpa):
        super().__init__()
        self.attn = attn
        self.sdpa = local_sdpa if attn.sliding_window else sdpa_attention_forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, **kwargs):
        attn = self.attn
        if self.training or torch.is_grad_enabled():
            return attn(hidden_states, position_embeddings, attention_mask, **kwargs)
        x = attn.Wqkv(hidden_states)
        q, k, v = rotate(x, *position_embeddings)
        batch, length, _ = x.shape
        if (attn.sliding_window and length >= 128 and attention_mask is not None
                and attention_mask.shape == (batch, 1, length, length)
                and attention_mask.stride(-1) == 1 and attention_mask.dtype == torch.bool
                and attention_mask.device.type == 'cpu' and not kwargs.get('output_attentions')):
            y = local_attention(x, attention_mask, attn.sliding_window - 1)
            return attn.Wo(y), None
        y, weights = self.sdpa(attn, q, k, v, attention_mask, scaling=0.125,
                               sliding_window=attn.sliding_window, **kwargs)
        return attn.Wo(y.reshape(hidden_states.shape)), weights


def install(classifier, local_sdpa):
    for layer in classifier.model.layers[:-2]:
        if layer.attn.head_dim != 64:
            raise RuntimeError('Unexpected hs-rerank-1 head dimension')
        layer.attn = RotaryAttention(layer.attn, local_sdpa).eval()
