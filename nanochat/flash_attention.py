"""
Unified Flash Attention interface with automatic FA3/SDPA switching.

Exports `flash_attn` module that matches the FA3 API exactly, but falls back
to PyTorch SDPA on non-Hopper GPUs (including Blackwell), MPS, and CPU.

Usage (drop-in replacement for FA3):
    from nanochat.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import torch
import torch.nn.functional as F


# =============================================================================
# Detection: Try to load FA3 on Hopper+ GPUs
# =============================================================================
def _load_flash_attention_3():
    """Try to load Flash Attention 3 (requires Hopper GPU, sm90)."""
    # TODO(student, Step 18): implement hardware-gated FA3 loading.
    # Guidance:
    # 1. Return None if CUDA is unavailable.
    # 2. Inspect GPU capability; allow Hopper (sm90) only.
    # 3. Try loading the kernel package and return its flash_attn_interface.
    # 4. On any failure, gracefully return None (fallback to SDPA path).
    return None


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl = None


def _use_fa3():
    """Determine whether to use FA3 based on availability and override."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    return HAS_FA3  # auto


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    """
    # TODO(student, Step 15): implement SDPA fallback with causal/sliding-window behavior.
    # Guidance:
    # 1. Work in (B, H, T, D) layout and read Tq/Tk plus left window size.
    # 2. Fast path: full-context causal call when query and key lengths match.
    # 3. Generation path: for Tq==1, optionally crop keys/values to sliding window.
    # 4. General path: build explicit boolean attention mask (supports chunk inference).
    # 5. Apply window constraint mask and call scaled_dot_product_attention.
    raise NotImplementedError("TODO(student, Step 15): implement _sdpa_attention")

# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    # TODO(student, Step 16): implement unified attention dispatch for training mode.
    # Guidance:
    # 1. If FA3 is selected, forward directly to _fa3.flash_attn_func(...).
    # 2. Otherwise transpose q/k/v from (B, T, H, D) to (B, H, T, D).
    # 3. Detect GQA (query heads != key/value heads), call _sdpa_attention.
    # 4. Transpose output back to (B, T, H, D) and return.
    raise NotImplementedError("TODO(student, Step 16): implement flash_attn_func")


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1)):
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our SDPA fallback does the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    # TODO(student, Step 17): implement KV-cache attention dispatch for inference.
    # Guidance:
    # 1. FA3 path: forward directly to _fa3.flash_attn_with_kvcache(...).
    # 2. SDPA path: read current cache position from cache_seqlens.
    # 3. Insert new k/v into cache tensors in-place (to match FA3 semantics).
    # 4. Slice valid cached prefix, transpose into SDPA layout, and run _sdpa_attention.
    # 5. Transpose back to (B, T_new, H, D) and return.
    raise NotImplementedError("TODO(student, Step 17): implement flash_attn_with_kvcache")


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
from types import SimpleNamespace
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)
