# Nanochat LLM Implementation Assignment

This repo is set up as a guided implementation lab.
Every scaffolded task is labeled in code as `TODO(student, Step X)`.

## Ground Rules

1. Implement in order.
2. Do not change function signatures.
3. Keep behavior aligned with surrounding comments/docstrings.
4. Run the check command after each step.

## Step 0: Locate Step Labels

```bash
rg -n "TODO\(student, Step" nanochat
```

Use this output as your source of truth.

## Step-ID Map (Code Labels)

1. `TODO(student, Step 1)` -> `nanochat/tokenizer.py` `get_tokenizer`
2. `TODO(student, Step 2)` -> `nanochat/tokenizer.py` `RustBPETokenizer.encode`
3. `TODO(student, Step 3)` -> `nanochat/gpt.py` `apply_rotary_emb`
4. `TODO(student, Step 4)` -> `nanochat/gpt.py` `GPT._compute_window_sizes`
5. `TODO(student, Step 5)` -> `nanochat/gpt.py` `CausalSelfAttention.forward`
6. `TODO(student, Step 6)` -> `nanochat/dataloader.py` `_document_batches`
7. `TODO(student, Step 7)` -> `nanochat/dataloader.py` `tokenizing_distributed_data_loader_with_state_bos_bestfit`
8. `TODO(student, Step 8)` -> `nanochat/optim.py` `adamw_step_fused`
9. `TODO(student, Step 9)` -> `nanochat/optim.py` `muon_step_fused`
10. `TODO(student, Step 10)` -> `nanochat/optim.py` `MuonAdamW._step_muon`
11. `TODO(student, Step 11)` -> `nanochat/gpt.py` `GPT.generate`
12. `TODO(student, Step 12)` -> `nanochat/tokenizer.py` `RustBPETokenizer.render_conversation`
13. `TODO(student, Step 13)` -> `nanochat/tokenizer.py` `HuggingFaceTokenizer.train_from_iterator`
14. `TODO(student, Step 14)` -> `nanochat/tokenizer.py` `RustBPETokenizer.train_from_iterator`
15. `TODO(student, Step 15)` -> `nanochat/flash_attention.py` `_sdpa_attention`
16. `TODO(student, Step 16)` -> `nanochat/flash_attention.py` `flash_attn_func`
17. `TODO(student, Step 17)` -> `nanochat/flash_attention.py` `flash_attn_with_kvcache`
18. `TODO(student, Step 18)` -> `nanochat/flash_attention.py` `_load_flash_attention_3` (optional challenge)

---

## Part A: Core / Key Components First

### Step 1. Project tokenizer loader

Implement:
- `nanochat/tokenizer.py` `get_tokenizer`

Check:

```bash
python -m py_compile nanochat/tokenizer.py
```

### Step 2. Runtime token encoding

Implement:
- `nanochat/tokenizer.py` `RustBPETokenizer.encode`

Check:

```bash
python -m py_compile nanochat/tokenizer.py
```

### Step 3. Rotary embedding math

Implement:
- `nanochat/gpt.py` `apply_rotary_emb`

Check:

```bash
python -m py_compile nanochat/gpt.py
```

### Step 4. Attention window schedule

Implement:
- `nanochat/gpt.py` `GPT._compute_window_sizes`

Check:

```bash
python -m py_compile nanochat/gpt.py
```

### Step 5. Causal self-attention forward

Implement:
- `nanochat/gpt.py` `CausalSelfAttention.forward`

Check:

```bash
python -m py_compile nanochat/gpt.py
```

### Step 6. Resumable document streaming

Implement:
- `nanochat/dataloader.py` `_document_batches`

Check:

```bash
python -m py_compile nanochat/dataloader.py
```

### Step 7. BOS best-fit packed dataloader

Implement:
- `nanochat/dataloader.py` `tokenizing_distributed_data_loader_with_state_bos_bestfit`

Check:

```bash
python -m py_compile nanochat/dataloader.py
```

### Step 8. Fused AdamW kernel

Implement:
- `nanochat/optim.py` `adamw_step_fused`

Check:

```bash
python -m py_compile nanochat/optim.py
```

### Step 9. Fused Muon kernel

Implement:
- `nanochat/optim.py` `muon_step_fused`

Check:

```bash
python -m py_compile nanochat/optim.py
```

### Step 10. Muon group step logic

Implement:
- `nanochat/optim.py` `MuonAdamW._step_muon`

Check:

```bash
python -m py_compile nanochat/optim.py
```

### Step 11. Autoregressive generation

Implement:
- `nanochat/gpt.py` `GPT.generate`

Check:

```bash
python -m py_compile nanochat/gpt.py
```

### Step 12. Conversation rendering and mask

Implement:
- `nanochat/tokenizer.py` `RustBPETokenizer.render_conversation`

Check:

```bash
python -m py_compile nanochat/tokenizer.py
```

---

## Part B: Improvements / Advanced Components

### Step 13. HuggingFace tokenizer training path

Implement:
- `nanochat/tokenizer.py` `HuggingFaceTokenizer.train_from_iterator`

Check:

```bash
python -m py_compile nanochat/tokenizer.py
```

### Step 14. RustBPE tokenizer training path

Implement:
- `nanochat/tokenizer.py` `RustBPETokenizer.train_from_iterator`

Check:

```bash
python -m py_compile nanochat/tokenizer.py
```

### Step 15. SDPA fallback core

Implement:
- `nanochat/flash_attention.py` `_sdpa_attention`

Check:

```bash
python -m py_compile nanochat/flash_attention.py
```

### Step 16. Training-time flash attention dispatch

Implement:
- `nanochat/flash_attention.py` `flash_attn_func`

Check:

```bash
python -m py_compile nanochat/flash_attention.py
```

### Step 17. KV-cache flash attention dispatch

Implement:
- `nanochat/flash_attention.py` `flash_attn_with_kvcache`

Check:

```bash
python -m py_compile nanochat/flash_attention.py
```

### Step 18. Optional hardware challenge

Implement:
- `nanochat/flash_attention.py` `_load_flash_attention_3`

Goal:
- Enable Hopper FA3 loading with safe fallback on unsupported hardware.

---

## Final Check

```bash
python -m compileall nanochat
```

If your environment includes all runtime dependencies (`torch`, tokenizer packages), run training/eval scripts after finishing all steps.
