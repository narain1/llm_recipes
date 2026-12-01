# llm_recipes

Working scripts from 2024 for training and running LLMs with PyTorch and Hugging Face: a from-scratch Llama-style pretraining loop launched with `torchrun` across Slurm nodes, supervised fine-tuning with TRL, layer-by-layer sharded inference for models that do not fit in GPU memory, speculative decoding, and batched generation with FlashAttention 2. It is a set of recipes, not a library. Each script is self-contained, and paths and hyperparameters are set inside the files.

## How it works

**Pretraining** (`training/pretraining/`)

- `train_sp.py` gathers `.txt` files under `data/raw`, concatenates them, and trains a 32k-vocabulary SentencePiece BPE tokenizer (byte fallback, identity normalization) to `out/tamil_spm.model`. The corpus it was written for is Tamil.
- `prepare_data.py` encodes each file in `data/chunks` with that tokenizer and writes the token ids as flat binary files to `data/tokens/*.bin`.
- `data.py` (`DistributedDataLoader`) memory-loads one random token shard at a time, slices `batch_size * seq_len + 1` tokens into shifted `(x, y)` pairs, and moves to another random shard when the current one runs out. The first 90% of shard files (sorted) are used for training and the rest for validation.
- `model.py` is a Llama-style decoder: RMSNorm, rotary embeddings in real arithmetic (separate cos and sin tables), a fused QKV projection with grouped-query attention support (`n_local_heads`), `F.scaled_dot_product_attention` with `is_causal=True`, and a SwiGLU feed-forward. Named configs cover sizes from `stories15M` to `70B`. The optimizer is AdamW (fused when available) wrapped in `torch.distributed.optim.ZeroRedundancyOptimizer`, and the file also has a PaLM-style MFU estimate.
- `train.py` builds `stories110M` (12 layers, 12 heads, dim 768, 32k vocab, about 134M parameters with untied embeddings), compiles it with `torch.compile`, and trains with bf16 autocast. Settings: batch 16, sequence length 512, 5 gradient-accumulation steps, gradient clipping at 1.0, a OneCycle LR schedule (peak 5e-4, 500 warm-up steps), 50k steps, validation every 500 steps. It logs to Weights & Biases and saves `model.pth` at the end.
- `train.sh` is the Slurm job used on ASU's Sol cluster: 2 nodes x 3 A30 GPUs. It runs `srun torchrun --nnodes=2 --nproc-per-node=3` with a c10d rendezvous on the first node of the allocation.

**Fine-tuning** (`training/finetuning_hf.py`): full-parameter SFT of `google/gemma-7b-it` with TRL's `SFTTrainer` on a prompt-recovery dataset built from two CSVs of (instruction, input, generated output). It loads one model per process with `device_map={'': PartialState().process_index}` and FlashAttention 2. Settings: 3 epochs, per-device batch 2, gradient accumulation 2, cosine schedule, lr 1e-4, logging to Weights & Biases.

**Inference** (`inference/`)

- `speculative_decoding.py`: a command-line tool for assisted generation. A draft model proposes tokens and the target model verifies them, through `generate(assistant_model=...)`. Options: `--load-in-8bit` for the target, `--adapter` for a PEFT adapter, `--compare` to time plain decoding as well.
- `fast_attn_inference.py`: batched sampling with `gemma-7b-it` in fp16 with `attn_implementation="flash_attention_2"`, over 1000 rows of a `train.csv` (batch 8, beam search with 5 beams, `no_repeat_ngram_size=2`, up to 1024 new tokens). It writes the outputs to `gemma7b.csv`, which is the input of the fine-tuning script.

**Sharded inference** (`utils/`)

- `shard_weights.py` reads a Hugging Face `pytorch_model.bin.index.json` and rewrites the checkpoint as one safetensors file per top-level module (`model.embed_tokens`, `model.layers.N`, `model.norm`, `lm_head`). It loads each source shard only once and frees each layer after writing it.
- `utils.py` (`ShardedLlama`, `DeviceManager`) builds the model on the meta device with `accelerate.init_empty_weights`, then runs the forward pass one shard of `--layer_num_per_shard` layers at a time. For each shard it loads the weights onto the GPU, runs every prompt through it, and frees them. Intermediate activations are kept on the GPU, in CPU RAM, or on disk (`--storage_location`). With several GPUs it splits either the prompts (data parallel, sharing each layer read from disk across threads) or the layers (model parallel). Prompts are `(prefix, suffixes)` pairs. In each decoder layer the prefix is run once and its key/value cache is expanded across all suffixes, so a shared prefix is not recomputed. The output is the next-token probability at the last non-pad position of each suffix.
- `shard_model.py` is the driver. It reads a pickle of prompts, runs `ShardedLlama` for `--num_gen_token` steps, and pickles the per-token probabilities.

## Usage

```sh
pip install torch transformers accelerate safetensors sentencepiece trl wandb pandas scikit-learn

# Speculative decoding (target and draft must share a tokenizer)
python inference/speculative_decoding.py \
  --target meta-llama/Llama-2-7b-hf \
  --draft TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --prompt "The capital of France is" --max-new-tokens 64 --compare

# Layer-wise sharding, then sharded inference
python utils/shard_weights.py /path/to/hf_model /path/to/layers
cd utils && python shard_model.py --model_path /path/to/layers \
  --prompt_pickle prompts.pkl --output_file scores.pkl --storage_location cpu

# Pretraining on Slurm (edit the module/env lines, partition and paths first)
cd training/pretraining
python train_sp.py && python prepare_data.py   # tokenizer + token shards
mkdir -p logs && sbatch train.sh
```

Gated models such as Llama 2 and Gemma need `HF_TOKEN` set in the environment. The scripts that use a token read it from there.

## File layout

| Path | Purpose |
| --- | --- |
| `inference/speculative_decoding.py` | CLI for assisted (speculative) decoding |
| `inference/fast_attn_inference.py` | Batched FlashAttention 2 generation over a CSV |
| `inference/decoding.py`, `greedy_decoding.py`, `generate.py` | Unfinished drafts of hand-written decoding loops (see Limitations) |
| `models/bert.py`, `models/layers/layers.py` | Unfinished encoder and rotary/GPT block sketches |
| `training/pretraining/` | Tokenizer training, data prep, loader, model, train loop, Slurm script |
| `training/finetuning_hf.py` | TRL SFT of Gemma 7B |
| `utils/shard_weights.py`, `utils/utils.py`, `utils/shard_model.py` | Layer-wise checkpoint split and sharded inference |

## Verified

- `speculative_decoding.py` runs end to end on CPU with `hf-internal-testing/tiny-random-LlamaForCausalLM` as both target and draft (torch 2.13, transformers 5.16). This only checks the plumbing, so no speedup is claimed.
- `training/pretraining/model.py`: `Transformer.from_name("stories110M")` builds a 134,105,856-parameter model, and a forward pass with targets on CPU returns logits of shape `(2, 64, 32000)` and a loss.
- The other scripts were not run (they need multi-GPU nodes, gated models or private data).

## Limitations

- `inference/decoding.py`, `inference/generate.py` and `models/layers/layers.py` have syntax errors, and `greedy_decoding.py` and `models/bert.py` reference undefined names. They are unfinished sketches.
- `train.py` does not wrap the model in `DistributedDataParallel` (the import is commented out). Across ranks, `ZeroRedundancyOptimizer` shards the optimizer state, but the gradients are not averaged, so each rank updates its parameter shard from its own local batch. The data loader is not rank-aware either.
- Paths such as `/scratch/npattab1/...` and the conda module setup in `train.sh` are specific to the Sol cluster.
- `utils/utils.py` calls decoder layers with tuple `past_key_value` caches, the transformers API of early 2024. Newer transformers releases changed the layer call signature, so it may need an older version.
- `training/finetuning.py` is a placeholder.
