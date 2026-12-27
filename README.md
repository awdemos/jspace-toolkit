# J-Space Toolkit

<!-- product-intro-video -->
<a href="https://github.com/awdemos/jspace-toolkit/releases/download/intro-video/awdemos-jspace-toolkit-intro.mp4?v=3"><img src="https://github.com/awdemos/jspace-toolkit/releases/download/intro-video/awdemos-jspace-toolkit-preview.gif?v=3" alt="J-Space Toolkit intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/jspace-toolkit/releases/download/intro-video/awdemos-jspace-toolkit-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/jspace-toolkit/releases/download/intro-video/awdemos-jspace-toolkit-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


A Python toolkit for looking inside decoder-only transformer language models. It trains a linear "Jacobian Lens" (J-Lens) per layer so a mid-sequence hidden state can be read out as a token distribution, decomposes those states into sparse vocabulary-aligned directions, and lets you edit them to see what changes downstream.

It implements the **Jacobian Lens (J-Lens)** and **J-space** methods described in ["Verbalizable Representations of Features and the Grand Convergence of Mechanistic Interpretability"](https://transformer-circuits.pub/2025/jan-update/index.html).

In plain English: the J-Lens is a cheap linear map that answers "if this layer's hidden state could talk, which tokens would it say next?" **J-space** is the span of the resulting J-lens vectors, so a hidden state can be written as a sparse, human-readable mixture of vocabulary directions and then edited.

---

## What you get

- **Train a J-Lens** for the layers of a decoder-only `transformers` model.
- **Read out intermediate layers** into token distributions without running the rest of the model.
- **Decompose activations** into sparse non-negative J-space coefficients.
- **Intervene causally** with coordinate swaps, top-k ablations, and steering vectors.
- **Auto-discover the workspace band**, the range of layers where representations become verbalizable.
- **Memory-mapped caching** so you train once and reuse the lens matrices.
- **CLI scripts and a notebook** for exploration.

The demos and the test suite use small GPT-2 variants (`sshleifer/tiny-gpt2`), so larger or differently structured models are untested.

---

## Install

Prerequisites: Python 3.11 or newer. Dependencies are pinned in `pyproject.toml` (torch, transformers, accelerate, safetensors, numpy, scipy, scikit-learn, matplotlib, rich). The scripts download model weights from HuggingFace on first run, so they need network access.

```bash
git clone https://github.com/awdemos/jspace-toolkit.git
cd jspace-toolkit
pip install -e ".[dev]"
```

For a reproducible environment, use the committed `uv.lock`:

```bash
uv sync
# or
uv pip install -e ".[dev]"
```

---

## Security note

This toolkit loads and executes model code from HuggingFace repositories. Only load models from repositories you trust, and pin a revision when it matters. Authenticate with the `HF_TOKEN` environment variable or `huggingface-cli login` rather than passing credentials on a command line. See `SECURITY.md` for reporting issues.

---

## CLI demo

```bash
# 1. Build a tiny corpus
python scripts/prepare_corpus.py --n 1024 --out corpus.json

# 2. Train the lens
python -m scripts.train_lens \
  --model sshleifer/tiny-gpt2 \
  --corpus corpus.json \
  --workspace . \
  --max-positions 128 \
  --dtype float32

# Matrices land in lens_cache/<fingerprint>/
```

Run `--help` on either script for the full flag list. After `pip install`, the training script is also available as the `train-jspace-lens` entry point.

### CKA workspace-geometry plot

CKA (centered kernel alignment) measures how similar two layers' representations are, layer by layer.

```bash
# 1. Build a tiny corpus
python scripts/prepare_corpus.py --n 256 --out corpus.json

# 2. Compute the CKA workspace-geometry plot
python -m scripts.workspace_geometry \
  --model sshleifer/tiny-gpt2 \
  --corpus corpus.json \
  --max-positions 128 \
  --dtype float32 \
  --n-probes 1024

# Outputs land in workspace_out/:
#   cka_block.png     - heatmap of layer-by-layer CKA with inferred workspace overlay
#   layer_metrics.png - per-layer kurtosis / accuracy / autocorrelation figure
#   metrics.json      - workspace boundaries + CKA statistics
#   report.html       - self-contained visual report
```

`--n-probes` controls how many vocabulary tokens are used as shared probes for the geometry. `--n-probes` and `--max-positions` are the main knobs for memory use on CPU; lower them for tiny models.

![Terminal output and HTML report produced by scripts/workspace_geometry.py](assets/beautiful_output_demo.gif)

---

## What the code looks like

`demo.ipynb` is the maintained walkthrough. The gist:

```python
import torch

from jspace.model_adapter import (
    cache_residuals,
    get_unembedding_matrix,
    layer_indices,
    load_model,
    normalize_fn,
)
from jspace.jacobian_lens import train_jacobian_lens
from jspace.readout import lens_readout
from jspace.decomposition import decompose_jspace
from jspace.interventions import coordinate_swap, apply_intervention

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer = load_model("gpt2", device)

# Train J_l matrices (cached on disk)
texts = ["The capital of France is", "The capital of Japan is"]
enc = tokenizer(texts, return_tensors="pt", padding=True)
J = train_jacobian_lens(
    model,
    enc["input_ids"],
    attention_mask=enc["attention_mask"],
    target_layer=layer_indices(model)[-2],  # penultimate layer target
)

W_U = get_unembedding_matrix(model)
norm = normalize_fn(model)

# Read out layer 8 as if it were the final logits
residuals = cache_residuals(
    model, enc["input_ids"], layers=[8], attention_mask=enc["attention_mask"]
)
h_8 = residuals[8][0, -1]  # last position of the first sequence
top_ids, top_probs = lens_readout(h_8, J[8], W_U, norm)
print(tokenizer.decode(top_ids.tolist()))

# Decompose a hidden state into sparse J-space coefficients.
# V = W_U @ J_l is the dictionary whose rows are the J-lens vectors.
V = W_U @ J[8]
coeffs, h_J, h_perp = decompose_jspace(h_8, V=V, k=10)

# ...or pass J_l and W_U and let the function build V for you.
coeffs, h_J, h_perp = decompose_jspace(h_8, J_l=J[8], W_U=W_U, k=10)

# Swap the J-space coordinates of two tokens and run the model with the edit
paris_id = tokenizer.encode(" Paris", add_special_tokens=False)[0]
london_id = tokenizer.encode(" London", add_special_tokens=False)[0]

def swap(h: torch.Tensor, _pos: int) -> torch.Tensor:
    return coordinate_swap(h, paris_id, london_id, V)

edited_logits = apply_intervention(
    model,
    swap,
    layer_band=(6, 10),
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
)
```

---

## Repository layout

```
jspace/
├── model_adapter.py    # HuggingFace loading, residual caching, final norm helpers
├── jacobian_lens.py    # train J_l with batched VJP (vector-Jacobian products)
├── readout.py          # lens_readout, token_logit, token_similarity
├── decomposition.py    # sparse non-negative OMP (orthogonal matching pursuit)
├── interventions.py    # swap, ablate, steer, and causal hook runner
├── discovery.py        # CKA / kurtosis / accuracy workspace discovery
├── validation.py       # checks on inputs and results
├── viz.py              # plotting helpers
└── utils.py            # memory-mapped cache helpers
scripts/
├── prepare_corpus.py       # tiny corpus generator for demos
├── train_lens.py           # CLI entry point for training
├── workspace_geometry.py   # CKA workspace-geometry plot + metrics
├── inline_image.py         # helper for embedding images in the notebook
├── record_readme_demo.sh   # records the demo GIF in assets/
└── __init__.py
tests/                # pytest suite using sshleifer/tiny-gpt2
demo.ipynb            # interactive walkthrough
```

---

## Run the tests

```bash
pytest tests/ -v
```

The suite uses `sshleifer/tiny-gpt2` so the Jacobian pass runs comfortably on CPU. Tests marked `slow` download models or run full training.

---

## Notes

- The J-Lens is trained in FP32 (32-bit floating point) for gradient accuracy. BF16 (16-bit) can be used for larger models at the cost of some approximation.
- Large layers are cached to disk with memory-mapped files.
- `target_layer` stops the forward pass at a fixed penultimate layer and filters source layers accordingly, matching the paper's definition of `J_{l → L-1}`.

---

## Disclaimer

This is an early research implementation. It has not been peer reviewed and could contain errors. Use it as a starting point for your own experiments. Bug reports and pull requests are welcome.

---

## License

MIT
