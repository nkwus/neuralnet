# Code Review — Hotdog Classifier (Round 2)

**Reviewer:** Senior Dev
**Date:** 2026-04-07
**Scope:** Full codebase (`main.py`, `pyproject.toml`, `README.md`, `.gitignore`)

---

## Summary

The first-round fixes landed well. The codebase is now significantly more robust: public APIs, proper validation, reproducibility, and a correct `.gitignore`. This second pass is digging into subtler issues — architecture smells, packaging correctness, and edge cases that would bite in real use.

---

## High

### 1. `predict()` wastefully loads pretrained ImageNet weights, then immediately throws them away

**File:** `main.py` — `predict()` → `build_model()`

```python
model = build_model().to(device)                    # downloads/loads 44 MB of ImageNet weights
model.load_state_dict(torch.load(model_path, ...))  # overwrites ALL of them
```

**Problem:** `build_model()` always loads `ResNet18_Weights.DEFAULT` (~44 MB). During prediction, these weights are immediately overwritten by `load_state_dict()`. On first run (no cache), this triggers an unnecessary network download. Even with cache, it wastes time loading and applying weights that are never used.

**Fix:** Add a `pretrained` parameter to `build_model()`:

```python
def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
```

Then in `predict()`: `model = build_model(pretrained=False).to(device)`.

### 2. Missing `[build-system]` in `pyproject.toml`

**File:** `pyproject.toml`

**Problem:** Without an explicit `[build-system]` table, the build backend is implicitly chosen by the tool (uv defaults to hatchling or setuptools). This is undefined behaviour by PEP 517 — different tools may pick different backends, leading to "works on my machine" issues. The entry point `neuralnet = "main:main"` requires a proper install, which requires a proper build.

**Fix:** Add:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

### 3. Module named `main` is fragile and conflict-prone

**File:** `main.py`, `pyproject.toml`

```toml
[project.scripts]
neuralnet = "main:main"
```

**Problem:** `main` is an extremely generic module name. It works today because `uv sync` does an editable install that puts the project root on `sys.path`. But:
- It can shadow or be shadowed by any other `main.py` on the path.
- IDEs and static analysers may resolve `import main` to the wrong file.
- If the project is ever published or vendored, `main` will collide.

**Fix:** Rename `main.py` → `hotdog.py` (or create a `src/neuralnet/` package for the full-proper approach). Update the entry point:

```toml
[project.scripts]
neuralnet = "hotdog:main"
```

For a learning project, a simple rename to `hotdog.py` is the pragmatic path.

### 4. `--data-dir` is relative to cwd, but `--model-path` defaults to `SCRIPT_DIR`

**File:** `main.py` — `main()` and `train()`

```python
parser.add_argument("--data-dir", type=str, default="./data")          # relative to cwd
...
DEFAULT_MODEL_PATH = SCRIPT_DIR / "hotdog_model.pth"                   # relative to script
```

**Problem:** If you run from a different directory (`cd /tmp && uv run neuralnet`), data downloads to `/tmp/data/` but the model saves to `/home/you/code/neuralnet/hotdog_model.pth`. This inconsistency is confusing and means subsequent runs from different directories re-download the dataset.

**Fix:** Make `data_dir` also relative to `SCRIPT_DIR`:

```python
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
...
parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
```

### 5. `torch.save()` fails if `--model-path` parent directory doesn't exist

**File:** `main.py` — `train()`

```python
torch.save(model.state_dict(), model_path)
```

**Problem:** `uv run neuralnet --model-path ./models/v2.pth` crashes with `FileNotFoundError` if `./models/` doesn't exist. The README even suggests this usage.

**Fix:**

```python
model_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), model_path)
```

---

## Medium

### 6. No CLI argument validation

**File:** `main.py` — `main()`

**Problem:** Several argument values will cause confusing failures:
- `--epochs 0` → skips training entirely, saves an untrained model (silent data corruption)
- `--epochs -1` → same
- `--batch-size 0` → crashes deep inside DataLoader
- `--lr -0.001` → training diverges with no explanation

**Fix:** Add validation after parsing:

```python
if not args.predict:
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.lr <= 0:
        parser.error("--lr must be positive")
```

### 7. Errors print to stdout instead of stderr

**File:** `main.py` — `predict()`

```python
print(f"Error: File not found: {path}")
raise SystemExit(1)
```

**Problem:** Error messages go to stdout. If someone pipes the output (`uv run neuralnet --predict img.jpg > result.txt`), the error gets captured in the file instead of appearing in the terminal. Convention is stderr for errors.

**Fix:**

```python
import sys
...
print(f"Error: File not found: {path}", file=sys.stderr)
```

Or use `parser.error()` in the CLI layer, which writes to stderr automatically.

### 8. `train()` doesn't return metrics — can't be used programmatically

**File:** `main.py` — `train()`

**Problem:** The final test accuracy is printed but not returned. Anyone wanting to do hyperparameter search, integration testing, or wrap this in a larger pipeline would have to parse stdout.

**Fix:** Return the final metrics:

```python
def train(...) -> dict[str, float]:
    ...
    return {"train_loss": train_loss, "train_acc": train_acc,
            "test_loss": test_loss, "test_acc": test_acc}
```

### 9. `.gitignore` is missing build/tool artifacts

**File:** `.gitignore`

**Problem:** Missing entries that will accumulate:

```
dist/
*.egg-info/
.ruff_cache/
```

`dist/` and `*.egg-info/` appear when building the package. `.ruff_cache/` appears when running ruff (configured in `pyproject.toml`).

### 10. No `multiprocessing` start-method guard for macOS/Windows

**File:** `main.py` — `train()`

**Problem:** `num_workers > 0` in DataLoader uses multiprocessing. On macOS (and Windows), the default start method is `spawn`, which re-imports the module in each worker. The module-level code (`SCRIPT_DIR = pathlib.Path(__file__).resolve().parent`, transforms, etc.) is safe to re-execute. But if anyone adds module-level code with side effects later, worker processes will re-trigger them.

This is fine today on Linux (fork start method) and safe enough on macOS/Windows because the module-level code is side-effect-free. **No fix needed**, but worth a comment:

```python
# num_workers > 0 is safe here because module-level code has no side effects.
```

---

## Low

### 11. `Pillow` is listed as an explicit dependency but is already a transitive dependency of `torchvision`

**File:** `pyproject.toml`

```toml
dependencies = [
    "torch>=2.0",
    "torchvision>=0.15",
    "Pillow>=10.0",
]
```

**Problem:** `torchvision` already depends on `Pillow`. Listing it explicitly is harmless but creates a maintenance surface — if torchvision drops Pillow support or changes the version range, you'd need to update both. That said, since `main.py` imports `from PIL import Image` directly (not just via torchvision), listing it is defensible.

**Verdict:** Keep it, but acknowledge it's a conscious choice rather than an oversight.

### 12. `hotdog_binary_subset` uses the same seed for both train and test splits

**File:** `main.py` — `train()`

```python
train_sub = hotdog_binary_subset(train_ds, seed=seed)
test_sub = hotdog_binary_subset(test_ds, seed=seed)
```

**Problem:** Both calls use the same seed, so the same permutation is applied to the non-hotdog indices in both splits. Since train and test are different datasets with different sizes, the actual subsets are different — no data leakage. But the "random" non-hotdog selection is correlated between splits (both pick non-hotdog classes at similar relative positions).

**Fix (optional):** Use `seed` for train and `seed + 1` for test to decorrelate the draws. This is a minor statistical hygiene issue — it won't affect results in practice.

### 13. `Image.open()` can raise various PIL exceptions for corrupt/unsupported files

**File:** `main.py` — `predict()`

**Problem:** `path.is_file()` only checks existence. A corrupt file, an unsupported format (e.g., `.svg`, `.webp` without the plugin), or a text file renamed to `.jpg` will produce an opaque PIL traceback.

**Fix:** Wrap in a try/except:

```python
try:
    img = Image.open(path).convert("RGB")
except (OSError, Image.UnidentifiedImageError) as exc:
    print(f"Error: Cannot open image: {exc}", file=sys.stderr)
    raise SystemExit(1)
```

### 14. `evaluate()` is called every epoch — consider making it optional

**File:** `main.py` — `train()`

**Problem:** Running full evaluation after every epoch doubles the per-epoch time. For short runs (5 epochs) this is fine, but for longer experiments it adds up. Common pattern is to evaluate every N epochs.

**Fix (optional):**

```python
if epoch % eval_every == 0 or epoch == epochs:
    test_loss, test_acc = evaluate(...)
```

Not critical for a learning project, but worth knowing.

### 15. `BinarySubset` type-annotates `dataset` as `Food101` but logically accepts any dataset

**File:** `main.py` — `BinarySubset.__init__`

```python
def __init__(self, dataset: datasets.Food101, ...):
```

**Problem:** `BinarySubset` does nothing Food-101-specific — it just relabels items. The type hint artificially restricts reuse. If you later wanted to use it with `ImageFolder`, the type checker would complain.

**Fix:** Use the protocol/union that `Subset` expects:

```python
from torch.utils.data import Dataset
...
def __init__(self, dataset: Dataset, indices: list[int], positive_label: int) -> None:
```

---

## Nits

### 16. Inconsistent `--data-dir` type vs `--model-path` type

```python
parser.add_argument("--data-dir", type=str, default="./data")
parser.add_argument("--model-path", type=pathlib.Path, default=DEFAULT_MODEL_PATH)
```

`data-dir` is `str`, `model-path` is `pathlib.Path`. Both are paths — use `pathlib.Path` for both.

### 17. Unused import left on the table: `Subset`

```python
from torch.utils.data import DataLoader, Subset
```

`Subset` is imported at the top level but only used as a base class for `BinarySubset`. This is technically "used" (inheritance), so it's correct. But if you ever refactored `BinarySubset` to not inherit from `Subset`, the import would go stale. No action needed — just noting it's worth watching.

### 18. `os.cpu_count()` import could be `os.process_cpu_count()` on Python 3.13+

Python 3.13 added `os.process_cpu_count()` which respects CPU affinity and cgroup limits (Docker, Kubernetes). `os.cpu_count()` returns the total physical count, which may be much higher than what the process is allowed to use. Since the project requires Python 3.12+, this isn't available yet, but worth upgrading to when the minimum version bumps.

### 19. Consider `torch.amp` (automatic mixed precision) for GPU training

For GPU training, wrapping the forward pass in `torch.amp.autocast("cuda")` and using `GradScaler` can roughly halve training time and memory usage on modern NVIDIA GPUs. Overkill for a learning project, but a good "next step" to mention in the README.

---

## What's Improved Since Round 1

- **`dataset.targets` instead of `_labels`** — correct public API, no fallback to full-dataset iteration.
- **`BinarySubset` at module level** — picklable, testable, no closure capture.
- **`SCRIPT_DIR`-based model path** — works correctly regardless of cwd.
- **Input validation in `predict()`** — clear error messages instead of tracebacks.
- **`CosineAnnealingLR`** — proper learning rate decay over epochs.
- **Reproducibility via `--seed`** — `manual_seed` + `cuda.manual_seed_all`.
- **Dynamic `num_workers`** — adapts to the machine, capped at 4.
- **`IMAGENET_MEAN` / `IMAGENET_STD` constants** — single source of truth.
- **Full type hints** — every function has parameter and return types.
- **`.gitignore`** — prevents committing 5 GB of data.
- **`[project.scripts]`** — cleaner UX with `uv run neuralnet`.
- **`[tool.ruff]`** — linter configured and ready.
- **README** — no longer references fragile line numbers; all new features documented.

## Overall Assessment

**Ship-ready for a learning project.** The high-severity items (#1–#5) are worth fixing before sharing with others. The rest are "nice to have" improvements. Code quality is above average for this kind of project — the architecture is sound, the README is excellent, and the common pitfalls (class imbalance, `weights_only=True`, frozen layers) are handled correctly.
