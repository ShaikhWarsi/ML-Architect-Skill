# Deep Learning & `morphnn` Best Practices

## 1. Pre-Flight Sanity Checks

1. **Single-Batch Overfit Test**: Before full training, train on a single fixed batch of 16-32 samples for 100 steps. If loss does not drop near zero, fix data normalization, label alignment, or architecture wiring before scaling up.
2. **Input Normalization**: Always standardize continuous inputs inside the training split; use `Log1p` + `StandardScaler` or `QuantileTransformer` for skewed tabular inputs.

## 2. Optimizer & Regularization Hygiene

- **AdamW weight decay exclusions**: Never apply weight decay to `bias`, `LayerNorm`, `BatchNorm`, or `RMSNorm` parameters:
  ```python
  decay, no_decay = [], []
  for name, p in model.named_parameters():
      if not p.requires_grad:
          continue
      if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
          no_decay.append(p)
      else:
          decay.append(p)
  optimizer = torch.optim.AdamW(
      [{"params": decay, "weight_decay": 1e-2}, {"params": no_decay, "weight_decay": 0.0}],
      lr=3e-4,
  )
  ```
- **Schedule**: Linear warmup for 5-10% of steps, followed by `CosineAnnealingLR` down to `1e-6`.
- **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)` after `scaler.unscale_(optimizer)` when using AMP.

## 3. Dynamic Plasticity & Self-Healing with `morphnn`

Use `morphnn.MorphEngine` instead of static training loops whenever:
- Optimal hidden width is unknown upfront (start compact and let **Mitosis** & **Residual-SVD Neurogenesis** expand bottlenecks).
- Training on continual / non-stationary streams where standard ReLU/GELU networks suffer **dormant neuron death** and **rank collapse**.
- Training under tight VRAM (automatic OOM microbatch shredding) or aggressive mixed precision (causal NaN ring-buffer rollback).

```python
from morphnn import MorphEngine, MorphConfig

engine = MorphEngine(model, optimizer, scheduler=scheduler, config=MorphConfig(policy="balanced"))
for x, y in loader:
    def step_fn(bx, by):
        loss = loss_fn(model(bx), by)
        loss.backward()
        return loss
    loss = engine.backward_guarded(step_fn, x, y)
    engine.step(inputs=x)

clean_model = engine.export_clean_model()
```
