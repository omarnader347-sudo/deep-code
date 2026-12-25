# How this part relates to the other seven

## Where it sits

```
role 7 page  →  [ THIS REPOSITORY ]  →  role 4 (brand model)  →  role 1 (weights)
                  src/app.py          →  role 3 (price model)
                       │
                       ▼
                  JSON: brand, confidence, price, error_pct
```

## What it depends on

- **Role 4's** brand architecture and checkpoint: built here as
  `efficientnet_b0(weights=None)` with the head replaced, then filled from
  `best_effnet_b0.pth`.
- **Role 3's** `CarPriceNet` in `src/core/common.py`, imported directly, plus its
  checkpoint and the vocabulary, statistics and `ym`/`ys` stored inside it.
- **Role 2's** `transform()`, used at inference in its evaluation branch.
- **`src/core/paths.py`**, which is this repository's file and decides where every
  other file is found.

## What depends on it

- **The user** — the only role whose output a person actually sees.
- **Role 8** documents the endpoint contract and the demo; the shapes in
  `docs/PIPELINE.md` are this repository's contract.
- **Role 6** owns the meaning of `error_pct`, which this repository returns
  unchanged.

## Boundaries

- **With role 6.** They define what `error_pct` means; you return it. Do not
  replace a constant with an invented interval, and do not drop the field to avoid
  explaining it.
- **With role 3 and 4.** They own the models. You own how a request becomes
  tensors and how a scalar becomes EGP. If a request is malformed, that is yours;
  if a prediction is wrong, that is theirs.
- **With role 8.** They describe the system; you make it run. If the report says
  "listens on 127.0.0.1:8000", the launcher must actually do that. It does: the
  `__main__` block at the end of `src/app.py` starts uvicorn, verified against a
  live server (see `README.md` section 3.2).

## The one duplication to watch

`brand_transform` in `src/app.py` is a hand-copy of the brand model's evaluation
transform in `train_brand.py`. If one changes and the other does not, the served
model silently sees a different input distribution from the one it was validated
on. Nothing in the project catches this automatically; it is caught by a person
reading both files.
