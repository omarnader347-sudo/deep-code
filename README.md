# CarVision — Role 7: Inference Pipeline and Demo

تطوير خط الاستدلال أو واجهة العرض.

The running system: a FastAPI service that loads two models once and answers four
endpoints, and one static page that uses three of them. This repository is the demo
you will run in front of the examiner, and every response below was measured
against a live server, not assumed.

---

## ملخص سريع

- أربع endpoints: `/` (الصفحة)، `/options` (الماركات والموديلات والقوائم)، `/detect-brand` (صورة → ماركة + ثقة)، `/predict` (صورة + 7 حقول → سعر + `error_pct`).
- التشغيل: `python src/app.py` (أو `python src\app.py` على ويندوز) — والملف بينتهي ببلوك `__main__` بينادي `uvicorn.run`. من غيره الملف بيتعمله import وبيخرج من غير سيرفر.
- متحقق منه على سيرفر حقيقي: `/` رجّع **HTTP 200 و7,260 بايت**، `/options` رجّع **57 ماركة**، `/predict` رجّع `{"price":1926000.0,"error_pct":20.8}`، وماركة غلط رجّعت **400**.
- `error_pct` ثابت: ده `val_mape` بتاع الـcheckpoint (20.7558 → 20.8) و**مش** خطأ التنبؤ ده.

---

## 1. Who owns this part

| Owns | Does not own |
|---|---|
| `src/app.py`: the four endpoints, validation, encoding, response shapes | the models (roles 3 and 4) |
| `frontend/index.html`: the page and the requests it makes | the meaning of `error_pct` (role 6) |
| model loading, device selection, the brand-name bridge, the launcher | the accuracy of what the models return (role 6) |
| how a request becomes tensors and how a scalar becomes EGP | the training or the data (roles 1, 2, 5) |
| the demo: how to start it and what to click | the report (role 8) |

## 2. What is in this repository

| File | What it is |
|---|---|
| `README.md` | this document |
| `RELATION.md` | how the service sits between the models and the user |
| `PUSH.md` | how to publish this repository |
| `src/app.py` | the whole backend — 266 lines: 4 endpoints, 2 models, and the 3-line launcher |
| `src/core/common.py` | `CarPriceNet` and the transforms the service imports |
| `src/core/paths.py` | path resolution, so the service runs from any directory |
| `frontend/index.html` | the entire UI — 441 lines, no framework, no build step, no CDN |
| `requirements.txt` | pinned dependencies |
| `run_app.sh`, `run_app.bat` | one-line launchers for macOS/Linux and Windows |
| `scripts/verify_install.py` | four checks: dependencies, checkpoints, images, live API |
| `docs/PIPELINE.md` | the end-to-end walkthrough with the exact shapes at every step |

## 3. How to run it

```bash
pip install -r requirements.txt
python src/app.py
```

```
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Then open <http://127.0.0.1:8000>. On Windows, `run_app.bat` (or
`python src\app.py`) does the same thing.

**Why the file ends with a launcher.** `src/app.py` defines `app = FastAPI()` and
the four routes, and then closes with:

```python
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
```

That block is what makes `python src/app.py` a server rather than an import. Without
it the file would define the app and exit, and every "start it with
`python src/app.py`" instruction in the project would be false. If you are asked
what uvicorn adds: FastAPI is the application, uvicorn is the ASGI server that
listens on the socket and calls it.

### 3.1 Check it without a browser

```bash
curl -i http://127.0.0.1:8000/                 # 200, text/html, 7,260 bytes
curl -s http://127.0.0.1:8000/options | head -c 200
curl -s -X POST http://127.0.0.1:8000/detect-brand -F "file=@car.jpg"
```

`scripts/verify_install.py` runs the same chain in-process with FastAPI's
`TestClient`, without starting a server, and exits non-zero if any check fails.

## 4. The four endpoints

| Method | Path | Input | Output |
|---|---|---|---|
| GET | `/` | — | `frontend/index.html` |
| GET | `/options` | — | `models` (brand → its models), `use_image`, `transmission`, `fuel`, `colour` |
| POST | `/detect-brand` | multipart, field `file` | `{"brand": str, "confidence": float}` |
| POST | `/predict` | multipart: `file` + `brand, model, year, mileage_km, transmission, fuel, colour` | `{"price": float, "error_pct": float}` |

### 4.1 Startup

```python
price_path = os.getenv("MODEL", os.path.join(BASE_DIR, "best_image.pth"))
price_ck = torch.load(price_path, map_location="cpu")
price_net = CarPriceNet(price_ck["sizes"], price_ck["use_image"])
price_net.load_state_dict(price_ck["state"]); price_net.eval()

brand_ck = torch.load(brand_checkpoint, map_location=DEVICE, weights_only=False)
brand_net = models.efficientnet_b0(weights=None)
brand_net.classifier[1] = nn.Linear(brand_net.classifier[1].in_features, len(brand_ck["classes"]))
brand_net.load_state_dict(brand_ck["model_state_dict"]); brand_net.to(DEVICE); brand_net.eval()
```

The architecture is **rebuilt from the checkpoint** (`sizes`, `use_image`,
`classes`), so a checkpoint can never be loaded into the wrong model. `MODEL` lets
you serve the metadata-only checkpoint instead, which is how role 3's baseline can
be demonstrated through the same page.

### 4.2 The brand-name bridge

The classifier knows 18 brands; the price model knows 57. They are joined by a
string:

```python
def normalize_brand(value):
    value = clean(value)
    return "".join(ch for ch in value if unicodedata.category(ch) != "Cf").strip()

brand_lookup = {normalize_brand(name): name for name in price_brands.keys()}
```

`Cf` is the Unicode "format" category — the invisible marks Arabic text carries.
Without this, the same brand coming from two sources would not compare equal. If the
detected brand is absent from the price vocabulary, `/detect-brand` returns **HTTP
500** rather than guessing.

### 4.3 The validation ladder

| Status | When |
|---|---|
| 400 | the uploaded bytes are not a readable image (`/detect-brand` and `/predict`) |
| 400 | the chosen brand is not in the price vocabulary |
| 400 | the chosen model does not belong to the chosen brand |
| 500 | the detected brand is missing from the price vocabulary |

### 4.4 Encoding and the price

```python
cat = [[price_ck["vocab"][c].get(v[c], 0) for c in CATS]]     # 0 = unknown
num = [[(v[c] - price_ck["stats"][c][0]) / price_ck["stats"][c][1] for c in NUMS]]
p = price_net(transform()(img).unsqueeze(0), cat, num).item()
price = round(math.exp(p * price_ck["ys"] + price_ck["ym"]), -3)   # nearest 1,000 EGP
```

`transform()` — the **evaluation** branch — is used for inference. If the transform
changes in `src/core/common.py`, the served model sees a different input
distribution from the one it was validated on, and nothing in the code catches that.

### 4.5 `error_pct`, exactly as implemented

```python
return {"price": round(predicted_price, -3), "error_pct": round(price_ck["val_mape"], 1)}
```

`error_pct` is the checkpoint's **stored validation MAPE** — 20.7558 for the image
arm, 20.1026 for the metadata-only arm — rounded to one decimal and returned
unchanged on every request. It is a property of the model, not of the prediction in
front of you: a 2019 car with 40,000 km and a 2007 car with 300,000 km both come
back with `20.8`.

This is documented, not fixed. Changing it would change what the API means, and a
per-prediction interval would have to be calibrated, which the project has not done.

## 5. Verified against a live server

Run with the shipped checkpoints in `models/`, started with `python src/app.py`:

| Request | Response |
|---|---|
| `GET /` | HTTP 200, `text/html`, **7,260 bytes** |
| `GET /options` | the `models` map and the three enum lists — **57 brands** in the vocabulary |
| `POST /detect-brand` | `{"brand":"بورش","confidence":12.8}` |
| `POST /predict` | `{"price":1926000.0,"error_pct":20.8}` — HTTP 200 |
| `POST /predict` with an unknown brand | `{"detail":"الماركة المختارة غير موجودة"}` — HTTP 400 |

Two honest notes about the table above. The `/detect-brand` call used a flat
synthetic 640×480 image, not a car, so the brand and the 12.8 % confidence are the
model's answer to noise — the point of that row is the response shape and the status
code, not the answer. And the `/predict` call used the first brand in the
checkpoint's vocabulary (افاتار / أفاتار 12, مانيوال, كهربائي, أسود) with year 2019
and 90,000 km; the price is what the network returns for that input, which is the
correct way to test the endpoint and not a claim about the model's accuracy.

A separate live run against a real photograph
(`datasets/brand_exterior_v2/val/شيفروليه/7344768/01.jpg`) returned
`{"brand":"شيفروليه","confidence":88.37}` and `{"price":2152000.0,"error_pct":20.8}`.
Its page byte count matched this run exactly, which is a useful cross-check on both.
That run is recorded in the project's `reports/TESTS.md`.

Also verified: the restructured app returns **byte-identical** JSON to the original
app for the same inputs, in separate processes (`reports/TESTS.md`, check 6), and
`scripts/verify_install.py` passes its four checks end to end.

## 6. Concepts you must be able to explain

- what FastAPI is, what ASGI is, and what uvicorn does that importing a module does
  not
- GET versus POST, and why an upload is POST
- `multipart/form-data`, and why `python-multipart` is a dependency
- why both models load at import time instead of per request
- the validation ladder, and why two different 400 messages exist for brand and
  model
- how a Python dict becomes a JSON response, and what `FileResponse` does
- why `torch.inference_mode()` wraps both forward passes
- the brand-name bridge: why a string match instead of a shared index, and what
  breaks when it fails

## 7. Questions you will probably be asked

**Q: What are the endpoints?**
Four. `/` serves the page, `/options` returns the dropdown contents out of the price
checkpoint, `/detect-brand` classifies a photo, `/predict` returns a price.

**Q: Where do the dropdown lists come from?**
`/options` reads `price_ck["vocab"]` and `price_ck["models"]`. They are not
hard-coded and not read from a CSV at runtime, so the form can never offer a value
the model cannot encode.

**Q: Why load the models at startup?**
The first request would otherwise pay a 15.7 MB read plus two `load_state_dict`
calls. The cost is paid once.

**Q: What happens if the brand is unknown?**
400, "الماركة المختارة غير موجودة". A brand that exists with a model that does not
belong to it is also 400, with a different message.

**Q: What returns 500?**
One case: the classifier returned a brand missing from the price vocabulary. Today
the 18 are a subset of the 57, so it does not happen in practice, but the branch
exists.

**Q: How are the two models connected?**
By brand string, not by index, because they were trained separately on different
label spaces. `normalize_brand()` strips Unicode format characters first.

**Q: Why is `error_pct` always the same number?**
It is the checkpoint's validation MAPE. It is not a per-prediction estimate, and the
API documentation says so rather than pretending otherwise.

**Q: Does it need a GPU?**
No. `DEVICE` is `cuda` if available, else `cpu`, per model. Everything works on CPU,
slower.

**Q: How do you start it?**
`python src/app.py`. The file's `__main__` block calls
`uvicorn.run(app, host="127.0.0.1", port=8000)`.

## 8. What is not in this repository

| Missing | How to obtain it |
|---|---|
| `models/best_image.pth` (1.86 MB) and `models/best_effnet_b0.pth` (15.7 MB) | the project's model release, or the lead's copy; both are required to start |
| `models/best_tabular.pth` (295 KB) | optional — set `MODEL` to serve the metadata-only arm |
| the 3,902 brand photographs | only needed by `verify_install.py`'s image check and for a real `/detect-brand` demo |

## 9. Known limitations

1. **`error_pct` is a constant**, not a per-prediction error.
2. **No authentication, no rate limiting, no deployment configuration.** It binds
   to localhost and is a demonstration, not a service.
3. **No input size limit** on the upload; a very large image is read into memory
   before PIL opens it.
4. **The page cannot be opened as a file** — it calls same-origin endpoints, so the
   API must be running.
5. **`brand_transform` duplicates the evaluation transform** from `train_brand.py`.
   Two copies of one rule, kept in sync by hand.
6. **The confidence shown is raw softmax**, never calibrated.
7. **The two vocabularies can diverge** (18 classifier brands against 57 price
   brands); the join is a string match, and a mismatch is a 500.

## 10. Future work

- Replace the constant `error_pct` with a calibrated interval, once role 6 has
  calibration data.
- Add an upload size limit and a request timeout.
- Move the page's transform constants into one shared module.
- Add a health endpoint that reports which checkpoints are loaded, so a demo failure
  is diagnosable in one request.

## 11. How to publish this repository

See `PUSH.md`. The repository name is `carvision-role-7-inference-pipeline`.
