"""AIML-501 Artifact 10: speed and size measurements for the decision matrix.
Measures (on CPU) model size and single-input inference latency for vision and NLP
architectures, and accuracy, training time and prediction latency for tabular models.
Latency does not depend on the weight values, so vision/NLP models are built with random
weights (no download needed). Accuracy for those models is taken from published sources.
Run: python benchmark_models.py"""
import json, time, platform, statistics as st
import numpy as np, torch, torchvision, transformers
from transformers import BertConfig, BertModel, DistilBertConfig, DistilBertModel
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 42
torch.manual_seed(SEED); torch.set_num_threads(2)
out = {"env": {"python": platform.python_version(), "torch": torch.__version__, "torchvision": torchvision.__version__,
               "transformers": transformers.__version__, "cpu_threads": torch.get_num_threads(), "machine": platform.machine()}}

def latency_ms(fn, warm=5, runs=30):
    for _ in range(warm): fn()
    t = []
    for _ in range(runs):
        s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
    return st.median(t)

# ---- Vision: batch of 1 image, 224 x 224 ----
vis = {}
x = torch.randn(1, 3, 224, 224)
for name, ctor in [("MobileNetV3-Large", torchvision.models.mobilenet_v3_large), ("EfficientNet-B0", torchvision.models.efficientnet_b0),
                   ("ResNet-50", torchvision.models.resnet50), ("ViT-B/16", torchvision.models.vit_b_16)]:
    m = ctor(weights=None).eval()
    p = sum(q.numel() for q in m.parameters())
    with torch.inference_mode():
        ms = latency_ms(lambda: m(x))
    vis[name] = {"params_m": p / 1e6, "size_mb_fp32": p * 4 / 1e6, "latency_ms": ms}
    print(f"{name:<18} params {p/1e6:6.1f}M  fp32 {p*4/1e6:6.1f} MB  latency {ms:7.1f} ms")
out["vision"] = vis

# ---- NLP: one sentence of 128 tokens ----
nlp = {}
ids = torch.randint(1000, 20000, (1, 128)); mask = torch.ones_like(ids)
for name, model in [("BERT-base", BertModel(BertConfig())), ("DistilBERT", DistilBertModel(DistilBertConfig()))]:
    model.eval(); p = sum(q.numel() for q in model.parameters())
    with torch.inference_mode():
        ms = latency_ms(lambda: model(input_ids=ids, attention_mask=mask))
    nlp[name] = {"params_m": p / 1e6, "size_mb_fp32": p * 4 / 1e6, "latency_ms": ms}
    print(f"{name:<18} params {p/1e6:6.1f}M  fp32 {p*4/1e6:6.1f} MB  latency {ms:7.1f} ms")
nlp["Llama 3.1 8B"] = {"params_m": 8030, "size_gb_bf16_estimate": 8.03e9 * 2 / 1e9, "latency_ms": None}
out["nlp"] = nlp

# ---- Tabular ----
tab = {}
X, y = load_breast_cancer(return_X_y=True)
Xs, ys = make_classification(n_samples=100_000, n_features=50, n_informative=20, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = {
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=2),
    "XGBoost": lambda: XGBClassifier(n_estimators=200, random_state=SEED, n_jobs=2, verbosity=0),
    "LightGBM": lambda: LGBMClassifier(n_estimators=200, random_state=SEED, n_jobs=2, verbose=-1),
}
for name, mk in models.items():
    acc = cross_val_score(mk(), X, y, cv=cv, scoring="accuracy")
    m = mk(); s = time.perf_counter(); m.fit(Xs, ys); fit_s = time.perf_counter() - s
    row = Xs[:1]
    ms = latency_ms(lambda: m.predict(row))
    tab[name] = {"cv_acc_mean": float(acc.mean()), "cv_acc_std": float(acc.std()), "fit_100k_s": fit_s, "latency_ms": ms}
    print(f"{name:<18} CV acc {acc.mean():.3f} ± {acc.std():.3f}  fit 100k rows {fit_s:6.2f} s  predict 1 row {ms:6.2f} ms")
out["tabular"] = tab
json.dump(out, open("benchmark_results.json", "w"), indent=2)
print(json.dumps(out["env"]))
