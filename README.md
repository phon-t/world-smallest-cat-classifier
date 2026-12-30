# World's Smallest Cat Classifier (244 Bytes of Python, Weights Included)

> **91.56% balanced accuracy** on Cat vs. Dog + Wildlife (**97.15% AUC**) and **90.63% general balanced accuracy** (Cat vs. Dogs + Wildlife + all 10 ImageNette object/scene classes) in **244 bytes** of pure printable-ASCII Python — **154 bytes smaller** than the 398-byte Hot Dog classifier.

**▶ Live demo:** https://phon-t.github.io/world-smallest-cat-classifier/

```python
from torch import*
for k in tensor([c//i%3-1 for c in b"IWJdY8f*NI$68V<JSE!3J<]*GOG)gHLjmQOGSC](hWC,dlCbBMM0KXb:D@5&O/VEUL*lLjmd;-p:f7J?VkQ6$LlQ"for i in(1,3,9,27)][1:]).view(-1,3,3,3).split(3):X=max_pool2d(conv2d(X,k/3,None,1,1),2).sin()
p=X>0
```

## Bundle Contents

- `RESEARCH_REPORT.md` — Full technical report covering every experiment, ablation, ceiling check, architecture/bit-width Pareto table, and base-3 ASCII packing proof.
- `models/`
  - `cat_classifier.py` — **Final 244-byte champion** (zero warnings in Python 3.12, zero escapes, 100% printable ASCII).
  - `cat_classifier_243b_compact.py` — **243-byte** variant (same weights, `1for` without space).
  - `cat_classifier_242b_prepolish.py` — Earlier 243-byte checkpoint prior to full-train CD validation-loss polish.
  - `final_champ.pt`, `final_242b.pt`, `champ_242b.pt` — PyTorch checkpoints with raw ternary weight tensors and eval dicts.
  - `teacher_soft_general.pt` — Cached soft probabilities from the 99%-accurate Teacher CNN used for distillation.
- `predict_cat.py` — Standalone CLI script to classify any image file (`python predict_cat.py photo.jpg`).
- `demo/`
  - `cat_classifier_demo.html` — Self-contained interactive browser demo running the exact 244-byte model in pure JS (upload any photo or test 6 unseen held-out samples).
  - `demo_samples.json` — Held-out test sample images & reference PyTorch logits.
- `experiments/` — Every exploration, training, QAT sweep, ablation, and verification script used during research (`baseline_cifar.py`, `prep_datasets.py`, `explore_archs.py`, `probe_ceiling.py`, `test_improvements.py`, `explore_afhq.py`, `qat_sweep.py`, `train_teacher_and_sweep.py`, `train_champion.py`, `train_ste_242b.py`, `train_best_242b.py`, `polish_and_pack.py`).
- `logs/` — Raw experiment output logs from all training and sweep runs.

## Quick Start

```bash
pip install torch pillow numpy
python predict_cat.py path/to/your_cat.jpg
```

Or open `demo/cat_classifier_demo.html` directly in any web browser (no Python or server required!).
