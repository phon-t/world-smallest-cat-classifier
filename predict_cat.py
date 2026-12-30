"""Run the 244-byte Cat Classifier on any image file."""
import os, sys, torch, numpy as np
from PIL import Image

def classify(image_path: str):
    img = Image.open(image_path).convert('RGB').resize((32, 32), Image.LANCZOS)
    X = torch.from_numpy(np.array(img, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0) / 255.0
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in [os.path.join(here, 'models', 'cat_classifier.py'), os.path.join(here, 'cat_classifier.py')]:
        if os.path.exists(cand):
            code = open(cand, 'r', encoding='ascii').read()
            break
    ns = {'X': X}
    exec(code, ns)
    is_cat = bool(ns['p'].item())
    score = float(ns['X'].item())
    print(f"{image_path} -> {'CAT' if is_cat else 'NOT CAT'} (score={score:+.4f}, code={len(code)} bytes)")
    return is_cat, score

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python predict_cat.py <image1> [image2 ...]')
        sys.exit(1)
    for path in sys.argv[1:]:
        classify(path)
