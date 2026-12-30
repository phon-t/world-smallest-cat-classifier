import io
import os
import glob
import time
import torch
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torchvision.datasets as datasets
from torchvision.transforms import functional as TF

def resize_img(img: Image.Image, size: int) -> np.ndarray:
    img = img.convert('RGB')
    # Center-crop to square? Or direct resize (like Divam's hot dog)?
    # Let's check direct resize (matching standard ToTensor + Resize((size, size)))
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img, dtype=np.uint8)

def prep_oxford_pet():
    print("Preparing Oxford-IIIT Pet...")
    t0 = time.time()
    for split in ['trainval', 'test']:
        ds = datasets.OxfordIIITPet('data', split=split, target_types='binary-category', download=False)
        # Note: in torchvision OxfordIIITPet binary-category: 0 = Cat, 1 = Dog! Let's verify!
        imgs32, imgs64, labels = [], [], []
        for i in range(len(ds)):
            img, y = ds[i]
            imgs32.append(resize_img(img, 32))
            imgs64.append(resize_img(img, 64))
            labels.append(y)
        # Verify label mapping from image filenames
        cat_count = sum(1 for f in ds._images if os.path.basename(f)[0].isupper())
        zero_count = sum(1 for y in labels if y == 0)
        print(f"  OxfordPet {split}: total={len(labels)}, uppercase(cat)={cat_count}, y==0={zero_count}")
        # Convert to is_cat: 1 = Cat, 0 = Dog
        is_cat = np.array([1 if y == 0 else 0 for y in labels], dtype=np.uint8)
        # Sanity check first 5
        for i in range(5):
            fn = os.path.basename(ds._images[i])
            assert (fn[0].isupper()) == (is_cat[i] == 1), f"Label mismatch: {fn} vs {is_cat[i]}"
        torch.save({
            'x32': torch.from_numpy(np.stack(imgs32)).permute(0, 3, 1, 2),
            'x64': torch.from_numpy(np.stack(imgs64)).permute(0, 3, 1, 2),
            'y': torch.from_numpy(is_cat),
        }, f'data/cache_oxford_{split}.pt')
    print(f"  Done Oxford-IIIT Pet in {time.time()-t0:.1f}s")

def prep_imagenette():
    print("Preparing ImageNette...")
    t0 = time.time()
    base = 'data/imagenette/imagenette2-320'
    for split in ['train', 'val']:
        split_dir = os.path.join(base, split)
        classes = sorted(os.listdir(split_dir))
        imgs32, imgs64, cls_ids = [], [], []
        for ci, c in enumerate(classes):
            for p in sorted(glob.glob(os.path.join(split_dir, c, '*'))):
                try:
                    with Image.open(p) as img:
                        imgs32.append(resize_img(img, 32))
                        imgs64.append(resize_img(img, 64))
                        cls_ids.append(ci)
                except Exception:
                    pass
        print(f"  ImageNette {split}: {len(cls_ids)} images across {len(classes)} classes ({classes})")
        torch.save({
            'x32': torch.from_numpy(np.stack(imgs32)).permute(0, 3, 1, 2),
            'x64': torch.from_numpy(np.stack(imgs64)).permute(0, 3, 1, 2),
            'cls': torch.tensor(cls_ids, dtype=torch.uint8),
            'classes': classes,
        }, f'data/cache_imagenette_{split}.pt')
    print(f"  Done ImageNette in {time.time()-t0:.1f}s")

def prep_cats_vs_dogs():
    print("Preparing Microsoft Cats vs Dogs...")
    t0 = time.time()
    imgs32, imgs64, labels = [], [], []
    for pf in ['data/cats_vs_dogs/0.parquet', 'data/cats_vs_dogs/1.parquet']:
        table = pq.read_table(pf)
        # Check schema
        print(f"  {pf}: rows={len(table)}, cols={table.column_names}")
        img_col = table['image'].to_pylist()
        lbl_col = table['labels'].to_pylist()
        for im_dict, y in zip(img_col, lbl_col):
            try:
                raw = im_dict['bytes'] if isinstance(im_dict, dict) else im_dict
                with Image.open(io.BytesIO(raw)) as img:
                    imgs32.append(resize_img(img, 32))
                    imgs64.append(resize_img(img, 64))
                    labels.append(y)
            except Exception:
                pass
    # In microsoft/cats_vs_dogs: label 0 = cat, label 1 = dog! Let's save raw labels and check!
    labels_np = np.array(labels, dtype=np.uint8)
    print(f"  CatsVsDogs total={len(labels_np)}, label0={(labels_np==0).sum()}, label1={(labels_np==1).sum()}")
    torch.save({
        'x32': torch.from_numpy(np.stack(imgs32)).permute(0, 3, 1, 2),
        'x64': torch.from_numpy(np.stack(imgs64)).permute(0, 3, 1, 2),
        'raw_label': torch.from_numpy(labels_np),
    }, 'data/cache_cats_vs_dogs.pt')
    print(f"  Done Cats vs Dogs in {time.time()-t0:.1f}s")

if __name__ == '__main__':
    prep_oxford_pet()
    prep_imagenette()
    prep_cats_vs_dogs()
