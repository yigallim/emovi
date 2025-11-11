import os
from .constant import EMOTION_TO_IDX, VALID_CLASS_NAMES, IMG_EXTS
from typing import Tuple, List
from torch.utils.data import Dataset
from PIL import Image
from typing import Optional, Union, Tuple

def _cap_for_split(
    debug_limit: Union[int, Tuple[int, int, int], None],
    split: str
) -> Optional[int]:
    if debug_limit is None:
        return None
    if isinstance(debug_limit, (tuple, list)):
        if len(debug_limit) != 3:
            raise ValueError("DEBUG_LIMIT tuple must have exactly 3 elements: (train_cap, valid_cap, test_cap)")
        idx = {"train": 0, "valid": 1, "test": 2}.get(split.lower())
        if idx is None:
            raise ValueError(f"Unknown split '{split}' for debug_limit mapping")
        cap = debug_limit[idx]
    else:
        cap = debug_limit
    if cap in (None, 0):
        return None
    return max(1, int(cap))

class FolderSplitEmotionDataset(Dataset):
    def __init__(
        self,
        dataset_root: str,
        split: str,
        transform=None,
        debug: bool = False,
        debug_limit: Optional[int] = None,
    ):
        self.dataset_root = dataset_root
        self.split = split.lower()
        self.transform = transform
        self.debug = debug
        self.debug_limit: Optional[int] = None if debug_limit in (None, 0) else max(1, int(debug_limit))
        self.samples: List[Tuple[str, int]] = []

        split_dir = os.path.join(dataset_root, self.split)
        if not os.path.isdir(split_dir):
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        for class_name in os.listdir(split_dir):
            cls_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(cls_dir):
                continue

            key = class_name.strip().lower()
            if key not in VALID_CLASS_NAMES:
                continue

            label = EMOTION_TO_IDX[key]

            files = [
                os.path.join(cls_dir, fname)
                for fname in os.listdir(cls_dir)
                if fname.lower().endswith(IMG_EXTS)
            ]
            files.sort()

            if self.debug and self.debug_limit is not None:
                files = files[: self.debug_limit]

            for path in files:
                self.samples.append((path, label))

        if len(self.samples) == 0:
            raise ValueError(f"No images found under {split_dir} with classes {sorted(VALID_CLASS_NAMES)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def build_dataset_splits(
    root_dir: str,
    train_tf=None,
    eval_tf=None,
    debug: bool = False,
    debug_limit: Union[int, Tuple[int, int, int], None] = None
):
    if train_tf is None or eval_tf is None:
        try:
            from utils.transforms import train_transforms, eval_transforms
        except ImportError:
            train_transforms = eval_transforms = None
        if train_tf is None:
            train_tf = train_transforms
        if eval_tf is None:
            eval_tf = eval_transforms

    train_cap = _cap_for_split(debug_limit, "train")
    valid_cap = _cap_for_split(debug_limit, "valid")
    test_cap  = _cap_for_split(debug_limit, "test")

    train = FolderSplitEmotionDataset(
        root_dir, "train", transform=train_tf, debug=debug, debug_limit=train_cap
    )
    valid = FolderSplitEmotionDataset(
        root_dir, "valid", transform=eval_tf, debug=debug, debug_limit=valid_cap
    )
    test  = FolderSplitEmotionDataset(
        root_dir, "test",  transform=eval_tf, debug=debug, debug_limit=test_cap
    )
    return train, valid, test