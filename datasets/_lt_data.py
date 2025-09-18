import os
from collections import defaultdict
from PIL import Image
from torch.utils.data import Dataset


class LT_Dataset(Dataset):
    split_txt = {"train": None, "val": None, "test": None}
    
    def __init__(self, root, split="train", transform=None):
        self.img_path = []
        self.labels = []
        self.transform = transform
        self.root = root
        self.split = split

        # Prepare candidate dataset bases to resolve relative paths robustly.
        def _gather_bases(root_dir):
            bases = []
            def _add(p):
                if p and os.path.isdir(p) and p not in bases:
                    bases.append(p)
            _add(root_dir)
            tf_root = os.path.join(root_dir, "torch_image_folder")
            _add(tf_root)
            # Search a bit for an 'ImageDataset' container
            for start in [root_dir, tf_root]:
                if not os.path.isdir(start):
                    continue
                for dirpath, dirnames, _ in os.walk(start):
                    if "ImageDataset" in dirnames:
                        _add(os.path.join(dirpath, "ImageDataset"))
                        break
            return bases

        self._bases = _gather_bases(root)

        # Read split file and construct robust image paths.
        split_file = self.split_txt[split]
        with open(split_file) as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                rel_path, label_str = parts[0], parts[1]

                def _try_ext_variants(path_in):
                    # If exact path exists, return
                    if os.path.exists(path_in):
                        return path_in
                    base, ext = os.path.splitext(path_in)
                    # Try common extensions
                    ordered_exts = []
                    if ext:
                        ordered_exts.append(ext)
                    ordered_exts += [".JPEG", ".jpeg", ".jpg", ".png"]
                    seen = set()
                    for e in ordered_exts:
                        if e in seen:
                            continue
                        seen.add(e)
                        cand = base + e
                        if os.path.exists(cand):
                            return cand
                    return path_in

                # Resolve to a full path
                full_path = None
                if os.path.isabs(rel_path):
                    full_path = _try_ext_variants(rel_path)
                else:
                    # Try bases with the given rel_path
                    for b in self._bases:
                        cand = os.path.join(b, rel_path)
                        cand = _try_ext_variants(cand)
                        if os.path.exists(cand):
                            full_path = cand
                            break

                    # If still not found, try numeric-label directories:
                    # e.g., <base>/<split>/<label>/<basename>
                    if full_path is None or not os.path.exists(full_path):
                        basename = os.path.basename(rel_path)
                        split_cands = [self.split]
                        if self.split == "val":
                            split_cands.append("test")
                        elif self.split == "test":
                            split_cands.append("val")
                        for b in self._bases:
                            for split_dir in split_cands:
                                cand = os.path.join(b, split_dir, str(label_str), basename)
                                cand = _try_ext_variants(cand)
                                if os.path.exists(cand):
                                    full_path = cand
                                    break
                            if full_path is not None and os.path.exists(full_path):
                                break

                # Fall back to constructed path under first base even if missing
                if full_path is None:
                    base0 = self._bases[0] if self._bases else root
                    full_path = os.path.join(base0, rel_path)

                self.img_path.append(full_path)
                self.labels.append(int(label_str))
    
        self.cls_num_list = self.get_cls_num_list()
        self.num_classes = len(self.cls_num_list)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        path = self.img_path[index]
        label = self.labels[index]

        with open(path, 'rb') as f:
            image = Image.open(f).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)

        return image, label
    
    def get_cls_num_list(self):
        counter = defaultdict(int)
        for label in self.labels:
            counter[label] += 1
        labels = list(counter.keys())
        labels.sort()
        cls_num_list = [counter[label] for label in labels]
        return cls_num_list
