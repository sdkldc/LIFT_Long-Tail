from torchvision.datasets import CIFAR10 as TVCIFAR10
import torch

class CIFAR10(TVCIFAR10):
    """
    trainer에서 기대하는 인터페이스에 맞춘 CIFAR-10 래퍼:
    - __init__(root, split="train", transform=..., target_transform=...)
    - 속성: classnames, num_classes, labels(torch.LongTensor), cls_num_list(list[int])
    """
    def __init__(self, root, split="train", transform=None, target_transform=None, download=None):
        train = str(split).lower() in ("train", "training")
        # download 자동 처리: 먼저 False로 시도 후 실패하면 True로 재시도
        if download is None:
            try:
                super().__init__(root=root, train=train, transform=transform,
                                 target_transform=target_transform, download=False)
            except Exception:
                super().__init__(root=root, train=train, transform=transform,
                                 target_transform=target_transform, download=True)
        else:
            super().__init__(root=root, train=train, transform=transform,
                             target_transform=target_transform, download=bool(download))

        # 메타 정보 부착
        self.classnames = list(getattr(self, "classes", []))
        self.num_classes = len(self.classnames)
        labels = torch.as_tensor(getattr(self, "targets", []), dtype=torch.long)
        self.labels = labels
        self.cls_num_list = torch.bincount(labels, minlength=self.num_classes).tolist()