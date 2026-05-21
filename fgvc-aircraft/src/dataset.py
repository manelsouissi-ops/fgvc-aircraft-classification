import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from .transforms import get_transforms


class AircraftFamilyDataset(Dataset):
    """FGVC-Aircraft family-level classification dataset.

    Crops each image to its bounding box before applying transforms.
    """

    def __init__(self, data_root: str, split: str = "train", transform=None):
        assert split in {"train", "val", "test", "trainval"}, f"Unknown split: {split}"
        self.images_dir = os.path.join(data_root, "images")
        self.transform   = transform

        # ── families (class list) ──────────────────────────────────────────
        families_file = os.path.join(data_root, "families.txt")
        with open(families_file, "r") as f:
            families = [ln.strip() for ln in f if ln.strip()]
        self.classes      = families
        self.class_to_idx = {c: i for i, c in enumerate(families)}
        self.idx_to_class = {i: c for c, i in self.class_to_idx.items()}

        # ── bounding boxes ─────────────────────────────────────────────────
        self.bboxes: dict[str, tuple[int, int, int, int]] = {}
        bbox_file = os.path.join(data_root, "images_box.txt")
        with open(bbox_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    img_id = parts[0]
                    self.bboxes[img_id] = (
                        int(parts[1]), int(parts[2]),
                        int(parts[3]), int(parts[4]),
                    )

        # ── split file ─────────────────────────────────────────────────────
        split_files = {
            "train":    "images_family_train.txt",
            "val":      "images_family_val.txt",
            "test":     "images_family_test.txt",
            "trainval": "images_family_trainval.txt",
        }
        split_file = os.path.join(data_root, split_files[split])
        self.samples: list[tuple[str, int]] = []
        with open(split_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                img_id, label_name = line.split(" ", 1)
                self.samples.append((img_id, self.class_to_idx[label_name]))

    # ── Dataset interface ──────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_id, label = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_id + ".jpg")

        image = Image.open(img_path).convert("RGB")

        if img_id in self.bboxes:
            x1, y1, x2, y2 = self.bboxes[img_id]
            image = image.crop((x1, y1, x2, y2))

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_raw(self, idx: int):
        """Return (PIL Image cropped, label) without transforms — for visualisation."""
        img_id, label = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_id + ".jpg")
        image = Image.open(img_path).convert("RGB")
        if img_id in self.bboxes:
            x1, y1, x2, y2 = self.bboxes[img_id]
            image = image.crop((x1, y1, x2, y2))
        return image, label

    def get_uncropped(self, idx: int):
        """Return (PIL Image full, label) without crop — for EDA comparison."""
        img_id, label = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_id + ".jpg")
        return Image.open(img_path).convert("RGB"), label


# ── Factory ────────────────────────────────────────────────────────────────

def get_dataloaders(
    data_root: str,
    batch_size: int = 32,
    num_workers: int = 0,
    img_size: int = 224,
):
    """Return (train_loader, val_loader, test_loader, classes, class_to_idx)."""
    tfms = get_transforms(img_size)

    train_ds = AircraftFamilyDataset(data_root, "train", tfms["train"])
    val_ds   = AircraftFamilyDataset(data_root, "val",   tfms["val"])
    test_ds  = AircraftFamilyDataset(data_root, "test",  tfms["test"])

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader, train_ds.classes, train_ds.class_to_idx
