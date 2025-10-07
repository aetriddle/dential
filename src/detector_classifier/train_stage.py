import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .datasets_dentex_converted import DentexConvertedDataset, collate
from .model import DentexHierModel

def make_loader(multitask_json, images_dir, stage, bs, aug):
    ds = DentexConvertedDataset(
        json_path=multitask_json,
        images_dir=images_dir,
        stage=stage,
        augment=aug,
    )
    return DataLoader(ds, batch_size=bs, shuffle=True, num_workers=6, pin_memory=True, collate_fn=collate), ds.num_diseases

def train_with_converted(
    subset_dir: str,      # e.g. yolo_data/quadrant-enumeration-disease
    images_dir: str,      # e.g. data/DENTEX/quadrant-enumeration-disease/xrays
    batch_size: int = 2,
    max_epochs=(5,5,20),
    lr: float = 1e-4,
    out: str = "runs/hier"
):
    mt = f"{subset_dir}/multitask"
    train_loader, C = make_loader(f"{mt}/train.json", images_dir, stage="D3", bs=batch_size, aug=True)
    val_loader, _   = make_loader(f"{mt}/val.json",   images_dir, stage="D3", bs=batch_size, aug=False)

    model = DentexHierModel(num_diseases=C, lr=lr)
    trainer = pl.Trainer(max_epochs=max_epochs[2], default_root_dir=out, precision="16-mixed", gradient_clip_val=1.0)
    trainer.fit(model, train_loader, val_loader)
    return model
