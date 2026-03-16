# TRAIN

#!/usr/bin/env python3
"""Training Script - Loss & Metrics Included, Models Pasted in Cell Above"""

import os, sys, time, random, warnings, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, wandb, cv2
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast
from torch.cuda.amp import GradScaler
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from losses import HybridLossV2
from balanced_sampler import ClassBalancedBatchSampler

warnings.filterwarnings('ignore')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# ============================================================================
# LOSS FUNCTION
# ============================================================================

class RobustLoss(nn.Module):
    def __init__(self, num_classes=4, samples_per_cls=None, alpha=0.25, gamma=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, outputs, targets, phase='warmup'):
        # Handle dict output
        if isinstance(outputs, dict):
            main_out = outputs.get('final', outputs.get('output', None))
            if main_out is None:
                raise ValueError(f"Unknown output format: {outputs.keys()}")
        else:
            main_out = outputs
        
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Clamp targets to valid range [0, num_classes-1]
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        # If output is (B, 1, H, W), convert to (B, H, W) for binary classification
        if main_out.dim() == 4 and main_out.shape[1] == 1:
            main_out = main_out.squeeze(1)
            # Binary cross-entropy with logits
            targets_binary = (targets > 0).float()
            loss = F.binary_cross_entropy_with_logits(main_out.float(), targets_binary)
        else:
            # 4-class cross-entropy
            loss = F.cross_entropy(main_out, targets, reduction='mean')
        
        if torch.isnan(loss) or torch.isinf(loss):
            loss = torch.tensor(1.0, device=main_out.device, requires_grad=True)
        return torch.clamp(loss, min=0.0, max=10.0)

# ============================================================================
# METRICS
# ============================================================================

class DamageEvaluator:
    def compute_xview2(self, pred, gt):
        loc_gt = (gt > 0).astype(np.uint8)
        loc_pred = (pred > 0).astype(np.uint8)
        f1_loc = f1_score(loc_gt.flatten(), loc_pred.flatten(), average='binary')
        mask = gt > 0
        f1_cls = f1_score(gt[mask], pred[mask], labels=[1, 2, 3], average='macro', zero_division=0) if np.any(mask) else 0
        return 0.3 * f1_loc + 0.7 * f1_cls, f1_loc, f1_cls

# ============================================================================
# DATASET & TRANSFORMS
# ============================================================================

class Config:
    NUM_CLASSES = 4
    EPOCHS = 15
    WARMUP_EPOCHS = 5
    BATCH_SIZE = 2
    GRAD_ACCUM_STEPS = 2
    ENCODER_LR = 2.0e-4
    DECODER_LR = 1.0e-4
    MIN_LR = 1e-6
    WEIGHT_DECAY = 0.035
    GRAD_CLIP = 1.3
    IMG_SIZE = 512
    NUM_WORKERS = 4
    USE_AMP = True
    OUTPUT_DIR = '/kaggle/working/outputs'
    CHECKPOINT_DIR = '/kaggle/working/checkpoints'
    SEED = 42
    WANDB_PROJECT = 'disaster-change-detection'

class ProcessedDisasterDataset(Dataset):
    def __init__(self, meta_df, images_dir, masks_dir, transform=None):
        self.records = meta_df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transform = transform
        id_candidates = [c for c in meta_df.columns if c.lower() in ('id','sample_id','filename','stem','name','image_id')]
        self.id_col = id_candidates[0] if id_candidates else meta_df.columns[0]
    def __len__(self):
        return len(self.records)
    def _find_image(self, stem, suffix):
        candidates = [self.images_dir / f'{stem}_{suffix}.png', self.images_dir / f'{stem}_{suffix}.jpg', self.images_dir / f'{stem}_{suffix}_disaster.png', self.images_dir / f'{stem}.png']
        for p in candidates:
            if p.exists():
                return str(p)
        matches = list(self.images_dir.glob(f'{stem}*{suffix}*'))
        if matches:
            return str(matches[0])
        raise FileNotFoundError(f'No image for {stem} {suffix}')
    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        stem = Path(str(row[self.id_col])).stem
        pre_path = self._find_image(stem, 'pre')
        post_path = self._find_image(stem, 'post')
        mask_path = self.masks_dir / f'{stem}.png'
        pre_img = cv2.cvtColor(cv2.imread(pre_path), cv2.COLOR_BGR2RGB)
        post_img = cv2.cvtColor(cv2.imread(post_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros(pre_img.shape[:2], dtype=np.uint8)
        if mask.max() == 4:
            mask = np.clip(mask - 1, 0, 3).astype(np.uint8)
        else:
            mask = np.clip(mask, 0, 3).astype(np.uint8)
        if self.transform:
            t = self.transform(image=post_img, image0=pre_img, mask=mask)
            post_img, pre_img, mask = t['image'], t['image0'], t['mask'].long()
        else:
            pre_img = torch.from_numpy(pre_img.transpose(2,0,1)).float() / 255.0
            post_img = torch.from_numpy(post_img.transpose(2,0,1)).float() / 255.0
            mask = torch.from_numpy(mask).long()
        return {'pre': pre_img, 'post': post_img, 'label': mask}

def get_transforms(mode='train', norm_mean=[0.485, 0.456, 0.406], norm_std=[0.229, 0.224, 0.225]):
    common = [A.Resize(Config.IMG_SIZE, Config.IMG_SIZE), A.Normalize(mean=norm_mean, std=norm_std), ToTensorV2()]
    if mode == 'train':
        augs = [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Rotate(limit=15, p=0.5, border_mode=cv2.BORDER_CONSTANT, value=0), A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3)] + common
    else:
        augs = common
    return A.Compose(augs, additional_targets={'image0': 'image'})

class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler, epoch, device):
    model.train()
    loss_m = AverageMeter()
    phase = 'warmup' if epoch < Config.WARMUP_EPOCHS else 'finetune'
    pbar = tqdm(loader, desc=f'Epoch {epoch+1} [{phase}]')
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(pbar):
        pre = batch['pre'].to(device, non_blocking=True)
        post = batch['post'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True)
        if labels.dtype != torch.long:
            labels = labels.long()
        with autocast(device_type='cuda', enabled=Config.USE_AMP):
            outputs = model(pre, post)
            loss = criterion(outputs, labels, phase=phase)
            loss = loss / Config.GRAD_ACCUM_STEPS
        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss).backward()
        do_step = ((step + 1) % Config.GRAD_ACCUM_STEPS == 0) or ((step + 1) == len(loader))
        if do_step:
            try:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            except RuntimeError:
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                continue
        loss_m.update(loss.item() * Config.GRAD_ACCUM_STEPS, pre.size(0))
        pbar.set_postfix({'loss': f'{loss_m.avg:.4f}'})
    return loss_m.avg

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    loss_m = AverageMeter()
    all_preds, all_labels = [], []
    for batch in tqdm(loader, desc='Validation'):
        pre = batch['pre'].to(device)
        post = batch['post'].to(device)
        labels = batch['label'].to(device)
        with autocast(device_type='cuda', enabled=Config.USE_AMP):
            outputs = model(pre, post)
            loss = criterion(outputs, labels, phase='finetune')
        
        # Handle dict output
        if isinstance(outputs, dict):
            main_out = outputs.get('final', outputs.get('output', None))
        else:
            main_out = outputs
        
        # Convert to predictions
        if main_out.dim() == 4 and main_out.shape[1] == 1:
            # Binary output: threshold at 0
            preds = (main_out.squeeze(1) > 0).long().cpu().numpy()
        else:
            # 4-class output
            preds = torch.argmax(main_out, dim=1).cpu().numpy()
        
        lbls = labels.cpu().numpy()
        loss_m.update(loss.item(), pre.size(0))
        all_preds.append(preds.reshape(-1))
        all_labels.append(lbls.reshape(-1))
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    return {'loss': loss_m.avg, 'preds': all_preds, 'labels': all_labels}

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main(model_name='TransCDNet'):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
    
    def find_dataset_root(base='/kaggle/input'):
        for root, dirs, files in os.walk(base):
            if 'train_meta.csv' in files:
                return root
        return None
    
    DATASET_ROOT = find_dataset_root()
    if not DATASET_ROOT:
        raise RuntimeError('Could not find train_meta.csv')
    
    IMAGES_DIR = os.path.join(DATASET_ROOT, 'images')
    MASKS_DIR = os.path.join(DATASET_ROOT, 'masks')
    TRAIN_META = os.path.join(DATASET_ROOT, 'train_meta.csv')
    VAL_META = os.path.join(DATASET_ROOT, 'val_meta.csv')
    NORM_STATS = os.path.join(DATASET_ROOT, 'norm_stats.csv')
    
    NORM_MEAN = [0.485, 0.456, 0.406]
    NORM_STD = [0.229, 0.224, 0.225]
    if os.path.exists(NORM_STATS):
        try:
            import ast
            norm_df = pd.read_csv(NORM_STATS)
            NORM_MEAN = ast.literal_eval(norm_df['mean_rgb'].iloc[0])[:3]
            NORM_STD = ast.literal_eval(norm_df['std_rgb'].iloc[0])[:3]
        except:
            pass
    
    train_meta = pd.read_csv(TRAIN_META)
    val_meta = pd.read_csv(VAL_META)
    
    train_dataset = ProcessedDisasterDataset(train_meta, IMAGES_DIR, MASKS_DIR, get_transforms('train', NORM_MEAN, NORM_STD))
    val_dataset = ProcessedDisasterDataset(val_meta, IMAGES_DIR, MASKS_DIR, get_transforms('val', NORM_MEAN, NORM_STD))
    
    def compute_class_counts(dataset, n_classes=4, max_samples=200):
        counts = np.zeros(n_classes, dtype=np.int64)
        for i in tqdm(range(min(len(dataset), max_samples)), desc='Class dist'):
            lbl = dataset[i]['label']
            if hasattr(lbl, 'numpy'):
                lbl = lbl.numpy()
            for c in range(n_classes):
                counts[c] += int((lbl == c).sum())
        return counts
    
    class_counts = compute_class_counts(train_dataset)
    print(f'Class counts: {class_counts}')
    
    # Create balanced sampler
    train_sampler = ClassBalancedBatchSampler(
    train_dataset,
    batch_size=Config.BATCH_SIZE,
    class_1_boost=1  # Ensure 1 Class 1 sample per batch
    )

    # Create data loader with sampler
    train_loader = DataLoader(
    train_dataset,
    batch_sampler=train_sampler,  # ← Use custom sampler instead of shuffle
    num_workers=Config.NUM_WORKERS,
    pin_memory=True
    )

    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
    
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_name == 'TransCDNet':
        model = TransCDNet(win_size=8)
    elif model_name == 'UNetCDNet':
        model = UNetCDNet()
    elif model_name == 'DisasterCDNet':
        model = DisasterCDNet(pretrained=True)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Model: {model_name} | Params: {n_params:.2f}M')
    model = model.to(device)
    
    wandb.init(project=Config.WANDB_PROJECT, name=f"{model_name}_{time.strftime('%m%d-%H%M')}", config={'model': model_name, 'n_params_M': round(n_params, 2)}, reinit=False)
    
    criterion = HybridLossV2(
    num_classes=Config.NUM_CLASSES,
    samples_per_cls=class_counts.tolist(),
    focal_gamma=3.0,        # Increased from 1.0
    warmup_epochs=5         # Increased from 2
    )
    optimizer = optim.AdamW(model.parameters(), lr=Config.ENCODER_LR, weight_decay=Config.WEIGHT_DECAY)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2, eta_min=Config.MIN_LR)
    scaler = GradScaler(enabled=Config.USE_AMP)
    
    set_seed(Config.SEED)
    
    best_score = 0.0
    best_epoch = 0
    patience = 0
    train_history = []
    val_history = []
    train_start_time = time.time()
    
    for epoch in range(Config.EPOCHS):
        print(f"\n{'='*50} Epoch {epoch+1}/{Config.EPOCHS} {'='*50}")
        criterion.set_epoch(epoch)
        torch.cuda.empty_cache()
        
        elapsed = time.time() - train_start_time
        if elapsed / 3600 >= 10.5:
            print("10.5h limit reached - graceful exit")
            break
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch, device)
        val_result = validate(model, val_loader, criterion, device)
        val_loss = val_result['loss']
        all_preds = val_result['preds']
        all_labels = val_result['labels']
        
        ev = DamageEvaluator()
        xv2, f1_loc, f1_cls = ev.compute_xview2(all_preds, all_labels)
        
        accuracy = accuracy_score(all_labels, all_preds)
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        precision_macro = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        
        f1_per_class = [f1_score((all_labels == c).astype(int), (all_preds == c).astype(int), zero_division=0) for c in range(Config.NUM_CLASSES)]

        print("\n" + "="*50)
        print("CLASS-SPECIFIC PERFORMANCE:")
        for c in range(Config.NUM_CLASSES):
            class_name = ['No Damage', 'Minor', 'Major', 'Destroyed'][c]
            print(f"  Class {c} ({class_name}): F1={f1_per_class[c]:.4f}")
            
            # Extra details for Class 1
            if c == 1:
                class_1_mask = (all_labels == c)
                if class_1_mask.sum() > 0:
                    class_1_preds = all_preds[class_1_mask]
                    class_1_correct = (class_1_preds == c).sum()
                    class_1_total = class_1_mask.sum()
                    print(f"    → {class_1_correct}/{class_1_total} pixels correct")
                    
                    # What did model predict instead?
                    pred_as_0 = (class_1_preds == 0).sum()
                    pred_as_2 = (class_1_preds == 2).sum()
                    pred_as_3 = (class_1_preds == 3).sum()
                    print(f"    → Confused as: 0={pred_as_0}, 2={pred_as_2}, 3={pred_as_3}")
        print("="*50 + "\n")

        precision_per_class = [precision_score((all_labels == c).astype(int), (all_preds == c).astype(int), zero_division=0) for c in range(Config.NUM_CLASSES)]
        recall_per_class = [recall_score((all_labels == c).astype(int), (all_preds == c).astype(int), zero_division=0) for c in range(Config.NUM_CLASSES)]
        
        print(f"Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}, xView2: {xv2:.4f}, Accuracy: {accuracy:.4f}")
        
        train_history.append({'epoch': epoch + 1, 'loss': train_loss})
        val_history.append({
            'epoch': epoch + 1, 'loss': val_loss, 'xView2': xv2, 'F1_loc': f1_loc, 'F1_cls': f1_cls,
            'accuracy': accuracy, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted,
            'precision_macro': precision_macro, 'recall_macro': recall_macro,
            **{f'f1_class{i}': f1_per_class[i] for i in range(Config.NUM_CLASSES)},
            **{f'precision_class{i}': precision_per_class[i] for i in range(Config.NUM_CLASSES)},
            **{f'recall_class{i}': recall_per_class[i] for i in range(Config.NUM_CLASSES)},
        })
        
        wandb.log({'epoch': epoch + 1, 'train/loss': train_loss, 'val/loss': val_loss, 'val/xView2': xv2, 'val/accuracy': accuracy, 'lr': optimizer.param_groups[0]['lr'], 'time/elapsed_hours': (time.time() - train_start_time) / 3600.0}, step=epoch + 1)
        
        latest_ckpt = {'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(), 'scaler_state_dict': scaler.state_dict(), 'best_score': best_score, 'best_epoch': best_epoch}
        torch.save(latest_ckpt, f"{Config.CHECKPOINT_DIR}/latest.pth")
        
        if xv2 > best_score:
            best_score = xv2
            best_epoch = epoch + 1
            patience = 0
            torch.save(latest_ckpt, f"{Config.CHECKPOINT_DIR}/best_model.pth")
            print(f"Best model saved (xView2={best_score:.4f})")
        else:
            patience += 1
            if patience >= 5:
                print("Early stopping")
                break
        
        scheduler.step()
        
        if (epoch + 1) % 5 == 0:
            torch.save(latest_ckpt, f"{Config.CHECKPOINT_DIR}/checkpoint_epoch_{epoch+1}.pth")
        
        elapsed = time.time() - train_start_time
        if elapsed / 3600 >= 10.5:
            print("10.5h limit reached - graceful exit")
            break
    
    pd.DataFrame(train_history).to_csv(f"{Config.OUTPUT_DIR}/train_history.csv", index=False)
    pd.DataFrame(val_history).to_csv(f"{Config.OUTPUT_DIR}/val_history.csv", index=False)
    print(f"\nTraining complete. Best xView2={best_score:.4f} at epoch {best_epoch}")
    wandb.finish()


if __name__ == '__main__':
    model_name = sys.argv[1] if len(sys.argv) > 1 else 'TransCDNet'
    main(model_name)
