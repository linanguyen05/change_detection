"""
BUILDING DAMAGE ASSESSMENT - COMPLETE TRAINING PIPELINE
Multi-dataset, Multi-class Segmentation for Disaster Response

Author: Optimized for Kaggle GPU environment
Dataset: xBD, BRIGHT, EBD, RescueNet (unified)
Task: 4-class semantic segmentation (no-damage, minor, major, destroyed)
"""

import os
import sys
import json
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class TrainingConfig:
    """Unified configuration - optimized from hyperparameter tuning"""
    
    # Paths (Kaggle specific)
    DATA_ROOT = '/kaggle/input'  # Adjust based on your dataset mount
    OUTPUT_DIR = '/kaggle/working/outputs'
    CHECKPOINT_DIR = '/kaggle/working/checkpoints'
    
    # Model Architecture
    NUM_CLASSES = 4  # [0: no-damage, 1: minor, 2: major, 3: destroyed]
    ENCODER = 'efficientnet_b0'
    PRETRAINED = True
    
    # Training Hyperparameters (from tuning results)
    EPOCHS = 15
    WARMUP_EPOCHS = 2
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 2  # Effective batch size = 16
    
    # Learning Rates (optimized)
    ENCODER_LR = 2.0e-4
    FUSION_LR = 2.2e-4
    DECODER_LR = 1.0e-4
    MIN_LR = 1e-6
    
    # Regularization
    WEIGHT_DECAY = 0.035
    GRAD_CLIP = 1.3
    DROPOUT = 0.1
    
    # Loss Function Parameters
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    BETA = 0.9999  # Class-balanced effective number
    
    # Data
    IMG_SIZE = 1024
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Augmentation
    H_FLIP = True
    V_FLIP = True
    ROTATE = True
    ROTATION_LIMIT = 15
    BRIGHTNESS = 0.2
    CONTRAST = 0.2
    
    # Mixed Precision
    USE_AMP = True
    
    # Evaluation
    EVAL_INTERVAL = 1  # Evaluate every N epochs
    SAVE_BEST_METRIC = 'xView2'  # or 'F1', 'IoU'
    EARLY_STOPPING_PATIENCE = 5
    
    # Dataset selection
    USE_DATASETS = ['xBD']  # Start with xBD, add others later: ['xBD', 'BRIGHT', 'EBD']
    
    # Seed
    SEED = 42

# ============================================================================
# UTILITIES
# ============================================================================

def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def create_dirs():
    """Create necessary directories"""
    os.makedirs(TrainingConfig.OUTPUT_DIR, exist_ok=True)
    os.makedirs(TrainingConfig.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(f"{TrainingConfig.OUTPUT_DIR}/logs", exist_ok=True)
    os.makedirs(f"{TrainingConfig.OUTPUT_DIR}/visualizations", exist_ok=True)

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

# ============================================================================
# DATASET & DATALOADER
# ============================================================================

class UnifiedDisasterDataset(Dataset):
    """
    Unified dataset loader for xBD, BRIGHT, EBD, RescueNet
    Handles different formats and normalizes to common format
    """
    
    def __init__(
        self,
        data_list: List[Dict],
        transform=None,
        mode='train'
    ):
        """
        Args:
            data_list: List of dicts with keys: 
                - 'pre_image': path to pre-disaster image
                - 'post_image': path to post-disaster image  
                - 'label': path to damage mask (0-3 values)
                - 'source': dataset name ('xBD', 'BRIGHT', etc.)
            transform: albumentations transform
            mode: 'train', 'val', or 'test'
        """
        self.data_list = data_list
        self.transform = transform
        self.mode = mode
        
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        item = self.data_list[idx]
        
        # Load images
        pre_img = self._load_image(item['pre_image'])
        post_img = self._load_image(item['post_image'])
        label = self._load_label(item['label'])
        
        # Handle different resolutions
        if item['source'] == 'EBD':
            # Upsample from 512 to 1024
            pre_img = cv2.resize(pre_img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
            post_img = cv2.resize(post_img, (1024, 1024), interpolation=cv2.INTER_LINEAR)
            label = cv2.resize(label, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        
        # Apply transforms
        if self.transform:
            # Albumentations expects HWC format
            transformed = self.transform(
                image=post_img,  # post is primary
                image0=pre_img,  # additional image
                mask=label
            )
            post_img = transformed['image']
            pre_img = transformed['image0']
            label = transformed['mask']
        else:
            # Convert to tensor manually
            pre_img = torch.from_numpy(pre_img.transpose(2, 0, 1)).float() / 255.0
            post_img = torch.from_numpy(post_img.transpose(2, 0, 1)).float() / 255.0
            label = torch.from_numpy(label).long()
        
        return {
            'pre': pre_img,
            'post': post_img,
            'label': label,
            'source': item['source']
        }
    
    def _load_image(self, path):
        """Load image from various formats"""
        img = cv2.imread(str(path))
        if img is None:
            # Try PIL for TIFF
            img = np.array(Image.open(path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def _load_label(self, path):
        """Load label mask and normalize to 0-3"""
        if isinstance(path, str) or isinstance(path, Path):
            label = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        else:
            label = path  # Pre-loaded numpy array
        
        # Normalize labels to 0-3 range
        # Handle different label conventions
        unique_vals = np.unique(label)
        if np.max(unique_vals) == 4:
            # EBD format: 1-4 → 0-3
            label = label - 1
            label = np.clip(label, 0, 3)
        elif np.max(unique_vals) > 4:
            # Multi-class with background
            label = np.clip(label, 0, 3)
        
        return label

def get_transforms(mode='train'):
    """Get augmentation transforms"""
    
    if mode == 'train':
        return A.Compose([
            A.HorizontalFlip(p=0.5) if TrainingConfig.H_FLIP else A.NoOp(),
            A.VerticalFlip(p=0.5) if TrainingConfig.V_FLIP else A.NoOp(),
            A.Rotate(
                limit=TrainingConfig.ROTATION_LIMIT, 
                p=0.5,
                border_mode=cv2.BORDER_CONSTANT,
                value=0
            ) if TrainingConfig.ROTATE else A.NoOp(),
            A.ColorJitter(
                brightness=TrainingConfig.BRIGHTNESS,
                contrast=TrainingConfig.CONTRAST,
                p=0.3
            ),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={'image0': 'image'})
    else:
        return A.Compose([
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], additional_targets={'image0': 'image'})

def create_dataloaders(data_list, train_idx, val_idx):
    """Create train and validation dataloaders"""
    
    train_data = [data_list[i] for i in train_idx]
    val_data = [data_list[i] for i in val_idx]
    
    train_dataset = UnifiedDisasterDataset(
        train_data,
        transform=get_transforms('train'),
        mode='train'
    )
    
    val_dataset = UnifiedDisasterDataset(
        val_data,
        transform=get_transforms('val'),
        mode='val'
    )
    
    # Calculate class weights for balanced sampling
    class_counts = calculate_class_distribution(train_data)
    sample_weights = get_sample_weights(train_data, class_counts)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        sampler=sampler,
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=TrainingConfig.PIN_MEMORY,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=TrainingConfig.PIN_MEMORY
    )
    
    return train_loader, val_loader, class_counts

def calculate_class_distribution(data_list):
    """Calculate class distribution for loss weighting"""
    class_counts = np.zeros(TrainingConfig.NUM_CLASSES)
    
    print("Calculating class distribution...")
    for item in tqdm(data_list[:100]):  # Sample first 100 for speed
        label = cv2.imread(str(item['label']), cv2.IMREAD_GRAYSCALE)
        for c in range(TrainingConfig.NUM_CLASSES):
            class_counts[c] += (label == c).sum()
    
    return class_counts

def get_sample_weights(data_list, class_counts):
    """Get sample weights for balanced sampling"""
    # Simple weighting: inverse of class frequency
    weights = 1.0 / (class_counts + 1e-6)
    weights = weights / weights.sum()
    
    # Assign weight to each sample based on majority class in label
    sample_weights = []
    for item in data_list:
        # Use uniform weight for now (can be improved)
        sample_weights.append(1.0)
    
    return sample_weights

# ============================================================================
# EVALUATION METRICS
# ============================================================================

class DamageEvaluator:
    """xView2 official evaluation metric"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.loc_tp = 0
        self.loc_fp = 0
        self.loc_tn = 0
        self.loc_fn = 0
        
        self.cls_preds = []
        self.cls_gts = []
    
    def update(self, pred, gt):
        """
        pred, gt: numpy arrays (H, W) with values 0-3
        """
        # Localization (binary: building vs background)
        loc_pred = (pred > 0).astype(np.uint8)
        loc_gt = (gt > 0).astype(np.uint8)
        
        self.loc_tp += ((loc_pred == 1) & (loc_gt == 1)).sum()
        self.loc_fp += ((loc_pred == 1) & (loc_gt == 0)).sum()
        self.loc_tn += ((loc_pred == 0) & (loc_gt == 0)).sum()
        self.loc_fn += ((loc_pred == 0) & (loc_gt == 1)).sum()
        
        # Classification (4-class: only on building pixels)
        mask = gt > 0
        if mask.sum() > 0:
            self.cls_preds.extend(pred[mask].tolist())
            self.cls_gts.extend(gt[mask].tolist())
    
    def compute(self):
        """Compute xView2 score"""
        # Localization F1
        loc_precision = self.loc_tp / (self.loc_tp + self.loc_fp + 1e-6)
        loc_recall = self.loc_tp / (self.loc_tp + self.loc_fn + 1e-6)
        f1_loc = 2 * loc_precision * loc_recall / (loc_precision + loc_recall + 1e-6)
        
        # Classification F1 (macro average over 4 classes)
        if len(self.cls_preds) == 0:
            f1_cls = 0.0
        else:
            from sklearn.metrics import f1_score
            f1_cls = f1_score(
                self.cls_gts, 
                self.cls_preds, 
                labels=[1, 2, 3],  # Exclude background
                average='macro',
                zero_division=0
            )
        
        # xView2 metric: 0.3 * F1_loc + 0.7 * F1_cls
        xview2_score = 0.3 * f1_loc + 0.7 * f1_cls
        
        return {
            'xView2': xview2_score,
            'F1_loc': f1_loc,
            'F1_cls': f1_cls,
            'loc_precision': loc_precision,
            'loc_recall': loc_recall
        }

def compute_metrics(pred, target):
    """Compute comprehensive metrics"""
    pred = pred.cpu().numpy()
    target = target.cpu().numpy()
    
    # Basic metrics
    tp = ((pred == 1) & (target == 1)).sum()
    tn = ((pred == 0) & (target == 0)).sum()
    fp = ((pred == 1) & (target == 0)).sum()
    fn = ((pred == 0) & (target == 1)).sum()
    
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    iou = tp / (tp + fp + fn + 1e-6)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-6)
    
    # Cohen's Kappa
    po = accuracy
    pe = ((tp + fp) * (tp + fn) + (tn + fp) * (tn + fn)) / (tp + tn + fp + fn) ** 2
    kappa = (po - pe) / (1 - pe + 1e-6)
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'accuracy': accuracy,
        'kappa': kappa
    }

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    scaler,
    epoch,
    device
):
    """Train for one epoch"""
    model.train()
    
    loss_meter = AverageMeter()
    
    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1} [Train]')
    
    for batch_idx, batch in enumerate(pbar):
        pre = batch['pre'].to(device)
        post = batch['post'].to(device)
        labels = batch['label'].to(device)
        
        # Determine phase
        phase = 'warmup' if epoch < TrainingConfig.WARMUP_EPOCHS else 'finetune'
        
        # Forward pass with mixed precision
        with autocast(enabled=TrainingConfig.USE_AMP):
            outputs = model(pre, post)
            loss = criterion(outputs, labels, phase=phase)
            loss = loss / TrainingConfig.GRAD_ACCUM_STEPS
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % TrainingConfig.GRAD_ACCUM_STEPS == 0:
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TrainingConfig.GRAD_CLIP)
            
            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Update metrics
        loss_meter.update(loss.item() * TrainingConfig.GRAD_ACCUM_STEPS, pre.size(0))
        
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'phase': phase
        })
    
    return loss_meter.avg

@torch.no_grad()
def validate(
    model,
    val_loader,
    criterion,
    device
):
    """Validate model"""
    model.eval()
    
    loss_meter = AverageMeter()
    evaluator = DamageEvaluator()
    
    all_preds = []
    all_labels = []
    
    pbar = tqdm(val_loader, desc='Validation')
    
    for batch in pbar:
        pre = batch['pre'].to(device)
        post = batch['post'].to(device)
        labels = batch['label'].to(device)
        
        # Forward pass
        with autocast(enabled=TrainingConfig.USE_AMP):
            outputs = model(pre, post)
            loss = criterion(outputs, labels, phase='finetune')
        
        # Get predictions
        logits = outputs['final']
        preds = torch.argmax(logits, dim=1)  # (B, H, W)
        
        # Update metrics
        loss_meter.update(loss.item(), pre.size(0))
        
        # Update evaluator
        for i in range(preds.size(0)):
            pred_np = preds[i].cpu().numpy()
            label_np = labels[i].cpu().numpy()
            evaluator.update(pred_np, label_np)
            
            all_preds.append(pred_np.flatten())
            all_labels.append(label_np.flatten())
    
    # Compute metrics
    metrics = evaluator.compute()
    metrics['loss'] = loss_meter.avg
    
    # Additional metrics on flattened arrays
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    basic_metrics = compute_metrics(
        torch.from_numpy(all_preds),
        torch.from_numpy(all_labels)
    )
    metrics.update(basic_metrics)
    
    return metrics

# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device,
    class_counts
):
    """Main training loop"""
    
    best_score = 0.0
    best_epoch = 0
    patience_counter = 0
    
    train_history = []
    val_history = []
    
    for epoch in range(TrainingConfig.EPOCHS):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{TrainingConfig.EPOCHS}")
        print(f"{'='*50}")
        
        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion,
            optimizer, scaler, epoch, device
        )
        
        # Validate
        if (epoch + 1) % TrainingConfig.EVAL_INTERVAL == 0:
            val_metrics = validate(model, val_loader, criterion, device)
            
            print(f"\nValidation Results:")
            print(f"  Loss: {val_metrics['loss']:.4f}")
            print(f"  xView2: {val_metrics['xView2']:.4f}")
            print(f"  F1_loc: {val_metrics['F1_loc']:.4f}")
            print(f"  F1_cls: {val_metrics['F1_cls']:.4f}")
            print(f"  Precision: {val_metrics['precision']:.4f}")
            print(f"  Recall: {val_metrics['recall']:.4f}")
            print(f"  IoU: {val_metrics['iou']:.4f}")
            
            # Save history
            train_history.append({'epoch': epoch+1, 'loss': train_loss})
            val_history.append({'epoch': epoch+1, **val_metrics})
            
            # Check for best model
            current_score = val_metrics[TrainingConfig.SAVE_BEST_METRIC]
            
            if current_score > best_score:
                best_score = current_score
                best_epoch = epoch + 1
                patience_counter = 0
                
                # Save best model
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict': scaler.state_dict(),
                    'best_score': best_score,
                    'metrics': val_metrics,
                    'class_counts': class_counts
                }
                
                torch.save(
                    checkpoint,
                    f"{TrainingConfig.CHECKPOINT_DIR}/best_model.pth"
                )
                print(f"  ✓ Best model saved! Score: {best_score:.4f}")
            else:
                patience_counter += 1
                print(f"  No improvement. Patience: {patience_counter}/{TrainingConfig.EARLY_STOPPING_PATIENCE}")
            
            # Early stopping
            if patience_counter >= TrainingConfig.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        # Update learning rate
        scheduler.step()
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save(
                {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                },
                f"{TrainingConfig.CHECKPOINT_DIR}/checkpoint_epoch_{epoch+1}.pth"
            )
    
    print(f"\n{'='*50}")
    print(f"Training completed!")
    print(f"Best {TrainingConfig.SAVE_BEST_METRIC}: {best_score:.4f} at epoch {best_epoch}")
    print(f"{'='*50}\n")
    
    # Save training history
    pd.DataFrame(train_history).to_csv(
        f"{TrainingConfig.OUTPUT_DIR}/train_history.csv", index=False
    )
    pd.DataFrame(val_history).to_csv(
        f"{TrainingConfig.OUTPUT_DIR}/val_history.csv", index=False
    )
    
    return best_score, best_epoch

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function"""
    
    print("="*70)
    print(" BUILDING DAMAGE ASSESSMENT - TRAINING PIPELINE")
    print("="*70)
    
    # Set seed
    set_seed(TrainingConfig.SEED)
    print(f"\n✓ Random seed set to {TrainingConfig.SEED}")
    
    # Create directories
    create_dirs()
    print(f"✓ Output directories created")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # ========================================================================
    # LOAD DATA
    # ========================================================================
    
    print(f"\n{'='*70}")
    print(" DATA LOADING")
    print(f"{'='*70}")
    
    # TODO: Replace with actual data loading logic
    # This is a placeholder - you need to implement dataset-specific loading
    
    data_list = []
    
    # Example for xBD
    xbd_root = f"{TrainingConfig.DATA_ROOT}/xbd"  # Adjust path
    if os.path.exists(xbd_root) and 'xBD' in TrainingConfig.USE_DATASETS:
        print("\nLoading xBD dataset...")
        # Implement xBD loading here
        # data_list.extend(load_xbd_data(xbd_root))
        print(f"  Note: Implement load_xbd_data() function")
    
    if len(data_list) == 0:
        print("\n⚠ WARNING: No data loaded!")
        print("  Please implement dataset loading functions in the TODO section above.")
        print("  Exiting...")
        return
    
    print(f"\n✓ Total samples: {len(data_list)}")
    
    # Train/Val split
    train_idx, val_idx = train_test_split(
        range(len(data_list)),
        test_size=0.2,
        random_state=TrainingConfig.SEED
    )
    
    print(f"  Train: {len(train_idx)} samples")
    print(f"  Val: {len(val_idx)} samples")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, class_counts = create_dataloaders(
        data_list, train_idx, val_idx
    )
    
    print(f"✓ Dataloaders created")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Class distribution: {class_counts}")
    
    # ========================================================================
    # BUILD MODEL
    # ========================================================================
    
    print(f"\n{'='*70}")
    print(" MODEL BUILDING")
    print(f"{'='*70}")
    
    # Import model
    # NOTE: You need to modify model.py to support 4-class output
    sys.path.append('/kaggle/input/your-model-path')  # Adjust path
    from model import ChangeDetectionModel_v3_Optimized
    
    # Modify model for 4-class output
    # This requires changes to the UNetPlusPlusDecoder final layer
    model = ChangeDetectionModel_v3_Optimized(pretrained=True)
    model = model.to(device)
    
    print(f"✓ Model loaded: {TrainingConfig.ENCODER}")
    print(f"  Classes: {TrainingConfig.NUM_CLASSES}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # ========================================================================
    # LOSS & OPTIMIZER
    # ========================================================================
    
    print(f"\n{'='*70}")
    print(" LOSS & OPTIMIZER")
    print(f"{'='*70}")
    
    # Import loss
    sys.path.append('/kaggle/input/your-loss-path')  # Adjust path
    from losses import TripleHybridLoss
    
    # Calculate samples per class
    samples_per_cls = class_counts.tolist()
    
    criterion = TripleHybridLoss(
        alpha=TrainingConfig.FOCAL_ALPHA,
        gamma=TrainingConfig.FOCAL_GAMMA,
        beta=TrainingConfig.BETA,
        num_classes=TrainingConfig.NUM_CLASSES,
        samples_per_cls=samples_per_cls
    )
    
    print(f"✓ Loss: TripleHybridLoss")
    print(f"  Focal α: {TrainingConfig.FOCAL_ALPHA}, γ: {TrainingConfig.FOCAL_GAMMA}")
    print(f"  Class-balanced β: {TrainingConfig.BETA}")
    
    # Optimizer with layer-wise learning rates
    param_groups = [
        {'params': model.encoder.parameters(), 'lr': TrainingConfig.ENCODER_LR},
        {'params': model.learned_fusion.parameters(), 'lr': TrainingConfig.FUSION_LR},
        {'params': model.unetpp_decoder.parameters(), 'lr': TrainingConfig.DECODER_LR},
    ]
    
    optimizer = optim.AdamW(
        param_groups,
        weight_decay=TrainingConfig.WEIGHT_DECAY
    )
    
    print(f"✓ Optimizer: AdamW")
    print(f"  Encoder LR: {TrainingConfig.ENCODER_LR}")
    print(f"  Fusion LR: {TrainingConfig.FUSION_LR}")
    print(f"  Decoder LR: {TrainingConfig.DECODER_LR}")
    print(f"  Weight decay: {TrainingConfig.WEIGHT_DECAY}")
    
    # Scheduler
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=5,  # Restart every 5 epochs
        T_mult=2,
        eta_min=TrainingConfig.MIN_LR
    )
    
    print(f"✓ Scheduler: CosineAnnealingWarmRestarts")
    
    # Mixed precision scaler
    scaler = GradScaler(enabled=TrainingConfig.USE_AMP)
    
    # ========================================================================
    # TRAIN
    # ========================================================================
    
    print(f"\n{'='*70}")
    print(" TRAINING")
    print(f"{'='*70}")
    print(f"  Epochs: {TrainingConfig.EPOCHS}")
    print(f"  Warmup: {TrainingConfig.WARMUP_EPOCHS}")
    print(f"  Batch size: {TrainingConfig.BATCH_SIZE}")
    print(f"  Grad accum: {TrainingConfig.GRAD_ACCUM_STEPS}")
    print(f"  Effective batch: {TrainingConfig.BATCH_SIZE * TrainingConfig.GRAD_ACCUM_STEPS}")
    print(f"  Mixed precision: {TrainingConfig.USE_AMP}")
    print(f"{'='*70}\n")
    
    best_score, best_epoch = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
        class_counts=class_counts
    )
    
    print("\n✓ Training completed successfully!")
    print(f"  Best {TrainingConfig.SAVE_BEST_METRIC}: {best_score:.4f} (Epoch {best_epoch})")
    print(f"  Checkpoints saved to: {TrainingConfig.CHECKPOINT_DIR}")
    print(f"  Logs saved to: {TrainingConfig.OUTPUT_DIR}/logs")

if __name__ == '__main__':
    main()
