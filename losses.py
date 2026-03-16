"""
IMPROVED LOSS FUNCTIONS - Optimized for Class 1 (Minor Damage)

Key improvements:
1. Stronger class weights (no aggressive clipping)
2. Higher focal gamma for extreme imbalance
3. Rare-class-focused Dice loss
4. Combined strategy with phase-based scheduling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ImprovedClassWeights(nn.Module):
    """
    TIER 1 SOLUTION: Remove aggressive clipping on class weights
    
    Key change: Allow weights up to 100x instead of 10x
    """
    def __init__(self, num_classes=4, samples_per_cls=None):
        super().__init__()
        self.num_classes = num_classes
        
        if samples_per_cls is not None:
            # Calculate stronger weights
            total = sum(samples_per_cls)
            weights = [total / (c + 1.0) for c in samples_per_cls]
            
            # Normalize to mean = 1
            weights = torch.tensor(weights, dtype=torch.float32)
            weights = weights / weights.mean()
            
            # RELAXED clipping (allow up to 100x)
            self.class_weights = torch.clamp(weights, min=0.5, max=100.0)
            
            print("="*80)
            print("IMPROVED CLASS WEIGHTS:")
            for i, (w, n) in enumerate(zip(self.class_weights, samples_per_cls)):
                print(f"  Class {i}: weight={w:.2f}, samples={n:,}")
            print("="*80)
        else:
            self.class_weights = None
    
    def forward(self, outputs, targets):
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        targets = targets.long()
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(main_out.device)
        
        loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
        
        if torch.isnan(loss) or torch.isinf(loss):
            print("⚠️ NaN/Inf detected in loss, using fallback")
            loss = torch.tensor(1.0, device=main_out.device, requires_grad=True)
        
        return torch.clamp(loss, min=0.0, max=10.0)


class StrongerFocalLoss(nn.Module):
    """
    TIER 1 SOLUTION: Increase focal gamma from 1.0 → 3.0
    
    Higher gamma = more focus on hard-to-classify examples
    """
    def __init__(self, alpha=0.25, gamma=3.0, num_classes=4, samples_per_cls=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        
        # Class weights (same as ImprovedClassWeights)
        if samples_per_cls is not None:
            total = sum(samples_per_cls)
            weights = [total / (c + 1.0) for c in samples_per_cls]
            weights = torch.tensor(weights, dtype=torch.float32)
            weights = weights / weights.mean()
            self.class_weights = torch.clamp(weights, min=0.5, max=100.0)
        else:
            self.class_weights = None
    
    def forward(self, outputs, targets):
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        targets = targets.long()
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(main_out.device)
        
        # Compute cross-entropy with class weights
        ce_loss = F.cross_entropy(
            main_out, targets, 
            weight=self.class_weights, 
            reduction='none'
        )
        
        # Focal term with stronger gamma
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        loss = focal_loss.mean()
        
        if torch.isnan(loss) or torch.isinf(loss):
            print("⚠️ NaN in focal loss")
            loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
        
        return torch.clamp(loss, min=0.0, max=10.0)


class RareClassDiceLoss(nn.Module):
    """
    TIER 3 SOLUTION: Dice loss focused on rare classes (1 and 3)
    
    Regular Dice loss averages across all classes → dominated by Class 0
    This version only computes Dice for rare classes
    """
    def __init__(self, rare_classes=[1, 3], num_classes=4, smooth=1.0):
        super().__init__()
        self.rare_classes = rare_classes
        self.num_classes = num_classes
        self.smooth = smooth
    
    def forward(self, outputs, targets):
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        targets = targets.long()
        
        # Softmax predictions
        preds = F.softmax(main_out, dim=1)
        
        # One-hot targets
        targets_one_hot = F.one_hot(targets, self.num_classes)
        targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        
        dice_scores = []
        
        for c in self.rare_classes:
            pred_c = preds[:, c]
            target_c = targets_one_hot[:, c]
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)
        
        # Average Dice across rare classes
        avg_dice = torch.stack(dice_scores).mean()
        
        # Return loss (1 - Dice)
        return torch.clamp(1.0 - avg_dice, min=0.0, max=1.0)


class HybridLossV2(nn.Module):
    """
    TIER 2 SOLUTION: Combination of weighted CE + Focal + Rare-class Dice
    
    Phase-based strategy:
    - Warmup (0-5 epochs): Weighted CE only
    - Main (6+ epochs): Focal + Dice combination
    """
    def __init__(self, num_classes=4, samples_per_cls=None, 
                 focal_gamma=3.0, warmup_epochs=5):
        super().__init__()
        self.num_classes = num_classes
        self.warmup_epochs = warmup_epochs
        
        # Component losses
        self.weighted_ce = ImprovedClassWeights(num_classes, samples_per_cls)
        self.focal = StrongerFocalLoss(gamma=focal_gamma, num_classes=num_classes, 
                                       samples_per_cls=samples_per_cls)
        self.rare_dice = RareClassDiceLoss(rare_classes=[1, 3], num_classes=num_classes)
        
        self.current_epoch = 0
    
    def set_epoch(self, epoch):
        """Call this at the start of each epoch"""
        self.current_epoch = epoch
    
    def forward(self, outputs, targets):
        if self.current_epoch < self.warmup_epochs:
            # Warmup phase: Weighted CE only
            return self.weighted_ce(outputs, targets)
        else:
            # Main phase: Focal + Dice
            focal_loss = self.focal(outputs, targets)
            dice_loss = self.rare_dice(outputs, targets)
            
            # Weight dice more heavily for rare classes
            total_loss = 0.4 * focal_loss + 0.6 * dice_loss
            
            return total_loss


class AdaptiveWeightLoss(nn.Module):
    """
    TIER 3 SOLUTION: Dynamically adjust weights based on class performance
    
    If Class 1 F1 is low, increase its weight over time
    """
    def __init__(self, num_classes=4, samples_per_cls=None):
        super().__init__()
        self.num_classes = num_classes
        
        # Initial weights
        if samples_per_cls is not None:
            total = sum(samples_per_cls)
            weights = [total / (c + 1.0) for c in samples_per_cls]
            weights = torch.tensor(weights, dtype=torch.float32)
            self.base_weights = weights / weights.mean()
        else:
            self.base_weights = torch.ones(num_classes)
        
        # Adaptive multipliers (start at 1.0, increase based on performance)
        self.multipliers = torch.ones(num_classes)
        self.multipliers[1] = 2.0  # Boost Class 1 initially
        self.multipliers[3] = 1.5  # Boost Class 3 moderately
    
    def update_multipliers(self, class_f1_scores):
        """
        Call after each epoch with F1 scores
        
        Args:
            class_f1_scores: List of F1 scores for each class
        """
        for c in range(self.num_classes):
            if class_f1_scores[c] < 0.3:  # Poor performance
                self.multipliers[c] *= 1.2  # Increase weight by 20%
            elif class_f1_scores[c] > 0.7:  # Good performance
                self.multipliers[c] *= 0.95  # Decrease weight slightly
        
        # Clamp multipliers
        self.multipliers = torch.clamp(self.multipliers, min=0.5, max=10.0)
        
        print(f"Updated weight multipliers: {self.multipliers}")
    
    def forward(self, outputs, targets):
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        targets = targets.long()
        
        # Compute final weights
        weights = self.base_weights * self.multipliers
        weights = weights.to(main_out.device)
        
        loss = F.cross_entropy(main_out, targets, weight=weights)
        
        return torch.clamp(loss, min=0.0, max=10.0)


# ============================================================================
# USAGE GUIDE
# ============================================================================

"""
QUICK START - Replace loss in train.py:

Option 1: Simple fix (RECOMMENDED FOR IMMEDIATE TESTING)
    criterion = ImprovedClassWeights(
        num_classes=4, 
        samples_per_cls=class_counts.tolist()
    )

Option 2: Stronger approach
    criterion = StrongerFocalLoss(
        gamma=3.0,
        num_classes=4, 
        samples_per_cls=class_counts.tolist()
    )

Option 3: Best performance (RECOMMENDED FOR PRODUCTION)
    criterion = HybridLossV2(
        num_classes=4,
        samples_per_cls=class_counts.tolist(),
        focal_gamma=3.0,
        warmup_epochs=5
    )
    
    # In training loop:
    for epoch in range(Config.EPOCHS):
        criterion.set_epoch(epoch)  # Important!
        ...

Option 4: Adaptive (EXPERIMENTAL)
    criterion = AdaptiveWeightLoss(
        num_classes=4,
        samples_per_cls=class_counts.tolist()
    )
    
    # After each epoch:
    criterion.update_multipliers(f1_per_class)

EXPECTED RESULTS:

With Option 1 (ImprovedClassWeights):
- Class 1 F1: 0.00 → 0.10-0.20 (first try)
- Training may be unstable initially (normal)

With Option 3 (HybridLossV2):
- Class 1 F1: 0.00 → 0.25-0.40 (after 10-15 epochs)
- Overall xView2 score should improve from 0.23 → 0.30+

MONITORING:

Print loss components during training:
    if batch_idx % 50 == 0:
        print(f"Focal: {focal_loss:.4f}, Dice: {dice_loss:.4f}")

Track Class 1 metrics specifically:
    class_1_mask = (all_labels == 1)
    if class_1_mask.sum() > 0:
        class_1_preds = all_preds[class_1_mask]
        class_1_gt = all_labels[class_1_mask]
        class_1_acc = (class_1_preds == class_1_gt).mean()
        print(f"Class 1 accuracy: {class_1_acc:.4f}")
"""

# ============================================================================
# DEBUGGING HELPERS
# ============================================================================

def analyze_predictions(model, dataset, num_samples=100):
    """
    Analyze where model is making mistakes on Class 1
    """
    model.eval()
    
    class_1_samples = []
    
    with torch.no_grad():
        for idx in range(min(len(dataset), num_samples * 10)):
            sample = dataset[idx]
            
            # Check if has Class 1
            if 1 not in sample['label']:
                continue
            
            # Get prediction
            pre = sample['pre'].unsqueeze(0).cuda()
            post = sample['post'].unsqueeze(0).cuda()
            
            pred = model(pre, post)
            pred = pred['final'].argmax(dim=1)[0].cpu()
            
            # Analyze confusion
            gt = sample['label']
            class_1_pixels = (gt == 1)
            
            if class_1_pixels.sum() == 0:
                continue
            
            # What did model predict for Class 1 pixels?
            pred_on_class1 = pred[class_1_pixels]
            
            confusion = {
                'predicted_0': (pred_on_class1 == 0).sum().item(),
                'predicted_1': (pred_on_class1 == 1).sum().item(),
                'predicted_2': (pred_on_class1 == 2).sum().item(),
                'predicted_3': (pred_on_class1 == 3).sum().item(),
            }
            
            class_1_samples.append({
                'idx': idx,
                'total_class1_pixels': class_1_pixels.sum().item(),
                'confusion': confusion
            })
            
            if len(class_1_samples) >= num_samples:
                break
    
    # Aggregate statistics
    total_class1_pixels = sum(s['total_class1_pixels'] for s in class_1_samples)
    total_pred_0 = sum(s['confusion']['predicted_0'] for s in class_1_samples)
    total_pred_1 = sum(s['confusion']['predicted_1'] for s in class_1_samples)
    total_pred_2 = sum(s['confusion']['predicted_2'] for s in class_1_samples)
    total_pred_3 = sum(s['confusion']['predicted_3'] for s in class_1_samples)
    
    print("="*80)
    print("CLASS 1 CONFUSION ANALYSIS")
    print("="*80)
    print(f"Total Class 1 pixels analyzed: {total_class1_pixels:,}")
    print(f"\nWhat model predicted for Class 1 GT pixels:")
    print(f"  Predicted as Class 0: {total_pred_0:,} ({total_pred_0/total_class1_pixels*100:.2f}%)")
    print(f"  Predicted as Class 1: {total_pred_1:,} ({total_pred_1/total_class1_pixels*100:.2f}%)  ← CORRECT")
    print(f"  Predicted as Class 2: {total_pred_2:,} ({total_pred_2/total_class1_pixels*100:.2f}%)")
    print(f"  Predicted as Class 3: {total_pred_3:,} ({total_pred_3/total_class1_pixels*100:.2f}%)")
    print("="*80)
    
    return class_1_samples
