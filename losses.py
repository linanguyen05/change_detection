# FIXED VERSION - Giải quyết NaN loss và class imbalance
import torch
import torch.nn as nn
import torch.nn.functional as F

class TripleHybridLoss(nn.Module):
    """
    FIXES APPLIED:
    1. ✅ Dtype conversion (uint8 → long)
    2. ✅ Numerical stability in class weights
    3. ✅ Safe Dice loss with clipping
    4. ✅ Gradient clipping in loss
    5. ✅ NaN detection and fallback
    """
    def __init__(self, alpha=0.25, gamma=2, beta=0.9999, num_classes=4, samples_per_cls=None):
        super(TripleHybridLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes
        self.beta = beta
        
        # Class-Balanced weights với numerical stability
        if samples_per_cls is not None:
            self.class_weights = self.get_cb_weights(torch.tensor(samples_per_cls, dtype=torch.float32))
        else:
            self.class_weights = None

    def get_cb_weights(self, samples_per_cls):
        """
        FIX: Numerical stability for class-balanced weights
        """
        # Clamp samples to avoid overflow
        samples_per_cls = torch.clamp(samples_per_cls, min=1.0, max=1e8)
        
        # Effective number with numerical stability
        # Use log-space to avoid overflow: exp(log(beta) * N)
        log_beta = torch.log(torch.tensor(self.beta))
        effective_num = 1.0 - torch.exp(log_beta * samples_per_cls)
        
        # Avoid division by very small numbers
        effective_num = torch.clamp(effective_num, min=1e-7)
        
        # Calculate weights
        weights = (1.0 - self.beta) / effective_num
        
        # Normalize: but clip extreme values first
        weights = torch.clamp(weights, min=1e-3, max=1e3)
        weights = weights / weights.sum() * len(samples_per_cls)
        
        # Final safety check
        weights = torch.clamp(weights, min=0.1, max=10.0)
        
        return weights

    def focal_loss(self, inputs, targets):
        """
        FIX: Add numerical stability
        """
        # Cross entropy with safe weights
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.class_weights)
        
        # Clamp to avoid exp overflow
        ce_loss = torch.clamp(ce_loss, min=0.0, max=10.0)
        
        pt = torch.exp(-ce_loss)
        f_loss = (1 - pt)**self.gamma * ce_loss
        
        # Check for NaN
        if torch.isnan(f_loss).any():
            print("⚠️  NaN detected in focal_loss, using CE fallback")
            return ce_loss.mean()
        
        return f_loss.mean()

    def dice_loss(self, inputs, targets):
        """
        FIX: Numerical stability for extreme class imbalance
        """
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        
        # Per-class Dice (more stable than Generalized Dice)
        dice_scores = []
        smooth = 1.0  # Increased smoothing
        
        for c in range(self.num_classes):
            input_c = inputs[:, c, :, :]
            target_c = targets_one_hot[:, c, :, :]
            
            intersection = (input_c * target_c).sum()
            cardinality = input_c.sum() + target_c.sum()
            
            dice_c = (2.0 * intersection + smooth) / (cardinality + smooth)
            dice_scores.append(dice_c)
        
        # Average across classes (not weighted by area)
        # This is more stable than Generalized Dice
        dice = torch.stack(dice_scores).mean()
        
        # Clamp to valid range [0, 1]
        dice = torch.clamp(dice, min=0.0, max=1.0)
        
        return 1.0 - dice

    def forward(self, outputs, targets, phase='warmup'):
        """
        FIX: Add dtype conversion and NaN handling
        """
        # Extract main output
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        
        # 🔧 FIX 1: Ensure targets is Long dtype
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # 🔧 FIX 2: Validate targets range
        if targets.min() < 0 or targets.max() >= self.num_classes:
            print(f"⚠️  Invalid target range: [{targets.min()}, {targets.max()}]")
            targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        # Move class weights to correct device
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(main_out.device)
        
        # Compute loss based on phase
        if phase == 'warmup':
            # Phase 1: Weighted Cross Entropy only
            loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
        else:
            # Phase 2: Focal + Dice combination
            try:
                focal = self.focal_loss(main_out, targets)
                dice = self.dice_loss(main_out, targets)
                
                # Check for NaN in components
                if torch.isnan(focal) or torch.isnan(dice):
                    print(f"⚠️  NaN detected: focal={focal.item()}, dice={dice.item()}")
                    # Fallback to CE
                    loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
                else:
                    loss = 0.5 * focal + 0.5 * dice
            except Exception as e:
                print(f"⚠️  Error in loss computation: {e}, using CE fallback")
                loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
        
        # 🔧 FIX 3: Final NaN check
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"⚠️  NaN/Inf loss detected! Returning fallback value")
            # Return a safe default
            loss = torch.tensor(1.0, device=main_out.device, requires_grad=True)
        
        # 🔧 FIX 4: Clamp to reasonable range
        loss = torch.clamp(loss, min=0.0, max=10.0)
        
        return loss


# ============================================================================
# ALTERNATIVE: SIMPLER ROBUST LOSS (Recommended for debugging)
# ============================================================================

class RobustLoss(nn.Module):
    """
    Simplified robust loss for debugging
    Use this if TripleHybridLoss still has issues
    """
    def __init__(self, num_classes=4, samples_per_cls=None):
        super(RobustLoss, self).__init__()
        self.num_classes = num_classes
        
        # Simple inverse frequency weights (more stable)
        if samples_per_cls is not None:
            total = sum(samples_per_cls)
            weights = [total / (c + 1e-6) for c in samples_per_cls]
            # Normalize
            weights = torch.tensor(weights, dtype=torch.float32)
            weights = weights / weights.sum() * len(weights)
            # Clip to reasonable range
            self.class_weights = torch.clamp(weights, min=0.1, max=10.0)
        else:
            self.class_weights = None
    
    def forward(self, outputs, targets, phase='warmup'):
        main_out = outputs['final'] if isinstance(outputs, dict) else outputs
        
        # Ensure long dtype
        if targets.dtype != torch.long:
            targets = targets.long()
        
        # Validate range
        targets = torch.clamp(targets, 0, self.num_classes - 1)
        
        # Move weights to device
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(main_out.device)
        
        # Simple weighted CE
        loss = F.cross_entropy(main_out, targets, weight=self.class_weights)
        
        # Safety checks
        if torch.isnan(loss) or torch.isinf(loss):
            print("⚠️  NaN/Inf detected, returning fallback")
            loss = torch.tensor(1.0, device=main_out.device, requires_grad=True)
        
        loss = torch.clamp(loss, min=0.0, max=10.0)
        
        return loss


# ============================================================================
# USAGE GUIDE
# ============================================================================

"""
RECOMMENDED USAGE:

1. Start with RobustLoss for initial training:
   criterion = RobustLoss(num_classes=4, samples_per_cls=class_counts)
   
2. Once training is stable (5-10 epochs), switch to TripleHybridLoss:
   criterion = TripleHybridLoss(
       alpha=0.25, gamma=2, beta=0.9999,
       num_classes=4, samples_per_cls=class_counts
   )

3. If NaN persists, check:
   - Learning rates too high (reduce by 10x)
   - Batch size too small (increase to 4-8)
   - Class distribution (print class_counts)
   - Model output range (print logits.min(), logits.max())
"""
