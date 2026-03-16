"""
CLASS-BALANCED BATCH SAMPLER - Ensure every batch sees Class 1

TIER 2 SOLUTION: Data-level balancing

Key idea: Random sampling often creates batches with 0 Class 1 samples
This sampler GUARANTEES Class 1 appears in most batches
"""

import torch
from torch.utils.data import Sampler, DataLoader
import numpy as np
from collections import defaultdict


class ClassBalancedBatchSampler(Sampler):
    """
    Ensures each batch contains samples from rare classes
    
    Strategy:
    - Force at least 1 Class 1 sample per batch (if available)
    - Fill rest with balanced mix of other classes
    
    Args:
        dataset: PyTorch dataset with 'label' field
        batch_size: Batch size
        samples_per_epoch: How many samples to use per epoch (None = all)
        class_1_boost: How many Class 1 samples per batch (1-2 recommended)
    """
    
    def __init__(self, dataset, batch_size=4, samples_per_epoch=None, 
                 class_1_boost=1, verbose=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.class_1_boost = class_1_boost
        self.samples_per_epoch = samples_per_epoch or len(dataset)
        
        # Build index of samples by class
        self.class_indices = self._build_class_index(verbose)
        
        self.num_batches = self.samples_per_epoch // batch_size
    
    def _build_class_index(self, verbose=True):
        """
        Group dataset indices by which classes they contain
        
        Returns:
            dict: {class_id: [sample_indices]}
        """
        print("Building class index for balanced sampling...")
        
        class_indices = defaultdict(list)
        
        for idx in range(len(self.dataset)):
            sample = self.dataset[idx]
            label = sample['label']
            
            # Convert to numpy if needed
            if isinstance(label, torch.Tensor):
                label = label.numpy()
            
            # Find unique classes in this sample
            unique_classes = np.unique(label)
            
            # Priority assignment: assign to RAREST class present
            # Priority order: 3 > 1 > 2 > 0
            priority_order = [3, 1, 2, 0]
            
            for c in priority_order:
                if c in unique_classes:
                    class_indices[c].append(idx)
                    break  # Only assign to one class
        
        if verbose:
            print("="*80)
            print("CLASS INDEX BUILT:")
            for c in range(4):
                n = len(class_indices[c])
                print(f"  Class {c}: {n:,} samples ({n/len(self.dataset)*100:.2f}%)")
            print("="*80)
        
        return class_indices
    
    def __iter__(self):
        """
        Generate batches with guaranteed Class 1 representation
        """
        # Shuffle indices within each class
        shuffled_indices = {
            c: np.random.permutation(indices).tolist()
            for c, indices in self.class_indices.items()
        }
        
        # Pointers for each class
        pointers = {c: 0 for c in range(4)}
        
        for batch_idx in range(self.num_batches):
            batch = []
            
            # Step 1: Add Class 1 samples (guaranteed)
            if len(shuffled_indices[1]) > 0:
                for _ in range(self.class_1_boost):
                    if pointers[1] >= len(shuffled_indices[1]):
                        # Reshuffle if exhausted
                        shuffled_indices[1] = np.random.permutation(
                            self.class_indices[1]
                        ).tolist()
                        pointers[1] = 0
                    
                    idx = shuffled_indices[1][pointers[1]]
                    batch.append(idx)
                    pointers[1] += 1
            
            # Step 2: Add Class 3 sample (if space)
            if len(batch) < self.batch_size and len(shuffled_indices[3]) > 0:
                if pointers[3] >= len(shuffled_indices[3]):
                    shuffled_indices[3] = np.random.permutation(
                        self.class_indices[3]
                    ).tolist()
                    pointers[3] = 0
                
                idx = shuffled_indices[3][pointers[3]]
                batch.append(idx)
                pointers[3] += 1
            
            # Step 3: Fill rest with Class 2 and 0
            while len(batch) < self.batch_size:
                # 60% Class 2, 40% Class 0
                if np.random.rand() < 0.6 and len(shuffled_indices[2]) > 0:
                    c = 2
                else:
                    c = 0
                
                if pointers[c] >= len(shuffled_indices[c]):
                    shuffled_indices[c] = np.random.permutation(
                        self.class_indices[c]
                    ).tolist()
                    pointers[c] = 0
                
                idx = shuffled_indices[c][pointers[c]]
                batch.append(idx)
                pointers[c] += 1
            
            # Shuffle within batch (avoid positional bias)
            np.random.shuffle(batch)
            
            for idx in batch:
                yield idx
    
    def __len__(self):
        return self.samples_per_epoch


class OversamplingStrategy:
    """
    TIER 2 SOLUTION: Oversample rare classes
    
    Creates a modified dataset with duplicated rare class samples
    """
    
    @staticmethod
    def create_balanced_indices(dataset, target_ratio=0.1, verbose=True):
        """
        Oversample Class 1 and 3 to reach target_ratio of total samples
        
        Args:
            dataset: PyTorch dataset
            target_ratio: Target percentage for rare classes (0.1 = 10%)
        
        Returns:
            List of indices (with duplicates for oversampled classes)
        """
        print(f"Creating oversampled indices (target ratio: {target_ratio*100:.1f}%)...")
        
        # Group by class
        class_indices = defaultdict(list)
        
        for idx in range(len(dataset)):
            sample = dataset[idx]
            label = sample['label']
            
            if isinstance(label, torch.Tensor):
                label = label.numpy()
            
            unique_classes = np.unique(label)
            
            # Assign to rarest class
            for c in [3, 1, 2, 0]:
                if c in unique_classes:
                    class_indices[c].append(idx)
                    break
        
        # Calculate how many times to repeat Class 1 and 3
        total_samples = len(dataset)
        
        n_class_1 = len(class_indices[1])
        n_class_3 = len(class_indices[3])
        
        # Target: Class 1 should be target_ratio of total
        target_class_1 = int(total_samples * target_ratio)
        target_class_3 = int(total_samples * target_ratio * 0.5)  # Half of Class 1
        
        repeat_class_1 = max(1, target_class_1 // (n_class_1 + 1))
        repeat_class_3 = max(1, target_class_3 // (n_class_3 + 1))
        
        if verbose:
            print("="*80)
            print("OVERSAMPLING STRATEGY:")
            print(f"  Class 1: {n_class_1} samples → repeat {repeat_class_1}x → {n_class_1 * repeat_class_1} samples")
            print(f"  Class 3: {n_class_3} samples → repeat {repeat_class_3}x → {n_class_3 * repeat_class_3} samples")
            print(f"  Total samples: {total_samples} → {total_samples + n_class_1*(repeat_class_1-1) + n_class_3*(repeat_class_3-1)}")
            print("="*80)
        
        # Build oversampled index list
        indices = []
        
        # Add all original samples
        indices.extend(range(len(dataset)))
        
        # Add duplicates of Class 1
        for _ in range(repeat_class_1 - 1):
            indices.extend(class_indices[1])
        
        # Add duplicates of Class 3
        for _ in range(repeat_class_3 - 1):
            indices.extend(class_indices[3])
        
        # Shuffle
        np.random.shuffle(indices)
        
        return indices


class ProgressiveOversamplingScheduler:
    """
    TIER 3 SOLUTION: Gradually increase oversampling over epochs
    
    Start with mild oversampling, increase as training progresses
    """
    
    def __init__(self, dataset, total_epochs=15):
        self.dataset = dataset
        self.total_epochs = total_epochs
        self.current_epoch = 0
    
    def get_current_sampler(self, batch_size):
        """
        Get sampler for current epoch with progressive oversampling
        """
        # Epoch 0-5: No oversampling (learn from natural distribution)
        # Epoch 6-10: 2x oversampling for Class 1
        # Epoch 11-15: 5x oversampling for Class 1
        
        if self.current_epoch < 5:
            # Regular balanced sampling
            return ClassBalancedBatchSampler(
                self.dataset, 
                batch_size=batch_size,
                class_1_boost=1
            )
        elif self.current_epoch < 10:
            # Moderate oversampling
            indices = OversamplingStrategy.create_balanced_indices(
                self.dataset, 
                target_ratio=0.05,
                verbose=False
            )
            subset = torch.utils.data.Subset(self.dataset, indices)
            return ClassBalancedBatchSampler(
                subset,
                batch_size=batch_size,
                class_1_boost=1
            )
        else:
            # Aggressive oversampling
            indices = OversamplingStrategy.create_balanced_indices(
                self.dataset,
                target_ratio=0.15,
                verbose=False
            )
            subset = torch.utils.data.Subset(self.dataset, indices)
            return ClassBalancedBatchSampler(
                subset,
                batch_size=batch_size,
                class_1_boost=2  # Force 2 Class 1 samples per batch
            )
    
    def step(self):
        """Call at end of each epoch"""
        self.current_epoch += 1


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

"""
OPTION 1: Simple Balanced Batch Sampler (RECOMMENDED FIRST TRY)

Replace in train.py:

    # OLD CODE:
    train_loader = DataLoader(
        train_dataset, 
        batch_size=Config.BATCH_SIZE, 
        shuffle=True,  # ← Remove this
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    # NEW CODE:
    sampler = ClassBalancedBatchSampler(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        class_1_boost=1  # 1 Class 1 sample per batch
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,  # ← Use custom sampler
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )


OPTION 2: With Oversampling (MORE AGGRESSIVE)

    # Create oversampled indices
    oversampled_indices = OversamplingStrategy.create_balanced_indices(
        train_dataset,
        target_ratio=0.1  # Class 1 will be 10% of data
    )
    
    # Create subset
    train_subset = torch.utils.data.Subset(train_dataset, oversampled_indices)
    
    # Use balanced sampler on subset
    sampler = ClassBalancedBatchSampler(
        train_subset,
        batch_size=Config.BATCH_SIZE,
        class_1_boost=1
    )
    
    train_loader = DataLoader(
        train_subset,
        batch_sampler=sampler,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )


OPTION 3: Progressive Oversampling (BEST FOR LONG TRAINING)

    # Create scheduler
    sampler_scheduler = ProgressiveOversamplingScheduler(
        train_dataset,
        total_epochs=Config.EPOCHS
    )
    
    # In training loop:
    for epoch in range(Config.EPOCHS):
        # Get sampler for this epoch
        sampler = sampler_scheduler.get_current_sampler(Config.BATCH_SIZE)
        
        train_loader = DataLoader(
            ...,
            batch_sampler=sampler,
            ...
        )
        
        # Train epoch
        train_one_epoch(...)
        
        # Step scheduler
        sampler_scheduler.step()


MONITORING:

Add to training loop to verify Class 1 is appearing:

    # After each batch:
    class_1_count = (batch['label'] == 1).sum().item()
    if batch_idx % 50 == 0:
        print(f"Batch {batch_idx}: Class 1 pixels = {class_1_count}")

Expected behavior:
- Before: Many batches with 0 Class 1 pixels
- After: Almost every batch has >0 Class 1 pixels
"""


# ============================================================================
# DEBUGGING UTILITIES
# ============================================================================

def test_sampler(dataset, sampler, num_batches=100):
    """
    Test sampler to verify Class 1 distribution
    """
    print("Testing sampler...")
    
    class_1_per_batch = []
    total_pixels_per_batch = []
    
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0
    )
    
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= num_batches:
            break
        
        labels = batch['label']
        
        class_1_pixels = (labels == 1).sum().item()
        total_pixels = labels.numel()
        
        class_1_per_batch.append(class_1_pixels)
        total_pixels_per_batch.append(total_pixels)
    
    # Statistics
    class_1_per_batch = np.array(class_1_per_batch)
    total_pixels_per_batch = np.array(total_pixels_per_batch)
    
    print("="*80)
    print("SAMPLER TEST RESULTS:")
    print(f"  Batches tested: {num_batches}")
    print(f"  Batches with Class 1: {(class_1_per_batch > 0).sum()} ({(class_1_per_batch > 0).sum()/num_batches*100:.1f}%)")
    print(f"  Avg Class 1 pixels per batch: {class_1_per_batch.mean():.1f}")
    print(f"  Max Class 1 pixels in a batch: {class_1_per_batch.max()}")
    print(f"  Min Class 1 pixels in a batch: {class_1_per_batch.min()}")
    print(f"  Batches with 0 Class 1: {(class_1_per_batch == 0).sum()}")
    print("="*80)


if __name__ == '__main__':
    """
    Test script - run this to verify sampler works
    """
    print("This is a test - replace with actual dataset")
    
    # Mock dataset for testing
    class MockDataset:
        def __init__(self, n=1000):
            self.n = n
        
        def __len__(self):
            return self.n
        
        def __getitem__(self, idx):
            # Simulate class distribution
            if idx % 100 < 8:  # 8% Class 1
                label = torch.ones(512, 512, dtype=torch.long)
            elif idx % 100 < 50:  # 42% Class 2
                label = torch.ones(512, 512, dtype=torch.long) * 2
            else:  # 50% Class 0
                label = torch.zeros(512, 512, dtype=torch.long)
            
            return {
                'pre': torch.randn(3, 512, 512),
                'post': torch.randn(3, 512, 512),
                'label': label
            }
    
    # Test
    dataset = MockDataset(1000)
    sampler = ClassBalancedBatchSampler(dataset, batch_size=4, class_1_boost=1)
    
    test_sampler(dataset, sampler, num_batches=50)
