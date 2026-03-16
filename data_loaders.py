"""
DATASET LOADERS - xBD, BRIGHT, EBD, RescueNet
Unified interface for loading disaster damage assessment datasets
"""

import os
import json
import numpy as np
import cv2
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm.auto import tqdm
from shapely.wkt import loads as wkt_loads
from shapely.geometry import Polygon
import rasterio
from PIL import Image

# ============================================================================
# xBD DATASET LOADER
# ============================================================================

def load_xbd_data(root_dir: str) -> List[Dict]:
    """
    Load xBD dataset
    
    Structure:
        xBD/
        ├── train/
        │   ├── images/
        │   │   ├── hurricane-matthew_00000000_pre_disaster.png
        │   │   ├── hurricane-matthew_00000000_post_disaster.png
        │   └── labels/
        │       └── hurricane-matthew_00000000_post_disaster.json
        └── test/ (same structure)
    
    JSON format:
        {
            "features": [
                {
                    "properties": {
                        "feature_type": "building",
                        "subtype": "no-damage" | "minor-damage" | "major-damage" | "destroyed",
                        "uid": "..."
                    },
                    "wkt": "POLYGON ((x1 y1, x2 y2, ...))"
                }
            ]
        }
    
    Label mapping:
        - no-damage → 0
        - minor-damage → 1
        - major-damage → 2
        - destroyed → 3
    """
    
    data_list = []
    root = Path(root_dir)
    
    # Process train and test
    for split in ['train', 'test']:
        split_dir = root / split
        if not split_dir.exists():
            continue
        
        images_dir = split_dir / 'images'
        labels_dir = split_dir / 'labels'
        
        if not images_dir.exists() or not labels_dir.exists():
            continue
        
        # Find all post-disaster images
        post_images = sorted(images_dir.glob('*_post_disaster.png'))
        
        print(f"Processing {split} split: {len(post_images)} images...")
        
        for post_img_path in tqdm(post_images):
            # Get corresponding pre-disaster image
            pre_img_path = str(post_img_path).replace('_post_disaster', '_pre_disaster')
            pre_img_path = Path(pre_img_path)
            
            if not pre_img_path.exists():
                print(f"Warning: Pre-disaster image not found for {post_img_path.name}")
                continue
            
            # Get corresponding label JSON
            label_json_path = labels_dir / post_img_path.name.replace('.png', '.json')
            
            if not label_json_path.exists():
                print(f"Warning: Label not found for {post_img_path.name}")
                continue
            
            # Generate mask from JSON
            try:
                mask = json_to_mask(label_json_path, post_img_path)
            except Exception as e:
                print(f"Error processing {label_json_path.name}: {e}")
                continue
            
            # Add to data list
            data_list.append({
                'pre_image': str(pre_img_path),
                'post_image': str(post_img_path),
                'label': mask,  # Numpy array
                'source': 'xBD',
                'split': split
            })
    
    return data_list

def json_to_mask(json_path: Path, image_path: Path) -> np.ndarray:
    """
    Convert xBD JSON annotations to mask
    
    Returns:
        mask: (H, W) numpy array with values 0-3
    """
    # Load image to get dimensions
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    
    # Initialize mask
    mask = np.zeros((h, w), dtype=np.uint8)
    
    # Load JSON
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Damage level mapping
    damage_map = {
        'no-damage': 0,
        'minor-damage': 1,
        'major-damage': 2,
        'destroyed': 3
    }
    
    # Process each building
    for feature in data.get('features', []):
        props = feature.get('properties', {})
        
        # Skip if not a building
        if props.get('feature_type') != 'building':
            continue
        
        # Get damage level
        subtype = props.get('subtype', 'no-damage')
        damage_level = damage_map.get(subtype, 0)
        
        # Get polygon from WKT
        wkt = feature.get('wkt', '')
        if not wkt:
            continue
        
        try:
            polygon = wkt_loads(wkt)
            
            # Convert to pixel coordinates
            coords = np.array(polygon.exterior.coords, dtype=np.int32)
            
            # Fill polygon on mask
            cv2.fillPoly(mask, [coords], damage_level)
        except Exception as e:
            print(f"Warning: Failed to parse polygon: {e}")
            continue
    
    return mask

# ============================================================================
# BRIGHT DATASET LOADER
# ============================================================================

def load_bright_data(root_dir: str) -> List[Dict]:
    """
    Load BRIGHT dataset
    
    Structure:
        BRIGHT/
        ├── pre_event/
        │   ├── optical/
        │   │   └── *.tif
        │   └── sar/
        │       └── *.tif
        ├── post_event/
        │   ├── optical/
        │   │   └── *.tif
        │   └── sar/
        │       └── *.tif
        └── target/
            └── *.tif (damage masks)
    
    Note: BRIGHT uses GeoTIFF format and includes SAR data
    """
    
    data_list = []
    root = Path(root_dir)
    
    # Get all target masks
    target_dir = root / 'target'
    if not target_dir.exists():
        print(f"Warning: Target directory not found in {root_dir}")
        return data_list
    
    target_files = sorted(target_dir.glob('*.tif'))
    
    print(f"Processing BRIGHT dataset: {len(target_files)} images...")
    
    for target_path in tqdm(target_files):
        # Extract base name (e.g., "image_001")
        base_name = target_path.stem
        
        # Find corresponding pre/post optical images
        pre_optical = root / 'pre_event' / 'optical' / f"{base_name}.tif"
        post_optical = root / 'post_event' / 'optical' / f"{base_name}.tif"
        
        # Find corresponding SAR images (optional)
        pre_sar = root / 'pre_event' / 'sar' / f"{base_name}.tif"
        post_sar = root / 'post_event' / 'sar' / f"{base_name}.tif"
        
        if not pre_optical.exists() or not post_optical.exists():
            print(f"Warning: Optical images not found for {base_name}")
            continue
        
        # Load and normalize mask
        mask = load_geotiff(target_path)
        mask = normalize_bright_labels(mask)
        
        data_list.append({
            'pre_image': str(pre_optical),
            'post_image': str(post_optical),
            'label': mask,
            'source': 'BRIGHT',
            'has_sar': pre_sar.exists() and post_sar.exists(),
            'pre_sar': str(pre_sar) if pre_sar.exists() else None,
            'post_sar': str(post_sar) if post_sar.exists() else None
        })
    
    return data_list

def load_geotiff(path: Path) -> np.ndarray:
    """Load GeoTIFF file"""
    with rasterio.open(path) as src:
        img = src.read()  # (C, H, W)
        
        # Convert to (H, W, C) if multi-channel
        if img.ndim == 3:
            img = img.transpose(1, 2, 0)
        
        return img

def normalize_bright_labels(mask: np.ndarray) -> np.ndarray:
    """
    Normalize BRIGHT labels to 0-3 range
    BRIGHT may use different encoding - adjust as needed
    """
    # Assuming BRIGHT uses 0-3 already
    # If different, implement conversion here
    return np.clip(mask, 0, 3).astype(np.uint8)

# ============================================================================
# EBD DATASET LOADER
# ============================================================================

def load_ebd_data(root_dir: str, events: List[str] = None) -> List[Dict]:
    """
    Load EBD dataset (selected events)
    
    Structure:
        EBD/
        ├── EARTHQUAKE-TURKEY/
        │   ├── pre/
        │   │   └── *.png
        │   ├── post/
        │   │   └── *.png
        │   └── masks/
        │       └── *.png
        ├── HURRICANE-IAN/
        └── ...
    
    Default events:
        - EARTHQUAKE-TURKEY
        - HURRICANE-IAN
        - TEXAS-TORNADOES
        - MOUNT-SEMERU-ERUPTION
    
    Note: EBD is 512x512, labels are 1-4 (need to convert to 0-3)
    """
    
    if events is None:
        events = [
            'EARTHQUAKE-TURKEY',
            'HURRICANE-IAN',
            'TEXAS-TORNADOES',
            'MOUNT-SEMERU-ERUPTION'
        ]
    
    data_list = []
    root = Path(root_dir)
    
    for event in events:
        event_dir = root / event
        if not event_dir.exists():
            print(f"Warning: Event directory not found: {event}")
            continue
        
        pre_dir = event_dir / 'pre'
        post_dir = event_dir / 'post'
        mask_dir = event_dir / 'masks'
        
        if not all([pre_dir.exists(), post_dir.exists(), mask_dir.exists()]):
            print(f"Warning: Incomplete directory structure for {event}")
            continue
        
        # Get all masks
        mask_files = sorted(mask_dir.glob('*.png'))
        
        print(f"Processing {event}: {len(mask_files)} images...")
        
        for mask_path in tqdm(mask_files):
            # Find corresponding pre/post images
            base_name = mask_path.stem
            pre_path = pre_dir / f"{base_name}.png"
            post_path = post_dir / f"{base_name}.png"
            
            if not pre_path.exists() or not post_path.exists():
                print(f"Warning: Images not found for {base_name}")
                continue
            
            # Load mask and normalize labels
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            
            # EBD uses 1-4, convert to 0-3
            mask = normalize_ebd_labels(mask)
            
            data_list.append({
                'pre_image': str(pre_path),
                'post_image': str(post_path),
                'label': mask,
                'source': 'EBD',
                'event': event,
                'resolution': '512x512'  # Flag for upsampling
            })
    
    return data_list

def normalize_ebd_labels(mask: np.ndarray) -> np.ndarray:
    """
    Convert EBD labels (1-4) to standard (0-3)
    1 → 0 (no damage)
    2 → 1 (minor)
    3 → 2 (major)
    4 → 3 (destroyed)
    """
    mask = mask - 1  # Shift by 1
    mask = np.clip(mask, 0, 3).astype(np.uint8)
    return mask

# ============================================================================
# RESCUENET DATASET LOADER
# ============================================================================

def load_rescuenet_data(root_dir: str, tile_size: int = 1024) -> List[Dict]:
    """
    Load RescueNet dataset with sliding window tiling
    
    Structure:
        RescueNet/
        ├── train/
        │   ├── pre-img/
        │   │   └── *.jpg (4000x3000)
        │   ├── post-img/
        │   │   └── *.jpg
        │   └── label-img/
        │       └── *.png
        └── test/
    
    Note: RescueNet images are 4000x3000, need tiling to 1024x1024
    """
    
    data_list = []
    root = Path(root_dir)
    
    for split in ['train', 'test']:
        split_dir = root / split
        if not split_dir.exists():
            continue
        
        pre_dir = split_dir / 'pre-img'
        post_dir = split_dir / 'post-img'
        label_dir = split_dir / 'label-img'
        
        if not all([pre_dir.exists(), post_dir.exists(), label_dir.exists()]):
            continue
        
        # Get all labels
        label_files = sorted(label_dir.glob('*.png'))
        
        print(f"Processing RescueNet {split}: {len(label_files)} images...")
        
        for label_path in tqdm(label_files):
            base_name = label_path.stem
            
            # Find corresponding images
            # RescueNet uses .jpg for images
            pre_path = pre_dir / f"{base_name}.jpg"
            post_path = post_dir / f"{base_name}.jpg"
            
            if not pre_path.exists() or not post_path.exists():
                print(f"Warning: Images not found for {base_name}")
                continue
            
            # Load images and mask
            pre_img = cv2.imread(str(pre_path))
            post_img = cv2.imread(str(post_path))
            mask = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)
            
            # Tile into 1024x1024 patches
            tiles = tile_large_image(
                pre_img, post_img, mask,
                tile_size=tile_size,
                stride=tile_size  # Non-overlapping
            )
            
            # Add each tile as a separate sample
            for i, (pre_tile, post_tile, mask_tile) in enumerate(tiles):
                data_list.append({
                    'pre_image': pre_tile,  # Numpy array
                    'post_image': post_tile,
                    'label': mask_tile,
                    'source': 'RescueNet',
                    'parent': base_name,
                    'tile_idx': i
                })
    
    return data_list

def tile_large_image(
    pre_img: np.ndarray,
    post_img: np.ndarray,
    mask: np.ndarray,
    tile_size: int = 1024,
    stride: int = 1024
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Tile large images into smaller patches using sliding window
    
    Args:
        pre_img: Pre-disaster image (H, W, 3)
        post_img: Post-disaster image (H, W, 3)
        mask: Damage mask (H, W)
        tile_size: Size of each tile
        stride: Stride for sliding window
    
    Returns:
        List of (pre_tile, post_tile, mask_tile) tuples
    """
    h, w = pre_img.shape[:2]
    tiles = []
    
    for y in range(0, h - tile_size + 1, stride):
        for x in range(0, w - tile_size + 1, stride):
            # Extract tiles
            pre_tile = pre_img[y:y+tile_size, x:x+tile_size]
            post_tile = post_img[y:y+tile_size, x:x+tile_size]
            mask_tile = mask[y:y+tile_size, x:x+tile_size]
            
            # Skip if tile is mostly empty
            if mask_tile.sum() == 0:
                continue
            
            tiles.append((pre_tile, post_tile, mask_tile))
    
    return tiles

# ============================================================================
# UNIFIED LOADER
# ============================================================================

def load_all_datasets(config: Dict) -> List[Dict]:
    """
    Load all configured datasets
    
    Args:
        config: Dict with dataset paths
            {
                'xBD': '/path/to/xBD',
                'BRIGHT': '/path/to/BRIGHT',
                'EBD': '/path/to/EBD',
                'RescueNet': '/path/to/RescueNet'
            }
    
    Returns:
        Unified data list
    """
    
    data_list = []
    
    # Load xBD
    if 'xBD' in config and config['xBD']:
        print(f"\n{'='*70}")
        print("Loading xBD dataset...")
        print(f"{'='*70}")
        xbd_data = load_xbd_data(config['xBD'])
        data_list.extend(xbd_data)
        print(f"✓ Loaded {len(xbd_data)} samples from xBD")
    
    # Load BRIGHT
    if 'BRIGHT' in config and config['BRIGHT']:
        print(f"\n{'='*70}")
        print("Loading BRIGHT dataset...")
        print(f"{'='*70}")
        bright_data = load_bright_data(config['BRIGHT'])
        data_list.extend(bright_data)
        print(f"✓ Loaded {len(bright_data)} samples from BRIGHT")
    
    # Load EBD
    if 'EBD' in config and config['EBD']:
        print(f"\n{'='*70}")
        print("Loading EBD dataset...")
        print(f"{'='*70}")
        ebd_data = load_ebd_data(config['EBD'])
        data_list.extend(ebd_data)
        print(f"✓ Loaded {len(ebd_data)} samples from EBD")
    
    # Load RescueNet
    if 'RescueNet' in config and config['RescueNet']:
        print(f"\n{'='*70}")
        print("Loading RescueNet dataset...")
        print(f"{'='*70}")
        rescuenet_data = load_rescuenet_data(config['RescueNet'])
        data_list.extend(rescuenet_data)
        print(f"✓ Loaded {len(rescuenet_data)} samples from RescueNet")
    
    print(f"\n{'='*70}")
    print(f"Total samples loaded: {len(data_list)}")
    print(f"{'='*70}\n")
    
    # Print distribution by source
    from collections import Counter
    source_counts = Counter([d['source'] for d in data_list])
    for source, count in source_counts.items():
        print(f"  {source}: {count} samples")
    
    return data_list

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    """Test data loaders"""
    
    # Configure paths (adjust to your setup)
    config = {
        'xBD': '/kaggle/input/xbd/xBD',
        'BRIGHT': '/kaggle/input/bright/BRIGHT',
        'EBD': '/kaggle/input/ebd/EBD',
        'RescueNet': '/kaggle/input/rescuenet/RescueNet'
    }
    
    # Load all datasets
    data_list = load_all_datasets(config)
    
    print(f"\nSample data entry:")
    print(json.dumps(data_list[0], indent=2, default=str))
