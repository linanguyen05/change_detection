"""
MODEL ADAPTER - Chuyển đổi từ Binary sang 4-class Output
Modify existing model architecture to support multi-class segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiClassAdapter(nn.Module):
    """
    Wrapper để chuyển model từ binary (num_classes=1) 
    sang 4-class segmentation (num_classes=4)
    
    Sử dụng khi không muốn modify model.py trực tiếp
    """
    
    def __init__(self, base_model, num_classes=4):
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes
        
        # Thay thế final layer của decoder
        # Giả sử decoder output có 320 channels
        self.final_conv = nn.Sequential(
            nn.Conv2d(320, 256, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )
        
    def forward(self, x1, x2):
        # Get features from base model decoder
        output = self.base_model(x1, x2)
        
        # Get final feature map before classification head
        # Assuming base model outputs dict with 'final' key
        if isinstance(output, dict):
            features = output.get('final', None)
            
            # Replace final classification
            final_logits = self.final_conv(features)
            
            # Update output
            output['final'] = final_logits
            
            # Handle auxiliary outputs if present
            if 'aux' in output and len(output['aux']) > 0:
                # Also modify aux outputs
                aux_new = []
                for aux_feat in output['aux']:
                    # Upsample/modify aux features to match resolution
                    aux_logits = self.final_conv(aux_feat)
                    aux_new.append(aux_logits)
                output['aux'] = aux_new
        
        return output

# ============================================================================
# MODIFIED UNET++ DECODER FOR 4-CLASS OUTPUT
# ============================================================================

def modify_decoder_for_multiclass(decoder, num_classes=4):
    """
    Modify existing UNetPlusPlusDecoder to output num_classes channels.
    Replaces final_head and each entry in aux_heads (ModuleDict).
    """
    # Replace final_head (Conv2d with 1 output channel → num_classes)
    if hasattr(decoder, 'final_head'):
        in_ch = decoder.final_head.in_channels
        decoder.final_head = nn.Conv2d(in_ch, num_classes, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(decoder.final_head.weight)
        nn.init.constant_(decoder.final_head.bias, 0)

    # Replace each auxiliary head in the ModuleDict
    if hasattr(decoder, 'aux_heads'):
        for key, head in decoder.aux_heads.items():
            in_ch = head.in_channels
            decoder.aux_heads[key] = nn.Conv2d(in_ch, num_classes, kernel_size=1, bias=True)
            nn.init.xavier_uniform_(decoder.aux_heads[key].weight)
            nn.init.constant_(decoder.aux_heads[key].bias, 0)

    return decoder

# ============================================================================
# QUICK FIX FOR EXISTING MODEL
# ============================================================================

def convert_model_to_multiclass(model, num_classes=4):
    """
    Quick conversion of existing binary model to multi-class
    
    Usage:
        model = ChangeDetectionModel_v3_Optimized(pretrained=True)
        model = convert_model_to_multiclass(model, num_classes=4)
    """
    
    # Try to modify decoder
    if hasattr(model, 'unetpp_decoder'):
        model.unetpp_decoder = modify_decoder_for_multiclass(
            model.unetpp_decoder, 
            num_classes
        )
    
    # Alternatively, wrap with adapter
    # return MultiClassAdapter(model, num_classes)
    
    return model

# ============================================================================
# DIRECT MODIFICATION OF MODEL.PY
# ============================================================================

"""
Để modify model.py trực tiếp, thay đổi UNetPlusPlusDecoder:

class UNetPlusPlusDecoder(nn.Module):
    def __init__(self, channels=[320, 320, 320, 320, 320], num_classes=4):  # Thêm num_classes
        super().__init__()
        ...
        
        # Final prediction head (thay vì num_classes=1)
        self.final_conv = nn.Sequential(
            nn.Conv2d(channels[0], channels[0] // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(max(1, channels[0] // 16), channels[0] // 2),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(channels[0] // 2, num_classes, kernel_size=1)  # 4 classes
        )
        
        # Auxiliary heads (nếu có)
        self.aux_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, ch // 2, 3, padding=1, bias=False),
                nn.GroupNorm(max(1, ch // 16), ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(ch // 2, num_classes, 1)  # 4 classes
            )
            for ch in channels[1:3]  # Intermediate levels
        ])

class ChangeDetectionModel_v3_Optimized(nn.Module):
    def __init__(self, pretrained=True, num_classes=4):  # Thêm num_classes parameter
        super().__init__()
        ...
        self.unetpp_decoder = UNetPlusPlusDecoder(
            channels=[320, 320, 320, 320, 320],
            num_classes=num_classes  # Pass to decoder
        )
"""

# ============================================================================
# LABEL CONVERSION UTILITIES
# ============================================================================

def convert_labels_binary_to_multiclass(labels):
    """
    Convert binary labels (0/1) to multi-class (0/1/2/3)
    
    Nếu chỉ có binary labels, có thể:
    - Giữ nguyên: 0 = no damage, 1 = any damage
    - Hoặc map dựa vào intensity: 0 = no, 1-85 = minor, 86-170 = major, 171-255 = destroyed
    """
    # Simple mapping
    return labels  # Keep as is if already 0-3
    
def convert_labels_multiclass_to_binary(labels):
    """
    Convert multi-class (0/1/2/3) to binary (0/1)
    0: no damage → 0
    1,2,3: any damage → 1
    """
    return (labels > 0).long()

# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == '__main__':
    """
    Example: Load existing model and convert to 4-class
    """
    
    # Option 1: Use adapter (no modification to model.py)
    from model import DisasterCDNet
    
    base_model = DisasterCDNet(pretrained=True)
    model = MultiClassAdapter(base_model, num_classes=4)
    
    print(f"✓ Model converted to {4}-class output")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Test forward pass
    x1 = torch.randn(2, 3, 1024, 1024)
    x2 = torch.randn(2, 3, 1024, 1024)
    
    output = model(x1, x2)
    print(f"  Output shape: {output['final'].shape}")  # Should be (2, 4, 1024, 1024)
    
    # Option 2: Direct modification
    model2 = DisasterCDNet(pretrained=True)
    model2 = convert_model_to_multiclass(model2, num_classes=4)
    
    print(f"\n✓ Model directly modified")
    output2 = model2(x1, x2)
    print(f"  Output shape: {output2['final'].shape}")
