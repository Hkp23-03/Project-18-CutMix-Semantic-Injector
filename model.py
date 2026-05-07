import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import SegformerForSemanticSegmentation, SegformerConfig
except ImportError:
    raise ImportError("Please install transformers: pip install transformers")

class SegFormerModel(nn.Module):
    """
    SegFormer Architecture for Semantic Segmentation.
    Leverages a hierarchical Transformer encoder and a lightweight All-MLP decoder.
    Provides excellent accuracy/efficiency trade-offs.
    """
    def __init__(self, num_classes, pretrained=True, freeze_encoder=False):
        super(SegFormerModel, self).__init__()
        
        if pretrained:
            # We use 'b0' which is the lightest variant to target <50ms constraints
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/mit-b0", 
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        else:
            config = SegformerConfig(num_labels=num_classes)
            self.model = SegformerForSemanticSegmentation(config)
            
        if freeze_encoder:
            for param in self.model.segformer.encoder.parameters():
                param.requires_grad = False

    def forward(self, x):
        # Segformer outputs a BaseModelOutput with 'logits'
        outputs = self.model(pixel_values=x)
        logits = outputs.logits
        
        # SegFormer outputs logits at 1/4th the resolution of the input.
        # We must upsample back to original resolution.
        upsampled_logits = F.interpolate(
            logits, 
            size=x.shape[-2:], # (height, width)
            mode="bilinear", 
            align_corners=False
        )
        return upsampled_logits
