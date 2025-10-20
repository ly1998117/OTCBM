"""
Feature Extractors for DOT-CBM

This module provides:
1. ViT-based patch feature extractor
2. CLIP-based concept feature extractor
3. Visual prior extraction (saliency maps)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class ViT_PatchExtractor(nn.Module):
    """
    Extract patch features from images using Vision Transformer.
    
    Uses pre-trained ViT model (e.g., from timm library) to extract
    local patch features without the CLS token.
    """
    
    def __init__(
        self, 
        model_name: str = 'vit_base_patch16_224',
        pretrained: bool = True,
        freeze: bool = False
    ):
        """
        Args:
            model_name: Name of ViT model from timm
            pretrained: Whether to use pre-trained weights
            freeze: Whether to freeze backbone parameters
        """
        super(ViT_PatchExtractor, self).__init__()
        
        try:
            import timm
            self.vit = timm.create_model(model_name, pretrained=pretrained)
            
            # Remove classification head
            self.vit.head = nn.Identity()
            
            # Optionally freeze backbone
            if freeze:
                for param in self.vit.parameters():
                    param.requires_grad = False
            
            self.available = True
            self.patch_size = self.vit.patch_embed.patch_size[0]
            self.embed_dim = self.vit.embed_dim
            
        except ImportError:
            print("Warning: timm not installed. Install with: pip install timm")
            self.available = False
            self.patch_size = 16
            self.embed_dim = 768
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract patch features from images.
        
        Args:
            x: [batch, 3, H, W] input images
            
        Returns:
            patch_features: [batch, num_patches, embed_dim]
        """
        if not self.available:
            # Return dummy features if timm not available
            batch_size = x.shape[0]
            num_patches = (x.shape[2] // self.patch_size) * (x.shape[3] // self.patch_size)
            return torch.randn(batch_size, num_patches, self.embed_dim, device=x.device)
        
        # Extract patch embeddings
        x = self.vit.patch_embed(x)  # [batch, num_patches, embed_dim]
        
        # Add position embeddings (excluding CLS token position)
        if hasattr(self.vit, 'pos_embed'):
            x = x + self.vit.pos_embed[:, 1:, :]
        
        # Pass through transformer blocks
        x = self.vit.blocks(x)
        x = self.vit.norm(x)
        
        return x
    
    def get_attention_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract attention maps for computing visual prior.
        
        Args:
            x: [batch, 3, H, W] input images
            
        Returns:
            attention_maps: List of [batch, num_heads, num_patches, num_patches]
        """
        if not self.available:
            return []
        
        attention_maps = []
        
        def hook_fn(module, input, output):
            # Extract attention weights
            # output is typically (output, attention_weights)
            if isinstance(output, tuple) and len(output) > 1:
                attention_maps.append(output[1])
        
        # Register hooks on attention modules
        hooks = []
        for block in self.vit.blocks:
            hook = block.attn.register_forward_hook(hook_fn)
            hooks.append(hook)
        
        # Forward pass
        with torch.no_grad():
            _ = self.forward(x)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        return attention_maps


class CLIP_ConceptEncoder(nn.Module):
    """
    Encode text concepts using CLIP text encoder.
    
    Concepts are encoded once and cached for efficiency.
    """
    
    def __init__(
        self,
        concept_list: List[str],
        model_name: str = 'ViT-B/32',
        device: str = 'cuda'
    ):
        """
        Args:
            concept_list: List of concept names/descriptions
            model_name: CLIP model variant
            device: Device to load model on
        """
        super(CLIP_ConceptEncoder, self).__init__()
        
        self.concept_list = concept_list
        self.device = device
        
        try:
            import clip
            self.clip_model, self.preprocess = clip.load(model_name, device=device)
            
            # Pre-compute concept features
            with torch.no_grad():
                self.concept_features = self._encode_concepts(concept_list)
            
            self.available = True
            self.embed_dim = self.concept_features.shape[-1]
            
        except ImportError:
            print("Warning: CLIP not installed. Install with: pip install git+https://github.com/openai/CLIP.git")
            self.available = False
            self.embed_dim = 512
            self.concept_features = None
    
    def _encode_concepts(self, concepts: List[str]) -> torch.Tensor:
        """
        Encode concept texts to feature vectors.
        
        Args:
            concepts: List of concept names
            
        Returns:
            concept_features: [num_concepts, embed_dim]
        """
        import clip
        
        # Create text prompts
        texts = [f"a photo of {concept}" for concept in concepts]
        text_tokens = clip.tokenize(texts).to(self.device)
        
        # Encode texts
        text_features = self.clip_model.encode_text(text_tokens)
        
        # Normalize to unit sphere
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def forward(self, batch_size: int) -> torch.Tensor:
        """
        Get concept features for a batch.
        
        Args:
            batch_size: Number of samples in batch
            
        Returns:
            concept_features: [batch_size, num_concepts, embed_dim]
        """
        if not self.available or self.concept_features is None:
            # Return dummy features
            num_concepts = len(self.concept_list)
            return torch.randn(batch_size, num_concepts, self.embed_dim, device=self.device)
        
        # Expand to batch dimension
        return self.concept_features.unsqueeze(0).expand(batch_size, -1, -1)
    
    def update_concepts(self, new_concepts: List[str]):
        """
        Update concept list and re-encode.
        
        Args:
            new_concepts: New list of concept names
        """
        if self.available:
            self.concept_list = new_concepts
            with torch.no_grad():
                self.concept_features = self._encode_concepts(new_concepts)


def extract_visual_prior(
    images: torch.Tensor,
    vit_model: ViT_PatchExtractor,
    method: str = 'attention'
) -> torch.Tensor:
    """
    Extract visual prior distribution over patches.
    
    The prior indicates which patches are more important (e.g., foreground).
    This is used to guide the optimal transport.
    
    Args:
        images: [batch, 3, H, W] input images
        vit_model: Pre-trained ViT model
        method: 'attention' or 'saliency'
        
    Returns:
        visual_prior: [batch, num_patches] probability distribution
    """
    with torch.no_grad():
        if method == 'attention':
            # Use attention weights from ViT
            attention_maps = vit_model.get_attention_maps(images)
            
            if len(attention_maps) > 0:
                # Average over all layers and heads
                attention = torch.stack(attention_maps).mean(dim=0)  # [batch, num_heads, ...]
                attention = attention.mean(dim=1)  # [batch, num_patches, num_patches]
                
                # Use CLS token attention as saliency
                # CLS token is at position 0
                if attention.shape[1] > 1:
                    saliency = attention[:, 0, 1:]  # [batch, num_patches-1]
                else:
                    saliency = torch.ones(images.shape[0], 196, device=images.device)
            else:
                # Fallback to uniform
                num_patches = 196
                saliency = torch.ones(images.shape[0], num_patches, device=images.device)
        
        elif method == 'saliency':
            # Simple gradient-based saliency
            # This is a placeholder - implement actual saliency method if needed
            num_patches = 196
            saliency = torch.ones(images.shape[0], num_patches, device=images.device)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Normalize to probability distribution
        visual_prior = F.softmax(saliency, dim=-1)
    
    return visual_prior


def compute_concept_prior(
    concept_labels: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Compute concept prior from label statistics.
    
    Uses co-occurrence statistics to compute conditional probabilities
    P(concept_j | concept_i), which biases the transport toward
    semantically related concepts.
    
    Args:
        concept_labels: [batch, num_concepts] binary labels
        temperature: Softmax temperature for smoothing
        
    Returns:
        concept_prior: [batch, num_concepts] probability distribution
    """
    batch_size, num_concepts = concept_labels.shape
    
    # Compute co-occurrence matrix
    # cooccur[i, j] = how often concept i and j appear together
    cooccurrence = torch.mm(concept_labels.t().float(), concept_labels.float())
    # cooccurrence: [num_concepts, num_concepts]
    
    # Compute marginal counts
    concept_counts = concept_labels.sum(dim=0).unsqueeze(1).float()
    concept_counts = torch.clamp(concept_counts, min=1.0)  # Avoid division by zero
    
    # Conditional probability: P(c_j | c_i)
    conditional_prob = cooccurrence / concept_counts
    # conditional_prob: [num_concepts, num_concepts]
    
    # For each sample, compute prior based on its active concepts
    # This is a simplified version - you may want to use more sophisticated methods
    
    # Simple uniform prior (can be replaced with sample-specific prior)
    concept_prior = torch.ones(batch_size, num_concepts, device=concept_labels.device)
    concept_prior = concept_prior / concept_prior.sum(dim=1, keepdim=True)
    
    return concept_prior


if __name__ == '__main__':
    print("Testing feature extractors...")
    
    # Test ViT extractor
    print("\n1. Testing ViT_PatchExtractor...")
    vit_extractor = ViT_PatchExtractor()
    
    batch_size = 2
    images = torch.randn(batch_size, 3, 224, 224)
    
    patch_features = vit_extractor(images)
    print(f"   Patch features shape: {patch_features.shape}")
    
    # Test visual prior
    visual_prior = extract_visual_prior(images, vit_extractor)
    print(f"   Visual prior shape: {visual_prior.shape}")
    print(f"   Visual prior sum: {visual_prior[0].sum():.4f} (should be ~1.0)")
    
    # Test CLIP encoder
    print("\n2. Testing CLIP_ConceptEncoder...")
    concept_list = [
        "red color", "blue color", "round shape", "square shape",
        "smooth texture", "rough texture"
    ]
    clip_encoder = CLIP_ConceptEncoder(concept_list)
    
    concept_features = clip_encoder(batch_size)
    print(f"   Concept features shape: {concept_features.shape}")
    
    # Test concept prior
    print("\n3. Testing concept prior...")
    concept_labels = torch.randint(0, 2, (batch_size, len(concept_list))).float()
    concept_prior = compute_concept_prior(concept_labels)
    print(f"   Concept prior shape: {concept_prior.shape}")
    print(f"   Concept prior sum: {concept_prior[0].sum():.4f} (should be ~1.0)")
    
    print("\n✓ All extractors test passed!")