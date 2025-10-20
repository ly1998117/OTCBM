"""
DOT-CBM: Disentangled Optimal Transport Concept Bottleneck Model

Paper: "Discovering Fine-Grained Visual-Concept Relations by 
        Disentangled Optimal Transport Concept Bottleneck Models"
Conference: CVPR 2025
ArXiv: https://arxiv.org/abs/2505.07209

This is an unofficial implementation based on the paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

try:
    from ot import sinkhorn
    OT_AVAILABLE = True
except ImportError:
    OT_AVAILABLE = False
    print("Warning: POT library not installed. Install with: pip install POT")


class DOT_CBM(nn.Module):
    """
    Disentangled Optimal Transport Concept Bottleneck Model
    
    This model learns fine-grained visual-concept relations through
    optimal transport between image patches and textual concepts.
    
    Args:
        num_patches (int): Number of image patches (e.g., 196 for ViT-B/16)
        num_concepts (int): Number of pre-defined concepts
        num_classes (int): Number of output classes
        patch_dim (int): Dimension of patch features
        concept_dim (int): Dimension of concept features
        hidden_dim (int): Hidden dimension for adapters
        ot_reg (float): Sinkhorn regularization parameter
        ot_max_iter (int): Maximum iterations for Sinkhorn algorithm
        dropout (float): Dropout rate
    """
    
    def __init__(
        self,
        num_patches: int = 196,
        num_concepts: int = 312,
        num_classes: int = 200,
        patch_dim: int = 768,
        concept_dim: int = 512,
        hidden_dim: int = 256,
        ot_reg: float = 0.1,
        ot_max_iter: int = 100,
        dropout: float = 0.1
    ):
        super(DOT_CBM, self).__init__()
        
        self.num_patches = num_patches
        self.num_concepts = num_concepts
        self.num_classes = num_classes
        self.ot_reg = ot_reg
        self.ot_max_iter = ot_max_iter
        
        # Visual adapter: maps patch features to alignment space
        self.visual_adapter = nn.Sequential(
            nn.Linear(patch_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Text adapter: maps concept features to alignment space
        self.text_adapter = nn.Sequential(
            nn.Linear(concept_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Concept to class classifier
        self.concept_to_class = nn.Sequential(
            nn.Linear(num_concepts, num_classes * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(num_classes * 2, num_classes)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def compute_orthogonal_loss(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute orthogonal projection loss for feature disentanglement.
        This encourages different features to be orthogonal to each other.
        
        Args:
            features: [batch, num_features, feature_dim]
            
        Returns:
            orth_loss: scalar tensor
        """
        batch_size, num_features, feature_dim = features.shape
        
        # Normalize features to unit sphere
        features_norm = F.normalize(features, dim=-1)
        
        # Compute similarity matrix (dot product)
        similarity = torch.bmm(features_norm, features_norm.transpose(1, 2))
        # similarity: [batch, num_features, num_features]
        
        # Create mask to exclude diagonal elements (self-similarity)
        mask = ~torch.eye(num_features, dtype=torch.bool, device=features.device)
        mask = mask.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Orthogonality loss: minimize off-diagonal elements
        # We want features to be orthogonal (dot product = 0)
        orth_loss = (similarity[mask] ** 2).mean()
        
        return orth_loss
    
    def solve_optimal_transport(
        self,
        patch_features: torch.Tensor,
        concept_features: torch.Tensor,
        visual_prior: Optional[torch.Tensor] = None,
        concept_prior: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Solve optimal transport between patches and concepts using Sinkhorn algorithm.
        
        The OT problem is:
            min_{T} <T, C> + ε·H(T)
            s.t. T·1 = a, T^T·1 = b
        
        Args:
            patch_features: [batch, num_patches, dim] adapted patch features
            concept_features: [batch, num_concepts, dim] adapted concept features
            visual_prior: [batch, num_patches] optional prior distribution over patches
            concept_prior: [batch, num_concepts] optional prior distribution over concepts
            
        Returns:
            assignment: [batch, num_patches, num_concepts] optimal transport plan
            cost: [batch, num_patches, num_concepts] cost matrix
        """
        batch_size = patch_features.shape[0]
        device = patch_features.device
        
        # Normalize features to unit sphere for cosine similarity
        patch_norm = F.normalize(patch_features, dim=-1)
        concept_norm = F.normalize(concept_features, dim=-1)
        
        # Compute cost matrix using negative cosine similarity
        # Higher similarity = lower cost
        cost = -torch.bmm(patch_norm, concept_norm.transpose(1, 2))
        # cost: [batch, num_patches, num_concepts]
        
        # Set default uniform priors if not provided
        if visual_prior is None:
            visual_prior = torch.ones(
                batch_size, self.num_patches, device=device
            ) / self.num_patches
        
        if concept_prior is None:
            concept_prior = torch.ones(
                batch_size, self.num_concepts, device=device
            ) / self.num_concepts
        
        # Solve OT using Sinkhorn algorithm
        if OT_AVAILABLE:
            assignment = []
            for i in range(batch_size):
                try:
                    # Solve OT for each sample in the batch
                    T = sinkhorn(
                        visual_prior[i].detach().cpu().numpy(),
                        concept_prior[i].detach().cpu().numpy(),
                        cost[i].detach().cpu().numpy(),
                        reg=self.ot_reg,
                        numItermax=self.ot_max_iter
                    )
                    assignment.append(torch.from_numpy(T).to(device))
                except:
                    # Fallback to uniform assignment if Sinkhorn fails
                    T = torch.ones(self.num_patches, self.num_concepts, device=device)
                    T = T / T.sum()
                    assignment.append(T)
            assignment = torch.stack(assignment)
        else:
            # Simple approximation without POT library
            # Use softmax over cost for soft assignment
            assignment = F.softmax(-cost / self.ot_reg, dim=-1)
            # Normalize to satisfy marginal constraints approximately
            assignment = assignment / assignment.sum(dim=1, keepdim=True)
        
        return assignment, cost
    
    def compute_concept_activation(
        self,
        assignment: torch.Tensor,
        cost: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute concept activation values from transport assignment.
        
        The activation of each concept is computed by aggregating
        the transport weights from all patches, weighted by similarity.
        
        Args:
            assignment: [batch, num_patches, num_concepts] transport plan
            cost: [batch, num_patches, num_concepts] cost matrix
            
        Returns:
            concept_activation: [batch, num_concepts]
        """
        # Weight assignment by similarity (negative cost)
        # Higher similarity contributes more to concept activation
        weighted_assignment = assignment * torch.exp(-cost)
        
        # Sum over all patches to get concept activation
        concept_activation = weighted_assignment.sum(dim=1)
        
        # Alternative simpler version:
        # concept_activation = assignment.sum(dim=1)
        
        return concept_activation
    
    def forward(
        self,
        patch_features: torch.Tensor,
        concept_features: torch.Tensor,
        visual_prior: Optional[torch.Tensor] = None,
        concept_prior: Optional[torch.Tensor] = None,
        return_assignment: bool = False
    ) -> Tuple:
        """
        Forward pass of DOT-CBM.
        
        Args:
            patch_features: [batch, num_patches, patch_dim]
            concept_features: [batch, num_concepts, concept_dim]
            visual_prior: [batch, num_patches] optional visual prior
            concept_prior: [batch, num_concepts] optional concept prior
            return_assignment: whether to return OT assignment matrix
            
        Returns:
            class_logits: [batch, num_classes] class predictions
            concept_activation: [batch, num_concepts] concept activations
            orth_loss: scalar tensor, orthogonality loss
            assignment (optional): [batch, num_patches, num_concepts] OT plan
        """
        # Step 1: Apply adapters to map features to alignment space
        patch_adapted = self.visual_adapter(patch_features)
        concept_adapted = self.text_adapter(concept_features)
        
        # Step 2: Compute orthogonal losses for disentanglement
        orth_loss_v = self.compute_orthogonal_loss(patch_adapted)
        orth_loss_t = self.compute_orthogonal_loss(concept_adapted)
        orth_loss = orth_loss_v + orth_loss_t
        
        # Step 3: Solve optimal transport between patches and concepts
        assignment, cost = self.solve_optimal_transport(
            patch_adapted, concept_adapted,
            visual_prior, concept_prior
        )
        
        # Step 4: Compute concept activation values
        concept_activation = self.compute_concept_activation(assignment, cost)
        
        # Step 5: Predict class from concepts
        class_logits = self.concept_to_class(concept_activation)
        
        if return_assignment:
            return class_logits, concept_activation, orth_loss, assignment
        else:
            return class_logits, concept_activation, orth_loss
    
    def get_concept_weights(self) -> torch.Tensor:
        """
        Get the learned weights from concepts to classes.
        This can be used for interpretability analysis.
        
        Returns:
            weights: [num_concepts, num_classes]
        """
        # Extract first linear layer weights from classifier
        return self.concept_to_class[0].weight.t()


if __name__ == '__main__':
    # Test the model
    print("Testing DOT-CBM model...")
    
    # Create model
    model = DOT_CBM(
        num_patches=196,
        num_concepts=312,
        num_classes=200,
        patch_dim=768,
        concept_dim=512
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create dummy input
    batch_size = 4
    patch_features = torch.randn(batch_size, 196, 768)
    concept_features = torch.randn(batch_size, 312, 512)
    
    # Forward pass
    class_logits, concept_activation, orth_loss, assignment = model(
        patch_features, concept_features, return_assignment=True
    )
    
    print(f"\nForward pass successful!")
    print(f"Class logits shape: {class_logits.shape}")
    print(f"Concept activation shape: {concept_activation.shape}")
    print(f"Assignment shape: {assignment.shape}")
    print(f"Orthogonal loss: {orth_loss.item():.4f}")
    
    # Test gradient flow
    loss = class_logits.sum() + concept_activation.sum() + orth_loss
    loss.backward()
    print(f"\nBackward pass successful!")
    
    print("\n✓ Model test passed!")