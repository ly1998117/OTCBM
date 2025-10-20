"""
Evaluation Script for DOT-CBM

Evaluates the trained model and generates visualizations.
"""

import os
import argparse
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json

from model import DOT_CBM
from extractors import ViT_PatchExtractor, CLIP_ConceptEncoder
from dataset import create_dataloaders


@torch.no_grad()
def evaluate_model(
    model: DOT_CBM,
    vit_extractor: ViT_PatchExtractor,
    clip_encoder: CLIP_ConceptEncoder,
    data_loader,
    device: torch.device
) -> dict:
    """
    Comprehensive model evaluation.
    
    Returns metrics including:
    - Classification accuracy
    - Concept prediction accuracy
    - Per-class accuracy
    - Per-concept accuracy
    """
    model.eval()
    vit_extractor.eval()
    
    # Accumulators
    all_class_preds = []
    all_class_labels = []
    all_concept_preds = []
    all_concept_labels = []
    
    pbar = tqdm(data_loader, desc='Evaluating')
    for batch in pbar:
        images = batch['image'].to(device)
        class_labels = batch['class_label'].to(device)
        concept_labels = batch['concept_labels'].to(device)
        batch_size = images.size(0)
        
        # Extract features
        patch_features = vit_extractor(images)
        concept_features = clip_encoder(batch_size)
        
        # Forward pass
        class_logits, concept_activation, _ = model(
            patch_features, concept_features
        )
        
        # Predictions
        _, class_preds = torch.max(class_logits, 1)
        concept_preds = (torch.sigmoid(concept_activation) > 0.5).float()
        
        # Accumulate
        all_class_preds.append(class_preds.cpu())
        all_class_labels.append(class_labels.cpu())
        all_concept_preds.append(concept_preds.cpu())
        all_concept_labels.append(concept_labels.cpu())
    
    # Concatenate all predictions
    all_class_preds = torch.cat(all_class_preds)
    all_class_labels = torch.cat(all_class_labels)
    all_concept_preds = torch.cat(all_concept_preds)
    all_concept_labels = torch.cat(all_concept_labels)
    
    # Compute metrics
    class_accuracy = (all_class_preds == all_class_labels).float().mean().item() * 100
    
    concept_accuracy = (all_concept_preds == all_concept_labels).float().mean().item() * 100
    
    # Per-class accuracy
    num_classes = all_class_labels.max().item() + 1
    per_class_acc = []
    for c in range(num_classes):
        mask = all_class_labels == c
        if mask.sum() > 0:
            acc = (all_class_preds[mask] == all_class_labels[mask]).float().mean().item()
            per_class_acc.append(acc * 100)
        else:
            per_class_acc.append(0.0)
    
    # Per-concept accuracy
    per_concept_acc = (all_concept_preds == all_concept_labels).float().mean(dim=0) * 100
    
    metrics = {
        'class_accuracy': class_accuracy,
        'concept_accuracy': concept_accuracy,
        'per_class_accuracy': per_class_acc,
        'per_concept_accuracy': per_concept_acc.tolist(),
        'mean_per_class_accuracy': np.mean(per_class_acc)
    }
    
    return metrics


def visualize_concept_heatmap(
    assignment: torch.Tensor,
    image: torch.Tensor,
    concept_names: list,
    save_path: str,
    top_k: int = 5
):
    """
    Visualize concept inversion heatmaps.
    
    Args:
        assignment: [num_patches, num_concepts] transport assignment
        image: [3, H, W] original image
        concept_names: List of concept names
        save_path: Path to save visualization
        top_k: Number of top concepts to visualize
    """
    # Get top-K concepts by activation
    concept_scores = assignment.sum(dim=0)
    top_indices = torch.topk(concept_scores, k=min(top_k, len(concept_names))).indices
    
    # Denormalize image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image * std + mean
    image = torch.clamp(image, 0, 1)
    image_np = image.permute(1, 2, 0).cpu().numpy()
    
    # Create figure
    fig, axes = plt.subplots(2, top_k, figsize=(3*top_k, 6))
    if top_k == 1:
        axes = axes.reshape(2, 1)
    
    for i, concept_idx in enumerate(top_indices):
        # Original image
        axes[0, i].imshow(image_np)
        axes[0, i].axis('off')
        axes[0, i].set_title(f'{concept_names[concept_idx]}\nScore: {concept_scores[concept_idx]:.2f}')
        
        # Heatmap
        weights = assignment[:, concept_idx].cpu().numpy()
        # Reshape to 14x14 (assuming 196 patches)
        heatmap = weights.reshape(14, 14)
        
        # Resize to image size
        from scipy.ndimage import zoom
        h, w = image_np.shape[:2]
        heatmap_resized = zoom(heatmap, (h/14, w/14), order=1)
        
        # Overlay
        axes[1, i].imshow(image_np)
        axes[1, i].imshow(heatmap_resized, alpha=0.6, cmap='jet')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def visualize_transport_matrix(
    assignment: torch.Tensor,
    concept_names: list,
    save_path: str,
    max_concepts: int = 50
):
    """
    Visualize optimal transport assignment matrix.
    
    Args:
        assignment: [num_patches, num_concepts] transport assignment
        concept_names: List of concept names
        save_path: Path to save visualization
        max_concepts: Maximum number of concepts to show
    """
    # Select top concepts by total assignment
    concept_totals = assignment.sum(dim=0)
    top_indices = torch.topk(concept_totals, k=min(max_concepts, len(concept_names))).indices
    
    # Subset assignment matrix
    assignment_subset = assignment[:, top_indices].cpu().numpy()
    concept_names_subset = [concept_names[i] for i in top_indices]
    
    # Create heatmap
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        assignment_subset.T,
        cmap='viridis',
        xticklabels=False,
        yticklabels=concept_names_subset,
        cbar_kws={'label': 'Transport Weight'}
    )
    plt.xlabel('Image Patches')
    plt.ylabel('Concepts')
    plt.title('Optimal Transport Assignment Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_visualizations(
    model: DOT_CBM,
    vit_extractor: ViT_PatchExtractor,
    clip_encoder: CLIP_ConceptEncoder,
    data_loader,
    device: torch.device,
    output_dir: str,
    num_samples: int = 10
):
    """Generate and save visualizations"""
    model.eval()
    vit_extractor.eval()
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get concept names
    concept_names = clip_encoder.concept_list
    
    sample_count = 0
    for batch in tqdm(data_loader, desc='Generating visualizations'):
        if sample_count >= num_samples:
            break
        
        images = batch['image'].to(device)
        batch_size = images.size(0)
        
        # Extract features
        patch_features = vit_extractor(images)
        concept_features = clip_encoder(batch_size)
        
        # Forward pass with assignment
        _, _, _, assignment = model(
            patch_features, concept_features,
            return_assignment=True
        )
        
        # Generate visualizations for each image in batch
        for i in range(min(batch_size, num_samples - sample_count)):
            # Concept heatmap
            visualize_concept_heatmap(
                assignment[i],
                images[i],
                concept_names,
                os.path.join(output_dir, f'concept_heatmap_{sample_count}.png')
            )
            
            # Transport matrix
            visualize_transport_matrix(
                assignment[i],
                concept_names,
                os.path.join(output_dir, f'transport_matrix_{sample_count}.png')
            )
            
            sample_count += 1
            if sample_count >= num_samples:
                break


def main(args):
    """Main evaluation function"""
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load config
    config_path = os.path.join(args.checkpoint_dir, 'config.json')
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        print("Loaded config from checkpoint directory")
    else:
        print("Warning: config.json not found, using default values")
        config = {}
    
    # Load data
    print("Loading data...")
    _, _, test_loader = create_dataloaders(
        dataset_name=config.get('dataset', 'cub'),
        data_dir=config.get('data_dir', args.data_dir),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=config.get('image_size', 224)
    )
    
    # Get dataset info
    sample_batch = next(iter(test_loader))
    num_concepts = sample_batch['concept_labels'].shape[1]
    num_classes = len(set([int(b['class_label']) for b in test_loader.dataset]))
    
    # Initialize models
    print("Initializing models...")
    
    vit_extractor = ViT_PatchExtractor(
        model_name=config.get('vit_model', 'vit_base_patch16_224'),
        pretrained=True,
        freeze=True
    ).to(device)
    
    concept_list = [f"concept_{i}" for i in range(num_concepts)]
    clip_encoder = CLIP_ConceptEncoder(
        concept_list=concept_list,
        model_name=config.get('clip_model', 'ViT-B/32'),
        device=device
    )
    
    model = DOT_CBM(
        num_patches=196,
        num_concepts=num_concepts,
        num_classes=num_classes,
        patch_dim=vit_extractor.embed_dim,
        concept_dim=clip_encoder.embed_dim,
        hidden_dim=config.get('hidden_dim', 256),
        ot_reg=config.get('ot_reg', 0.1)
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Evaluate
    print("\nEvaluating model...")
    metrics = evaluate_model(
        model, vit_extractor, clip_encoder,
        test_loader, device
    )
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"Classification Accuracy: {metrics['class_accuracy']:.2f}%")
    print(f"Concept Accuracy: {metrics['concept_accuracy']:.2f}%")
    print(f"Mean Per-Class Accuracy: {metrics['mean_per_class_accuracy']:.2f}%")
    print("="*50)
    
    # Save results
    output_dir = os.path.join(args.checkpoint_dir, 'evaluation')
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
    
    # Generate visualizations
    if args.visualize:
        print("\nGenerating visualizations...")
        vis_dir = os.path.join(output_dir, 'visualizations')
        generate_visualizations(
            model, vit_extractor, clip_encoder,
            test_loader, device, vis_dir,
            num_samples=args.num_vis_samples
        )
        print(f"Visualizations saved to {vis_dir}")
    
    print(f"\nEvaluation complete! Results saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate DOT-CBM')
    
    parser.add_argument('--checkpoint_dir', type=str, required=True,
                        help='Directory containing checkpoint and config')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualizations')
    parser.add_argument('--num_vis_samples', type=int, default=10,
                        help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    main(args)