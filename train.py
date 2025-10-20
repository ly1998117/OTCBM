"""
Training Script for DOT-CBM

This script trains the Disentangled Optimal Transport 
Concept Bottleneck Model on concept-annotated datasets.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import json
from datetime import datetime

from model import DOT_CBM
from extractors import ViT_PatchExtractor, CLIP_ConceptEncoder, extract_visual_prior, compute_concept_prior
from dataset import create_dataloaders


def train_epoch(
    model: DOT_CBM,
    vit_extractor: ViT_PatchExtractor,
    clip_encoder: CLIP_ConceptEncoder,
    train_loader,
    optimizer: optim.Optimizer,
    criterion_class: nn.Module,
    criterion_concept: nn.Module,
    device: torch.device,
    lambda_orth: float = 0.1,
    lambda_concept: float = 1.0,
    use_priors: bool = True
) -> dict:
    """Train for one epoch"""
    model.train()
    vit_extractor.eval()  # Keep feature extractor frozen
    
    total_loss = 0.0
    class_loss_sum = 0.0
    concept_loss_sum = 0.0
    orth_loss_sum = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        class_labels = batch['class_label'].to(device)
        concept_labels = batch['concept_labels'].to(device)
        batch_size = images.size(0)
        
        # Extract features
        with torch.no_grad():
            patch_features = vit_extractor(images)
            concept_features = clip_encoder(batch_size)
        
        # Compute priors
        if use_priors:
            visual_prior = extract_visual_prior(images, vit_extractor)
            concept_prior = compute_concept_prior(concept_labels)
        else:
            visual_prior = None
            concept_prior = None
        
        # Forward pass
        class_logits, concept_activation, orth_loss = model(
            patch_features, concept_features,
            visual_prior, concept_prior
        )
        
        # Compute losses
        loss_class = criterion_class(class_logits, class_labels)
        loss_concept = criterion_concept(concept_activation, concept_labels)
        loss = loss_class + lambda_concept * loss_concept + lambda_orth * orth_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        class_loss_sum += loss_class.item()
        concept_loss_sum += loss_concept.item()
        orth_loss_sum += orth_loss.item()
        
        _, predicted = torch.max(class_logits, 1)
        total += class_labels.size(0)
        correct += (predicted == class_labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.0 * correct / total:.2f}%'
        })
    
    metrics = {
        'loss': total_loss / len(train_loader),
        'class_loss': class_loss_sum / len(train_loader),
        'concept_loss': concept_loss_sum / len(train_loader),
        'orth_loss': orth_loss_sum / len(train_loader),
        'accuracy': 100.0 * correct / total
    }
    
    return metrics


@torch.no_grad()
def evaluate(
    model: DOT_CBM,
    vit_extractor: ViT_PatchExtractor,
    clip_encoder: CLIP_ConceptEncoder,
    data_loader,
    criterion_class: nn.Module,
    criterion_concept: nn.Module,
    device: torch.device,
    lambda_orth: float = 0.1,
    lambda_concept: float = 1.0
) -> dict:
    """Evaluate model"""
    model.eval()
    vit_extractor.eval()
    
    total_loss = 0.0
    class_loss_sum = 0.0
    concept_loss_sum = 0.0
    correct = 0
    total = 0
    
    # For concept accuracy
    concept_preds_list = []
    concept_labels_list = []
    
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
        class_logits, concept_activation, orth_loss = model(
            patch_features, concept_features
        )
        
        # Compute losses
        loss_class = criterion_class(class_logits, class_labels)
        loss_concept = criterion_concept(concept_activation, concept_labels)
        loss = loss_class + lambda_concept * loss_concept + lambda_orth * orth_loss
        
        total_loss += loss.item()
        class_loss_sum += loss_class.item()
        concept_loss_sum += loss_concept.item()
        
        # Class accuracy
        _, predicted = torch.max(class_logits, 1)
        total += class_labels.size(0)
        correct += (predicted == class_labels).sum().item()
        
        # Concept predictions
        concept_preds = (torch.sigmoid(concept_activation) > 0.5).float()
        concept_preds_list.append(concept_preds.cpu())
        concept_labels_list.append(concept_labels.cpu())
    
    # Compute concept accuracy
    all_concept_preds = torch.cat(concept_preds_list, dim=0)
    all_concept_labels = torch.cat(concept_labels_list, dim=0)
    concept_accuracy = (all_concept_preds == all_concept_labels).float().mean().item() * 100
    
    metrics = {
        'loss': total_loss / len(data_loader),
        'class_loss': class_loss_sum / len(data_loader),
        'concept_loss': concept_loss_sum / len(data_loader),
        'accuracy': 100.0 * correct / total,
        'concept_accuracy': concept_accuracy
    }
    
    return metrics


def train(args):
    """Main training function"""
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'dotcbm_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    # Save config
    config = vars(args)
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    # Setup tensorboard
    writer = SummaryWriter(os.path.join(output_dir, 'logs'))
    
    # Load data
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size
    )
    
    # Get dataset info
    sample_batch = next(iter(train_loader))
    num_concepts = sample_batch['concept_labels'].shape[1]
    num_classes = len(set([int(b['class_label']) for b in train_loader.dataset]))
    
    print(f"Dataset: {args.dataset}")
    print(f"Number of concepts: {num_concepts}")
    print(f"Number of classes: {num_classes}")
    
    # Initialize models
    print("Initializing models...")
    
    # Feature extractors
    vit_extractor = ViT_PatchExtractor(
        model_name=args.vit_model,
        pretrained=True,
        freeze=True
    ).to(device)
    
    # Load concept list (you need to provide this)
    # For CUB, load from attributes.txt
    concept_list = [f"concept_{i}" for i in range(num_concepts)]  # Placeholder
    clip_encoder = CLIP_ConceptEncoder(
        concept_list=concept_list,
        model_name=args.clip_model,
        device=device
    )
    
    # DOT-CBM model
    model = DOT_CBM(
        num_patches=196,  # For ViT-B/16
        num_concepts=num_concepts,
        num_classes=num_classes,
        patch_dim=vit_extractor.embed_dim,
        concept_dim=clip_encoder.embed_dim,
        hidden_dim=args.hidden_dim,
        ot_reg=args.ot_reg,
        dropout=args.dropout
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss functions
    criterion_class = nn.CrossEntropyLoss()
    criterion_concept = nn.BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01
    )
    
    # Training loop
    print("\nStarting training...")
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        # Train
        train_metrics = train_epoch(
            model, vit_extractor, clip_encoder,
            train_loader, optimizer,
            criterion_class, criterion_concept,
            device, args.lambda_orth, args.lambda_concept,
            use_priors=args.use_priors
        )
        
        # Validate
        val_metrics = evaluate(
            model, vit_extractor, clip_encoder,
            val_loader,
            criterion_class, criterion_concept,
            device, args.lambda_orth, args.lambda_concept
        )
        
        # Update learning rate
        scheduler.step()
        
        # Log metrics
        for key, value in train_metrics.items():
            writer.add_scalar(f'train/{key}', value, epoch)
        for key, value in val_metrics.items():
            writer.add_scalar(f'val/{key}', value, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
        
        # Print metrics
        print(f"Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.2f}%")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.2f}%, "
              f"Concept Acc: {val_metrics['concept_accuracy']:.2f}%")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': best_val_acc,
            }, os.path.join(output_dir, 'best_model.pth'))
            print(f"✓ Best model saved! (Val Acc: {best_val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if args.patience > 0 and patience_counter >= args.patience:
            print(f"Early stopping triggered after {epoch + 1} epochs")
            break
        
        # Save checkpoint
        if (epoch + 1) % args.save_freq == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(output_dir, f'checkpoint_epoch{epoch+1}.pth'))
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    checkpoint = torch.load(os.path.join(output_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = evaluate(
        model, vit_extractor, clip_encoder,
        test_loader,
        criterion_class, criterion_concept,
        device, args.lambda_orth, args.lambda_concept
    )
    
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"  Concept Accuracy: {test_metrics['concept_accuracy']:.2f}%")
    
    # Save final results
    with open(os.path.join(output_dir, 'test_results.json'), 'w') as f:
        json.dump(test_metrics, f, indent=4)
    
    writer.close()
    print(f"\nTraining complete! Results saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train DOT-CBM')
    
    # Data
    parser.add_argument('--dataset', type=str, default='cub', choices=['cub', 'custom'])
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=224)
    
    # Model
    parser.add_argument('--vit_model', type=str, default='vit_base_patch16_224')
    parser.add_argument('--clip_model', type=str, default='ViT-B/32')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--ot_reg', type=float, default=0.1)
    parser.add_argument('--dropout', type=float, default=0.1)
    
    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--lambda_orth', type=float, default=0.1)
    parser.add_argument('--lambda_concept', type=float, default=1.0)
    parser.add_argument('--use_priors', action='store_true')
    
    # Misc
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--save_freq', type=int, default=10)
    parser.add_argument('--patience', type=int, default=15)
    
    args = parser.parse_args()
    
    train(args)