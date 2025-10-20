# DOT-CBM: Disentangled Optimal Transport Concept Bottleneck Models
**Unofficial PyTorch implementation** of the CVPR 2025 paper:

> **"Discovering Fine-Grained Visual-Concept Relations by Disentangled Optimal Transport Concept Bottleneck Models"**  
> Yan Xie, et al.  
> *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025*

## 🎯 Overview

**DOT-CBM** addresses the limitations of traditional Concept Bottleneck Models (CBMs) by introducing a **disentangled optimal transport framework** that learns fine-grained visual-concept relations between image patches and textual concepts.

### The Problem

Traditional CBMs suffer from:
- ❌ **Coarse-grained relations**: Only learn whole-image to concept mappings
- ❌ **Spurious correlations**: Fail to capture true visual-concept relationships
- ❌ **Limited interpretability**: Cannot localize which visual regions activate concepts

## ✨ Key Features

### 1. Optimal Transport Framework
- Uses **Sinkhorn algorithm** to solve transport between patches and concepts
- Learns explicit correspondence matrix [196 patches × 312 concepts]
- Incorporates visual and concept priors for guided alignment

### 2. Disentangled Representation Learning
- **Orthogonal projection losses** ensure feature independence
- Separate adapters for visual and textual modalities
- Prevents spurious correlations

### 3. Dual Interpretability
- **Forward**: Predict concept activations from images
- **Backward**: Generate concept inversion heatmaps
- Visualize which image regions activate each concept