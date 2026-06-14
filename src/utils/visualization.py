import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.models.layers import Conv2D, MaxPool2D

def style_plots():
    """
    Apply modern styling for the dashboard.
    """
    sns.set_theme(style="white")
    plt.rcParams.update({
        'figure.facecolor': '#0E1117',
        'axes.facecolor': '#0E1117',
        'text.color': '#FAFAFA',
        'axes.labelcolor': '#FAFAFA',
        'xtick.color': '#FAFAFA',
        'ytick.color': '#FAFAFA',
        'axes.edgecolor': '#31333F',
        'font.size': 10
    })

def plot_image_grid(X, y_labels, num_images=12):
    """
    Plots a grid of shape images.
    X: shape (N, 1, H, W)
    y_labels: shape (N,)
    """
    style_plots()
    class_names = ["Circle", "Square", "Triangle"]
    
    num_cols = 6
    num_rows = int(np.ceil(num_images / num_cols))
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(10, 2.0 * num_rows))
    axes = axes.flatten()
    
    for i in range(len(axes)):
        if i < num_images and i < len(X):
            img = X[i, 0]
            label = class_names[y_labels[i]]
            axes[i].imshow(img, cmap='gray', vmin=0.0, vmax=1.0)
            axes[i].set_title(f"{label}", color='#FAFAFA', fontsize=10)
        axes[i].axis('off')
        
    fig.tight_layout()
    return fig

def plot_conv_filters(conv_layer, title="Convolutional Filters"):
    """
    Plots the learned kernel filters of a Conv2D layer.
    conv_layer.weights shape: (out_channels, in_channels, K, K)
    """
    style_plots()
    weights = conv_layer.weights # (C_out, C_in, K, K)
    C_out, C_in, K, _ = weights.shape
    
    # We display filters for input channel 0
    fig, axes = plt.subplots(1, C_out, figsize=(2.0 * C_out, 2.5))
    if C_out == 1:
        axes = [axes]
        
    for c in range(C_out):
        kernel = weights[c, 0]
        # Heatmap
        sns.heatmap(kernel, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, 
                    cbar=False, ax=axes[c], annot_kws={"size": 8, "weight": "bold"})
        
        # Style
        axes[c].tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        axes[c].set_title(f"Filter {c+1}", color='#FAFAFA', fontsize=10)
        for spine in axes[c].spines.values():
            spine.set_color('#31333F')
            
    fig.suptitle(title, color='#FAFAFA', fontsize=12, y=1.05)
    fig.tight_layout()
    return fig

def plot_feature_maps(model, sample_img, label_name):
    """
    Feeds a single image through the model and plots the activation maps
    at each stage (Input -> Conv2D activations -> MaxPool2D activations).
    sample_img shape: (1, 1, H, W)
    """
    style_plots()
    
    stages = []
    # Input Stage
    stages.append({
        "name": f"Input: {label_name}",
        "maps": sample_img[0] # Shape (1, H, W)
    })
    
    out = sample_img
    for layer in model.layers:
        out = layer.forward(out)
        if isinstance(layer, Conv2D):
            stages.append({
                "name": f"Conv2D Output ({out.shape[1]} maps)",
                "maps": out[0] # Shape (C_out, H_out, W_out)
            })
        elif isinstance(layer, MaxPool2D):
            stages.append({
                "name": f"MaxPool2D Output ({out.shape[1]} maps)",
                "maps": out[0] # Shape (C_out, H_out, W_out)
            })
            
    num_stages = len(stages)
    fig, axes = plt.subplots(num_stages, 8, figsize=(12, 2.2 * num_stages))
    
    # In case there's only 1 stage
    if num_stages == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for s_idx, stage in enumerate(stages):
        maps = stage["maps"] # (C, H, W) or (1, H, W)
        num_maps = maps.shape[0]
        
        # Label stage name on left-most axis y-label
        axes[s_idx, 0].set_ylabel(stage["name"], color='#FAFAFA', fontsize=11, rotation=0, labelpad=50, ha='right', va='center')
        
        for m_idx in range(8):
            ax = axes[s_idx, m_idx]
            if m_idx < num_maps:
                # Plot feature map
                ax.imshow(maps[m_idx], cmap='viridis', vmin=maps[m_idx].min(), vmax=max(maps[m_idx].max(), 1e-5))
                if s_idx > 0:
                    ax.set_title(f"Map {m_idx+1}", color='#FAFAFA', fontsize=8)
            ax.axis('off')
            
    fig.tight_layout()
    return fig

def plot_training_curves(history):
    """
    Plots loss and accuracy training curves.
    """
    style_plots()
    epochs = range(1, len(history["train_loss"]) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    
    # Loss
    ax1.plot(epochs, history["train_loss"], color='#00C0F2', linewidth=2, label='Train Loss')
    ax1.plot(epochs, history["val_loss"], color='#FF4B4B', linewidth=2, linestyle='--', label='Val Loss')
    ax1.set_title("Cross-Entropy Loss Curve", pad=10)
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(facecolor='#0E1117', edgecolor='#31333F')
    
    # Accuracy
    ax2.plot(epochs, history["train_metric"], color='#00F260', linewidth=2, label='Train Accuracy')
    ax2.plot(epochs, history["val_metric"], color='#FFB900', linewidth=2, linestyle='--', label='Val Accuracy')
    ax2.set_title("Accuracy Curve", pad=10)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Accuracy")
    ax2.legend(facecolor='#0E1117', edgecolor='#31333F')
    
    fig.tight_layout()
    return fig
