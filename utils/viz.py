from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
import torch

OUT_CHANNELS = {
    "keypoints3d": 1,
    "reshading": 1,
    "edge_texture": 1,
    "normal": 3,
    "segment_semantic": 18,
    "class_scene": 0,
    "depth_euclidean": 1,
    "principal_curvature": 2,
    "principal_curvature_old": 3
}

def plot_tsne(embeddings, assignments, task, result_path, labels, number=None):

    tsne = TSNE(n_components=2, perplexity=10, n_iter=300)
    tsne_embeddings = tsne.fit_transform(embeddings)

    # Plot the TSNE embeddings
    plt.figure(figsize=(10, 10))
    plt.scatter(tsne_embeddings[:, 0], tsne_embeddings[:, 1], c=assignments, cmap='tab20')
    plt.xticks([])
    plt.yticks([])
    plt.title('TSNE of embeddings - Clusterwise')
    plt.savefig(os.path.join(result_path, f"{task}_cluster_tsne_embeddings.png"))

    if task=="class_scene":

        plt.figure(figsize=(10, 10))
        colors = sns.color_palette("tab10", len(labels.unique()))
        print(colors)
        for i in labels.unique():
            idx = labels == i
            idx = idx.cpu().numpy()
            idx = np.where(idx)[0]
            print(type(idx))
            print(type(tsne_embeddings))
            print(tsne_embeddings.shape)
            print(idx[:5])
            print(f"i: {i}")
            print(f"colors i: {colors[int(i)]}")
            plt.scatter(tsne_embeddings[idx, 0], tsne_embeddings[idx, 1], color=colors[int(i)], label='Class {}'.format(i))
        plt.xticks([])
        plt.yticks([])
        plt.title('TSNE of the embeddings - Classwise')
        plt.legend()
        plt.savefig(os.path.join(result_path, f"{task}_class_tsne_embeddings.png"))


def plot_loss(loss_hist, result_path, task):
    #plot the losses
    plt.plot(loss_hist)
    plt.title("Loss history")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig(os.path.join(result_path, f"{task}_clip_encoder_loss.png"))

def plot_outputs(test_outputs, test_targets, task, result_path):

    # Suppress the clipping warning
    warnings.filterwarnings("ignore", category=UserWarning, message="Clipping input data to the valid range for imshow with RGB data ([0..1] for floats or [0..255] for integers).")

    # pick color map based on task
    if OUT_CHANNELS[task] == 1:
        cmap = 'gray'
    else:
        cmap = None

    print(f"cmap chosen: {cmap}")
    # Plot the first 3 outputs and targets to see how well the model is doing
    plt.figure(figsize=(10, 10))
    # Create a flag to show if .permute() is needed
    need_permute = test_outputs.size()[1] in [2, 3]
    augment_channels = OUT_CHANNELS[task] == 2

    for i in range(3):
        
        # If the output channels is 2, add a third zero channel and permute the tensor
        if augment_channels:
            plotted_output = torch.cat((test_outputs[i], torch.zeros_like(test_outputs[i][:1])), dim=0)
            plotted_target = torch.cat((test_targets[i], torch.zeros_like(test_targets[i][:1])), dim=0)
        else:
            plotted_output = test_outputs[i]
            plotted_target = test_targets[i]

        plt.subplot(3, 2, 2*i+1)
        if need_permute:
            plt.imshow((plotted_output.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cmap=cmap)
        else:
            plt.imshow(plotted_output.squeeze().cpu().numpy(), cmap=cmap)
        plt.title('Output')
        plt.axis('off')
        
        plt.subplot(3, 2, 2*i+2)
        if need_permute:
            plt.imshow((plotted_target.squeeze().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cmap=cmap)
        else:
            plt.imshow(plotted_target.squeeze().cpu().numpy(), cmap=cmap)
        plt.title('Target')
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(result_path, f"{task}_clip_encoder_outputs.png"))


# Plot the outputs and targets for the segmentation task
def plot_outputs_segment(test_outputs, test_targets, task, result_path):

    # Suppress the clipping warning
    warnings.filterwarnings("ignore", category=UserWarning, message="Clipping input data to the valid range for imshow with RGB data ([0..1] for floats or [0..255] for integers).")

    # Plot the first 3 outputs and targets to see how well the model is doing
    plt.figure(figsize=(10, 10))

    test_outputs = torch.argmax(test_outputs, dim=1)
    print(test_outputs.shape)
    print(test_targets.shape)

    for i in range(3):
        plt.subplot(3, 2, 2*i+1)
        plt.imshow(test_outputs[i].squeeze().cpu().numpy())
        plt.title('Output')
        plt.axis('off')
        plt.subplot(3, 2, 2*i+2)
        plt.imshow(test_targets[i].squeeze().cpu().numpy())
        plt.title('Target')
        plt.axis('off')
    plt.savefig(os.path.join(result_path, f"{task}_clip_encoder_outputs.png"))


# Plot the confusion matrix for class_scene task
def plot_confusion_matrix(test_outputs, test_targets, task, result_path):
    """
    Plots and saves a confusion matrix.
    Parameters:
    cm (array-like): Confusion matrix to be plotted.
    classes (list): List of class names corresponding to the labels.
    result_path (str): Path where the confusion matrix image will be saved.
    task (str): Name of the task, used to name the saved image file.
    Returns:
    None
    """
    
    # Get the predicted labels
    _, predicted = torch.max(test_outputs, 1)
    predicted = predicted.cpu().numpy()
    classes = test_targets.unique().cpu().numpy()
    test_targets = test_targets.cpu().numpy()
    # Calculate the confusion matrix
    cm = confusion_matrix(test_targets, predicted)

    # Plot the confusion matrix
    plt.figure(figsize=(10, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion matrix')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.savefig(os.path.join(result_path, f"{task}_confusion_matrix.png"))


def plot_data_distribution(n_clients, num_classes, alpha, dirichlet_distribution, save_dir):
    print(f"{num_classes} classes")
    left = np.zeros(n_clients)
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 13})
    # sample 163 colors
    colors = plt.get_cmap('tab20', num_classes)
    for i in range(num_classes):
        # print(f"client {i} - {dirichlet_distribution[i]}")
        plt.barh(range(n_clients), dirichlet_distribution[:,i], left=left, color= colors(i))
        left += dirichlet_distribution[:,i]
    plt.xlabel('Class Ratio')
    plt.ylabel('Client')
    plt.yticks(range(n_clients), [f'{i+1}' for i in range(n_clients)])
    plt.xticks(np.arange(0, 1.1, 0.1))
    plt.title(rf'$\alpha = 10^{int(np.log10(alpha))}$')
    plt.tight_layout()
    plt.legend([f'Class {i+1}' for i in range(num_classes)], loc='upper right')
    plt.savefig(os.path.join(save_dir, f"data_distribution_plot_alpha_{alpha}.png"))
    # plt.show()

def get_n_colors(n, cmap_name='viridis'):
    cmap = plt.get_cmap(cmap_name)
    # sample n points uniformly from 0..1
    return [cmap(i / max(1, n-1)) for i in range(n)]

def plot_data_distributions_list(mix_matrix_ratio_list, alpha_list, save_dir):
    """
    mix_matrix_ratio_list: list of (n_clients, n_classes) arrays
    alpha_list: list of alphas, same length as mix_matrix_ratio_list
    """
    assert len(mix_matrix_ratio_list) == len(alpha_list), "length mismatch"

    n_plots = len(mix_matrix_ratio_list)
    n_clients, n_classes = mix_matrix_ratio_list[0].shape

    fig, axs = plt.subplots(
        1, n_plots,
        figsize=(9 * n_plots, 6),
        squeeze=False
    )
    axs = axs[0]  # 1 row

    # consistent colors across subplots
    colors = get_n_colors(n_classes, cmap_name='turbo')

    for p, (mix_mat, alpha) in enumerate(zip(mix_matrix_ratio_list, alpha_list)):
        ax = axs[p]
        left = np.zeros(n_clients)
        for cls in range(n_classes):
            ax.barh(
                np.arange(n_clients),
                mix_mat[:, cls],
                left=left,
                color=colors[cls]
            )
            left += mix_mat[:, cls]

        ax.set_xlabel('Class Ratio')
        if p == 0:
            ax.set_ylabel('Client')
            ax.set_yticks(np.arange(n_clients))
            ax.set_yticklabels([f'{i+1}' for i in range(n_clients)])
        else:
            # hide y labels on other subplots to save space
            ax.set_yticks(np.arange(n_clients))
            ax.set_yticklabels([])
        ax.set_xticks(np.arange(0, 1.1, 0.1))
        # nice alpha title, fall back if alpha not power of 10
        try:
            ax.set_title(rf'$\alpha = 10^{{{int(np.log10(alpha))}}}$')
        except Exception:
            ax.set_title(rf'$\alpha = {alpha}$')

    # single legend for classes (place outside)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[i])
        for i in range(n_classes)
    ]
    labels = [f'Class {i+1}' for i in range(n_classes)]
    fig.legend(
        handles, labels,
        loc='upper center',
        ncol=n_classes//2+1,
        bbox_to_anchor=(0.5, 1.15),
        frameon=False
    )

    plt.tight_layout()
    out_path = os.path.join(save_dir, "data_distribution_all_alphas.png")
    plt.savefig(out_path, bbox_inches='tight', dpi=200)
    # plt.show()

def plot_cluster_ratios(cluster_ratios, save_dir, plt_title:str, mode='orig'):
    plt.figure(figsize=(16, 6))
    plt.rcParams.update({'font.size': 13})
    if mode == 'orig':
        # make bars red if ratio > 0.14, else blue
        colors = ['red' if r > 0.014 else 'blue' for r in cluster_ratios]
        plt.bar(range(len(cluster_ratios)), cluster_ratios, color=colors, width=0.9)
    else:
        plt.bar(range(len(cluster_ratios)), cluster_ratios, color='blue', width=0.9)
    plt.xlabel('Cluster Index')
    plt.ylabel('Ratio')
    plt.title(plt_title)
    # label every 5th (or 10th) class
    step = 5
    xticks = list(range(0, len(cluster_ratios), step))
    plt.xticks(xticks, [str(i+1) for i in xticks], rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, plt_title.replace(" ", "_").lower() + ".png"))
    # plt.show()

def plot_cluster_ratios_hist(cluster_ratios, save_dir, plt_title:str, mode='orig'):
    plt.figure(figsize=(10, 6))
    plt.rcParams.update({'font.size': 13})
    if mode == 'orig':
        counts, bins, patches = plt.hist(
            cluster_ratios,
            bins=20,
            color='blue',
            edgecolor='black'
        )
        threshold = 0.014
        # bins is length N+1, patches is length N
        for left, right, patch in zip(bins[:-1], bins[1:], patches):
            bin_center = 0.5 * (left + right)
            if bin_center > threshold:
                patch.set_facecolor('red')
    else:
        plt.hist(cluster_ratios, bins=20, color='blue', edgecolor='black')
    plt.xlabel('Cluster Ratio')
    plt.ylabel('Frequency')
    plt.title(plt_title)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, plt_title.replace(" ", "_").lower() + ".png"))
    # plt.show()