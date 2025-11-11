import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, precision_score, 
    recall_score, f1_score, roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from utils.constant import IDX_TO_EMOTION

def evaluate_model(
    model, 
    test_loader, 
    device, 
    idx_to_class=IDX_TO_EMOTION,
    num_classes=7,
    train_losses=None, 
    val_losses=None, 
    train_accs=None, 
    val_accs=None,
    save_curves=False, 
    curve_path="evaluation_curves.png"
):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    correct, total = 0, 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    y_true_bin = label_binarize(y_true, classes=range(num_classes))

    # Metrics
    test_acc = 100 * correct / total
    precision = precision_score(y_true, y_pred, average='macro') * 100
    recall = recall_score(y_true, y_pred, average='macro') * 100
    f1 = f1_score(y_true, y_pred, average='macro') * 100
    roc_auc = roc_auc_score(y_true_bin, y_prob, average='macro', multi_class='ovr')

    print(f"\nTest Accuracy: {test_acc:.2f}%")
    print(f"Precision (macro): {precision:.2f}%")
    print(f"Recall (macro): {recall:.2f}%")
    print(f"F1-score (macro): {f1:.2f}%")
    print(f"AUC-ROC (macro): {roc_auc:.2f}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=list(idx_to_class.values())))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=idx_to_class.values(),
                yticklabels=idx_to_class.values())
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    # ROC Curves
    fpr, tpr, roc_auc_per_class = {}, {}, {}
    for i in range(num_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc_per_class[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 8))
    for i in range(num_classes):
        plt.plot(fpr[i], tpr[i], label=f'{idx_to_class[i]} (AUC = {roc_auc_per_class[i]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title("ROC Curves per Class (One-vs-Rest)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Plot Training Curves if provided
    if train_losses and val_losses and train_accs and val_accs:
        plt.figure(figsize=(14, 6))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss", color='blue')
        plt.plot(val_losses, label="Validation Loss", color='orange')
        plt.title("Loss over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label="Train Accuracy", color='green')
        plt.plot(val_accs, label="Validation Accuracy", color='red')
        plt.title("Accuracy over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.legend()
        plt.grid(True)

        if save_curves:
            plt.savefig(curve_path)
        plt.tight_layout()
        plt.show()

    return {
        "Accuracy": test_acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc
    }