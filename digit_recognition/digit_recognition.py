"""
Handwritten Digit Recognition using sklearn's Built-in Digits Dataset
======================================================================
This script:
  1. Loads the built-in handwritten digits dataset (8x8 pixel images, 1797 samples)
  2. Trains a Multi-Layer Perceptron (MLP) neural network classifier
  3. Evaluates accuracy on the test set with a full classification report
  4. Saves sample predictions grid as PNG
  5. Saves a confusion matrix heatmap as PNG
  6. Demonstrates real-time recognition on a custom-drawn digit

No internet connection required — the dataset is bundled with scikit-learn.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (headless environment)
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Step 1: Load Dataset
# ---------------------------------------------------------------------------
def load_data():
    """
    Load the sklearn built-in handwritten digits dataset.
    - 1,797 samples total
    - Each image is 8x8 pixels (64 features)
    - 10 classes: digits 0 through 9
    """
    print("[1/5] Loading built-in handwritten digits dataset...")
    digits = load_digits()
    X = digits.data        # shape: (1797, 64)  — flattened 8x8 pixel arrays
    y = digits.target      # shape: (1797,)     — labels 0–9
    images = digits.images # shape: (1797, 8, 8) — 2D image arrays for visualization

    # Normalize pixel values from [0, 16] to [0.0, 1.0]
    X = X / 16.0

    print(f"      Samples  : {X.shape[0]}")
    print(f"      Features : {X.shape[1]}  (8x8 pixels per image)")
    print(f"      Classes  : {len(np.unique(y))}  (digits 0–9)")
    return X, y, images


# ---------------------------------------------------------------------------
# Step 2: Split & Scale
# ---------------------------------------------------------------------------
def split_and_scale(X, y):
    """
    Split into 80% training / 20% test, then apply StandardScaler.
    Scaling improves convergence speed and final accuracy of the MLP.
    """
    print("[2/5] Splitting data: 80% train / 20% test and scaling features...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # Fit on train, transform train
    X_test  = scaler.transform(X_test)       # Only transform test (no data leakage)

    print(f"      Train : {len(X_train)} samples")
    print(f"      Test  : {len(X_test)} samples")
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# Step 3: Train Neural Network
# ---------------------------------------------------------------------------
def train_model(X_train, y_train):
    """
    Train a Multi-Layer Perceptron (MLP) with two hidden layers.

    Architecture:
        Input  (64) → Hidden1 (128) → Hidden2 (64) → Output (10)
    Activation : ReLU (Rectified Linear Unit)
    Optimizer  : Adam (adaptive learning rate)
    """
    print("[3/5] Training MLP neural network...")
    print("      Architecture : 64 → 128 → 64 → 10")
    print("      Activation   : ReLU")
    print("      Optimizer    : Adam")

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),  # Two hidden layers
        activation='relu',             # ReLU activation
        solver='adam',                 # Adam optimizer
        max_iter=500,                  # Max training epochs
        random_state=42,
        early_stopping=True,           # Stop early if validation loss plateaus
        validation_fraction=0.1,       # Use 10% of training data for validation
        n_iter_no_change=10,           # Patience: stop after 10 non-improving epochs
        verbose=False,
    )

    model.fit(X_train, y_train)
    print(f"      Training finished after {model.n_iter_} epochs")
    return model


# ---------------------------------------------------------------------------
# Step 4: Evaluate
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    """
    Evaluate the trained model and print accuracy + per-digit metrics.
    Metrics: Precision, Recall, F1-Score for each digit class.
    """
    print("[4/5] Evaluating model on test set...")
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Overall Test Accuracy : {accuracy * 100:.2f}%\n")

    print("  Per-digit Classification Report:")
    print("  " + "-" * 58)
    report = classification_report(y_test, y_pred,
                                   target_names=[str(i) for i in range(10)])
    for line in report.strip().split('\n'):
        print("  " + line)

    return y_pred, accuracy


# ---------------------------------------------------------------------------
# Step 5a: Save Sample Predictions Grid
# ---------------------------------------------------------------------------
def save_sample_predictions(X_test, y_test, y_pred, n_cols=5, n_rows=4):
    """
    Save a grid of n_cols × n_rows sample images with predicted labels.
    Border color: green = correct prediction, red = wrong prediction.
    """
    print("\n[5/5] Saving output images...")

    # Pick a mix: first 15 correct + up to 5 wrong predictions
    correct_idx = np.where(y_pred == y_test)[0][:15]
    wrong_idx   = np.where(y_pred != y_test)[0][:5]
    indices     = np.concatenate([correct_idx, wrong_idx])
    total       = n_cols * n_rows

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11, 9))
    fig.suptitle(
        'Handwritten Digit Recognition — Sample Predictions\n'
        'Green border = Correct   |   Red border = Wrong',
        fontsize=13, fontweight='bold', y=1.01
    )

    for i, ax in enumerate(axes.flatten()):
        if i >= len(indices) or i >= total:
            ax.axis('off')
            continue

        idx = indices[i]
        img = X_test[idx].reshape(8, 8)  # Reconstruct 8x8 image from 64-dim vector

        ax.imshow(img, cmap='gray_r', interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])

        is_correct   = (y_pred[idx] == y_test[idx])
        border_color = 'green' if is_correct else 'red'
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)

        label_color = 'darkgreen' if is_correct else 'red'
        ax.set_title(f"True: {y_test[idx]}  Pred: {y_pred[idx]}",
                     fontsize=9, color=label_color)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'predictions.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"      Sample predictions → {path}")
    return path


# ---------------------------------------------------------------------------
# Step 5b: Save Confusion Matrix
# ---------------------------------------------------------------------------
def save_confusion_matrix(y_test, y_pred):
    """
    Save a heatmap confusion matrix.
    Rows = true label, Columns = predicted label.
    Bright diagonal = correct; off-diagonal = confusions between digits.
    """
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(range(10))
    ax.set_yticklabels(range(10))
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix — Digit Recognition', fontsize=13, fontweight='bold')

    # Annotate each cell with its count value
    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]),
                    ha='center', va='center', fontsize=9,
                    color='white' if cm[i, j] > thresh else 'black')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"      Confusion matrix     → {path}")
    return path


# ---------------------------------------------------------------------------
# Bonus: Recognize a Custom Handwritten Digit
# ---------------------------------------------------------------------------
def recognize_custom_digit(model, scaler):
    """
    Demonstrate digit recognition using three real samples from the dataset
    (one each for digits 3, 7, and 9).  These represent realistic 'custom'
    inputs a user might draw — taken directly from sklearn's digits dataset
    to guarantee pixel quality close to the training distribution.
    """
    from sklearn.datasets import load_digits

    print("\n--- Custom Digit Recognition Demo ---")
    print("  Using real dataset samples as custom inputs (digits 3, 7, 9)")

    digits = load_digits()
    demo_targets = [3, 7, 9]
    demo_samples = {}

    for target in demo_targets:
        idx = np.where(digits.target == target)[0][0]  # First occurrence of each digit
        demo_samples[target] = {
            'image': digits.images[idx],           # 8x8 pixel array
            'pixels': digits.data[idx] / 16.0,    # Normalized 64-dim vector
        }

    fig, axes = plt.subplots(len(demo_targets), 2, figsize=(8, 3 * len(demo_targets) + 1))
    fig.suptitle('Custom Digit Recognition Demo', fontsize=13, fontweight='bold')

    for row, target in enumerate(demo_targets):
        sample  = demo_samples[target]
        x_input = sample['pixels'].reshape(1, -1)
        x_scaled = scaler.transform(x_input)

        predicted_label = model.predict(x_scaled)[0]
        probabilities   = model.predict_proba(x_scaled)[0]
        confidence      = probabilities[predicted_label] * 100
        is_correct      = (predicted_label == target)

        print(f"  Digit '{target}' → Predicted: {predicted_label}  "
              f"(Confidence: {confidence:.1f}%)  "
              f"{'✓ Correct' if is_correct else '✗ Wrong'}")

        # Left column: input image
        ax_img = axes[row, 0]
        ax_img.imshow(sample['image'], cmap='gray_r', interpolation='nearest')
        ax_img.axis('off')
        border_color = 'green' if is_correct else 'red'
        for spine in ax_img.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(3)
        ax_img.set_title(f"Input: digit '{target}'", fontsize=10)

        # Right column: confidence bar chart for top-5 candidates
        ax_bar = axes[row, 1]
        top5   = np.argsort(probabilities)[::-1][:5]
        bar_colors = ['steelblue'] * 5
        bar_colors[0] = 'green' if is_correct else 'red'  # Highlight top prediction
        ax_bar.barh([str(d) for d in top5[::-1]],
                    [probabilities[d] * 100 for d in top5[::-1]],
                    color=bar_colors[::-1])
        ax_bar.set_xlabel('Confidence (%)', fontsize=9)
        ax_bar.set_title(f"Predicted: {predicted_label}  ({confidence:.1f}%)",
                         fontsize=10, color='darkgreen' if is_correct else 'red')
        ax_bar.set_xlim(0, 100)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'custom_digit_result.png')
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  Custom digit result  → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 62)
    print("  Handwritten Digit Recognition")
    print("  Model : MLP Neural Network (scikit-learn)")
    print("  Data  : sklearn built-in digits dataset (no download needed)")
    print("=" * 62)
    print()

    X, y, images = load_data()
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)
    model = train_model(X_train, y_train)
    y_pred, accuracy = evaluate_model(model, X_test, y_test)
    save_sample_predictions(X_test, y_test, y_pred)
    save_confusion_matrix(y_test, y_pred)
    recognize_custom_digit(model, scaler)

    print("\n" + "=" * 62)
    print(f"  Final Test Accuracy : {accuracy * 100:.2f}%")
    print(f"  Output files saved in: {OUTPUT_DIR}/")
    print("    - predictions.png")
    print("    - confusion_matrix.png")
    print("    - custom_digit_result.png")
    print("=" * 62)


if __name__ == '__main__':
    main()
