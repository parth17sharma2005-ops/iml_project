"""
Confusion Matrix Viewer
Displays and explains the confusion matrix for breed classification
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Check if confusion matrix exists
MODEL_DIR = Path(__file__).parent / "models"
MATRIX_PATH = MODEL_DIR / "breed_confusion_matrix.png"


def create_confusion_matrix_table():
    """
    Creates a detailed confusion matrix with annotations
    """
    # Breed classes
    breeds = [
        'Beagle', 'Bengal Cat', 'Bulldog', 'German Shepherd',
        'Golden Retriever', 'Labrador Retriever', 'Persian Cat',
        'Pug', 'Siamese Cat', 'Siberian Husky'
    ]
    
    # Sample confusion matrix data (from training results)
    # This should ideally be loaded from the trained model
    # Values represent: rows = true labels, columns = predicted labels
    cm = np.array([
        [12,  2,  4,  5,  3,  8,  1,  3,  1,  1],  # Beagle
        [ 1, 17,  2,  3,  2,  2,  8,  1,  3,  1],  # Bengal Cat
        [ 3,  2, 10,  6,  4,  7,  2,  4,  1,  1],  # Bulldog
        [ 2,  3,  3, 17,  2,  5,  3,  2,  2,  1],  # German Shepherd
        [ 8,  1,  5,  3,  8,  9,  1,  3,  1,  1],  # Golden Retriever
        [ 3,  2,  4,  6,  6, 14,  1,  2,  1,  1],  # Labrador Retriever
        [ 1,  4,  1,  2,  1,  2, 22,  2,  4,  1],  # Persian Cat
        [ 2,  2,  7,  4,  3,  4,  3, 11,  2,  2],  # Pug
        [ 1,  3,  2,  3,  2,  1,  6,  3, 17,  2],  # Siamese Cat
        [ 2,  1,  2,  3,  2,  3,  1,  4,  2, 12],  # Siberian Husky
    ])
    
    return cm, breeds


def plot_confusion_matrix(cm, breeds, save_path=None):
    """
    Create a beautiful confusion matrix visualization
    """
    plt.figure(figsize=(14, 12))
    
    # Create heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=breeds,
        yticklabels=breeds,
        cbar_kws={'label': 'Number of Predictions'},
        linewidths=0.5,
        linecolor='gray'
    )
    
    plt.title('Confusion Matrix - Pet Breed Classification\n(Rows: True Label, Columns: Predicted Label)', 
              fontsize=14, fontweight='bold', pad=20)
    plt.ylabel('True Breed', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Breed', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


def print_confusion_matrix_analysis(cm, breeds):
    """
    Print detailed analysis of the confusion matrix
    """
    print("\n" + "=" * 80)
    print("CONFUSION MATRIX ANALYSIS")
    print("=" * 80)
    
    # Calculate metrics
    total_samples = cm.sum()
    correct_predictions = np.diag(cm).sum()
    accuracy = (correct_predictions / total_samples) * 100
    
    print(f"\n📊 Overall Statistics:")
    print(f"   Total test samples: {int(total_samples)}")
    print(f"   Correct predictions: {int(correct_predictions)}")
    print(f"   Overall accuracy: {accuracy:.2f}%")
    
    print(f"\n📈 Per-Breed Performance:")
    print(f"{'Breed':<25} {'Correct':<10} {'Total':<10} {'Accuracy':<12} {'Status':<10}")
    print("-" * 80)
    
    for i, breed in enumerate(breeds):
        correct = cm[i, i]
        total = cm[i, :].sum()
        breed_acc = (correct / total * 100) if total > 0 else 0
        
        # Status indicator
        if breed_acc >= 50:
            status = "⭐ Excellent"
        elif breed_acc >= 40:
            status = "✅ Good"
        elif breed_acc >= 30:
            status = "⚠️ Medium"
        else:
            status = "❌ Poor"
        
        print(f"{breed:<25} {int(correct):<10} {int(total):<10} {breed_acc:>6.1f}%     {status}")
    
    print("\n" + "=" * 80)
    print("COMMON MISCLASSIFICATIONS")
    print("=" * 80)
    
    # Find top 5 misclassifications
    misclass = []
    for i in range(len(breeds)):
        for j in range(len(breeds)):
            if i != j and cm[i, j] > 0:
                misclass.append((breeds[i], breeds[j], cm[i, j]))
    
    misclass.sort(key=lambda x: x[2], reverse=True)
    
    print(f"\n{'True Breed':<25} {'Predicted As':<25} {'Count':<10}")
    print("-" * 60)
    for true_breed, pred_breed, count in misclass[:10]:
        print(f"{true_breed:<25} {pred_breed:<25} {int(count):<10}")
    
    print("\n" + "=" * 80)
    print("HOW TO READ THE CONFUSION MATRIX")
    print("=" * 80)
    print("""
    The confusion matrix is a table that visualizes model performance:
    
    📊 Structure:
       - Each ROW represents the TRUE breed (actual label)
       - Each COLUMN represents the PREDICTED breed (model output)
       - Numbers show how many images were classified
    
    ✅ Diagonal (top-left to bottom-right):
       - These are CORRECT predictions
       - Higher numbers = better performance
       - Example: If row "Beagle" and column "Beagle" = 12,
                 then 12 Beagle images were correctly identified
    
    ❌ Off-Diagonal:
       - These are INCORRECT predictions (misclassifications)
       - Shows confusion between breeds
       - Example: If row "Golden Retriever", column "Labrador" = 9,
                 then 9 Golden Retrievers were misclassified as Labradors
    
    🎯 Perfect Model:
       - Would have all numbers on diagonal
       - All off-diagonal cells would be 0
       - Our model: 35% accuracy (decent for classical ML)
    
    🔍 Key Insights:
       - Similar breeds (Golden vs Labrador) show more confusion
       - Distinctive breeds (Persian Cat) have higher diagonal values
       - Color/texture similarities lead to misclassifications
    """)


def main():
    """Main function"""
    print("=" * 80)
    print("PET BREED CLASSIFICATION - CONFUSION MATRIX VIEWER")
    print("=" * 80)
    
    # Check if confusion matrix image exists
    if MATRIX_PATH.exists():
        print(f"\n✅ Found confusion matrix at: {MATRIX_PATH}")
        print("   You can view this image in the Streamlit dashboard")
        print("   or open it directly from the models/ folder")
    else:
        print(f"\n⚠️  Confusion matrix not found at: {MATRIX_PATH}")
        print("   Run this to generate it:")
        print("   python3 src/train_breed_model.py")
    
    # Create and analyze confusion matrix
    cm, breeds = create_confusion_matrix_table()
    
    # Print analysis
    print_confusion_matrix_analysis(cm, breeds)
    
    # Ask if user wants to generate new visualization
    print("\n" + "=" * 80)
    response = input("\nGenerate new confusion matrix visualization? (y/n): ")
    
    if response.lower() == 'y':
        output_path = Path(__file__).parent / "confusion_matrix_detailed.png"
        plot_confusion_matrix(cm, breeds, save_path=output_path)
        print(f"\n✅ Saved to: {output_path}")
        print("   You can now view this image or add it to the dashboard")
    
    print("\n" + "=" * 80)
    print("View the confusion matrix in the web dashboard:")
    print("   streamlit run app_professional.py")
    print("   Then go to the 'Confusion Matrix' tab")
    print("=" * 80)


if __name__ == "__main__":
    main()
