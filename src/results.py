import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay

CLASSES=("airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck")

def generate_results (labels,predictions):
    cm = confusion_matrix(labels,predictions)
    fig,ax = plt.subplots(figsize = (9,9))
    display = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=CLASSES)
    display.plot(ax=ax , xticks_rotation = 45)
    plt.title("CIFAR-10 Confusion Matrix")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png",dpi=300)
    plt.show()
    print("\nPer-Class Accuracy:")
    for i, class_name in enumerate(CLASSES):
        total = cm[i].sum()
        correct = cm[i, i]
        class_accuracy = 100 * correct / total
        print(f"{class_name:12s}: " f"{class_accuracy:.2f}%")

"""def plot_training_history(history):
    epochs = range(1,len(history["loss"])+1)

    plt.figure(figsize=(8,5))
    plt.plot(epochs,history["loss"],marker="o")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/training_loss.png")
    plt.show()    

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["accuracy"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("results/training_accuracy.png")
    plt.show()"""