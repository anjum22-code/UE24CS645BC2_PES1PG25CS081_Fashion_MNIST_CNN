import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.datasets import fashion_mnist
import matplotlib.pyplot as plt
import numpy as np

from cnn import forward
from cnn import conv
from cnn import pool
from cnn import softmax

# Load dataset
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Fashion MNIST class names
class_names = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot'
]

# Store metrics for visualization
train_losses = []

train_accuracies = []

test_losses = []

test_accuracies = []

# Training loop
for epoch in range(5):

    print(f'\n--- Epoch {epoch + 1} ---')

    # Step-wise metrics
    loss = 0
    num_correct = 0

    # Epoch-wise metrics
    epoch_loss = 0
    epoch_correct = 0

    # Training
    for i, (im, label) in enumerate(
        zip(train_images[:5000], train_labels[:5000])
    ):

        # Forward pass
        out, l, acc = forward(im, label)

        # Update metrics
        loss += l
        num_correct += acc

        epoch_loss += l
        epoch_correct += acc

        # Initial gradient
        gradient = np.zeros(10)

        gradient[label] = -1 / out[label]

        # Backpropagation
        grad_back = softmax.backward(
            gradient,
            0.001
        )

        grad_back = pool.backward(grad_back)

        conv.backward(
            grad_back,
            0.001
        )

        # Print every 100 steps
        if i % 100 == 99:

            print(
                '[Step %d] Avg Loss %.3f | Accuracy: %.2f%%'
                % (
                    i + 1,
                    loss / 100,
                    (num_correct / 100) * 100
                )
            )

            loss = 0
            num_correct = 0

    # Training epoch summary
    epoch_avg_loss = epoch_loss / 5000

    epoch_accuracy = epoch_correct / 5000

    train_losses.append(epoch_avg_loss)

    train_accuracies.append(epoch_accuracy)

    print(f"\nEpoch {epoch + 1} Training Summary")

    print(f"Average Training Loss: {epoch_avg_loss:.3f}")

    print(f"Average Training Accuracy: {epoch_accuracy:.3f}")

    # Testing phase for each epoch
    test_loss = 0

    test_correct = 0

    for im, label in zip(
        test_images[:1000],
        test_labels[:1000]
    ):

        _, l, acc = forward(im, label)

        test_loss += l

        test_correct += acc

    num_tests = 1000

    test_loss_avg = test_loss / num_tests

    test_accuracy_avg = test_correct / num_tests

    test_losses.append(test_loss_avg)

    test_accuracies.append(test_accuracy_avg)

    print(f"Epoch {epoch + 1} Test Loss: {test_loss_avg:.3f}")

    print(f"Epoch {epoch + 1} Test Accuracy: {test_accuracy_avg:.3f}")

overall_avg_train_loss = (
    sum(train_losses) / len(train_losses)
)

overall_avg_train_accuracy = (
    sum(train_accuracies) / len(train_accuracies)
)

print("\n--- Overall Training Performance ---")

print(
    f"Average Training Loss Across All Epochs: "
    f"{overall_avg_train_loss:.3f}"
)

print(
    f"Average Training Accuracy Across All Epochs: "
    f"{overall_avg_train_accuracy:.3f}"
)

overall_avg_test_loss = sum(test_losses) / len(test_losses)

overall_avg_test_accuracy = (
    sum(test_accuracies) / len(test_accuracies)
)

print("\n--- Overall Test Performance ---")

print(
    f"Average Test Loss Across All Epochs: "
    f"{overall_avg_test_loss:.3f}"
)

print(
    f"Average Test Accuracy Across All Epochs: "
    f"{overall_avg_test_accuracy:.3f}"
)
# -----------------------------
# Visualization Section
# -----------------------------

epochs = range(1, len(train_losses) + 1)

# Loss Graph
plt.figure(figsize=(10, 5))

plt.plot(epochs, train_losses, marker='o')

plt.plot(epochs, test_losses, marker='o')

plt.title('Loss vs Epochs')

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.legend([
    'Training Loss',
    'Testing Loss'
])

plt.grid(True)

plt.show()

# Accuracy Graph
plt.figure(figsize=(10, 5))

plt.plot(epochs, train_accuracies, marker='o')

plt.plot(epochs, test_accuracies, marker='o')

plt.title('Accuracy vs Epochs')

plt.xlabel('Epoch')

plt.ylabel('Accuracy')

plt.legend([
    'Training Accuracy',
    'Testing Accuracy'
])

plt.grid(True)

plt.show()

# -----------------------------
# Random Prediction
# -----------------------------

random_index = np.random.randint(0, len(test_images))

sample_image = test_images[random_index]

sample_label = test_labels[random_index]

out, _, _ = forward(
    sample_image,
    sample_label
)

predicted_label = np.argmax(out)

print("\n--- Prediction Result ---")

print(
    f"Actual Label: {sample_label} ({class_names[sample_label]})"
)

print(
    f"Predicted Label: {predicted_label} ({class_names[predicted_label]})"
)

# Display prediction image
plt.imshow(sample_image, cmap='gray')

plt.title(
    f"Actual: {class_names[sample_label]}\n"
    f"Predicted: {class_names[predicted_label]}"
)

plt.axis('off')

plt.show()

print("\nCNN Training and Testing Completed Successfully")