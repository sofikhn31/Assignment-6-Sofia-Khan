# Assignment-6-Sofia-Khan
# Image Classification with CNN - CIFAR-10

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# 1. Load dataset
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# 2. Normalize pixel values
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

# Save actual labels before one-hot encoding
actual_labels = y_test[:4].flatten()

# 3. One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

# Class names
class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# 4. Build CNN model
model = Sequential()

model.add(Conv2D(32, (3, 3), activation="relu", input_shape=(32, 32, 3)))
model.add(Dropout(0.2))

model.add(Conv2D(32, (3, 3), activation="relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), activation="relu"))
model.add(Dropout(0.2))

model.add(Conv2D(64, (3, 3), activation="relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(128, (3, 3), activation="relu"))
model.add(Dropout(0.2))

model.add(Conv2D(128, (3, 3), activation="relu", padding="same"))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())

model.add(Dropout(0.2))
model.add(Dense(1024, activation="relu"))

model.add(Dropout(0.2))
model.add(Dense(512, activation="relu"))

model.add(Dropout(0.2))
model.add(Dense(10, activation="softmax"))

# 5. Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# 6. Train model
history = model.fit(
    X_train,
    y_train_cat,
    epochs=10,
    batch_size=64,
    validation_data=(X_test, y_test_cat)
)

# 7. Evaluate model
loss, accuracy = model.evaluate(X_test, y_test_cat)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy)

# 8. Predict first 4 test images
predictions = model.predict(X_test[:4])
predicted_labels = np.argmax(predictions, axis=1)

print("\nFirst 4 Image Predictions:")
for i in range(4):
    print("Image", i + 1)
    print("Actual Label:", class_names[actual_labels[i]])
    print("Predicted Label:", class_names[predicted_labels[i]])

    if actual_labels[i] == predicted_labels[i]:
        print("Result: Correct")
    else:
        print("Result: Incorrect")
    print()

# 9. Display first 4 images
plt.figure(figsize=(8, 4))

for i in range(4):
    plt.subplot(1, 4, i + 1)
    plt.imshow(X_test[i])
    plt.title(
        "Actual: " + class_names[actual_labels[i]] +
        "\nPred: " + class_names[predicted_labels[i]]
    )
    plt.axis("off")

plt.tight_layout()
plt.show()

# 10. Visualize accuracy
plt.figure()
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

# 11. Visualize loss
plt.figure()
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()
