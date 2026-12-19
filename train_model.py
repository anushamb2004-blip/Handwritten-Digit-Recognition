import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

MODEL_PATH = "mnist_cnn.keras"

# 1. Load MNIST: 60,000 training images and 10,000 test images (28 x 28, grayscale)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Training images shape:", x_train.shape)
print("Test images shape:", x_test.shape)

# 2. Normalise pixel values from 0-255 to 0-1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# 3. Add a channel dimension: (28, 28) -> (28, 28, 1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# 4. Build the CNN.
# The first three layers (data augmentation) randomly shift, rotate and zoom
# the images, but ONLY while training. They do nothing when predicting.
model = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        layers.RandomTranslation(0.1, 0.1, fill_mode="constant", fill_value=0.0),
        layers.RandomRotation(0.08, fill_mode="constant", fill_value=0.0),
        layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ]
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# 5. Train for 12 epochs (12 full passes over the training data)
model.fit(x_train, y_train, epochs=12, batch_size=128, validation_split=0.1)

# 6. Evaluate on the 10,000 test images the model has never seen
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest accuracy: {test_accuracy * 100:.2f}%")

# 7. Save the trained model
model.save(MODEL_PATH)
print(f"Model saved as {MODEL_PATH}")