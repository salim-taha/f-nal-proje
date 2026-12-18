import os
import tensorflow as tf
import matplotlib.pyplot as plt

# MNIST veri setini yukle
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Goruntuleri CNN icin hazirla
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

# CNN modeli
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1
)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Test kaybi: {loss:.4f}")
print(f"Test dogrulugu: %{accuracy * 100:.2f}")

os.makedirs("models", exist_ok=True)
model.save("models/digit_model.keras")
print("Model models/digit_model.keras konumuna kaydedildi.")

plt.plot(history.history["accuracy"], label="Egitim")
plt.plot(history.history["val_accuracy"], label="Dogrulama")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Egitim Sonuclari")
plt.legend()
plt.tight_layout()
plt.show()
