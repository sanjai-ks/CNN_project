import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

EPOCHS = 3   # final result ku time irundha 30 nu maathunga

print("Dataset load aagudhu, wait pannunga...")
keras.utils.disable_interactive_logging()
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
keras.utils.enable_interactive_logging()
print("Dataset ready!")

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
y_train, y_test = y_train.ravel(), y_test.ravel()

names = ["Airplane", "Automobile", "Bird", "Cat", "Deer",
         "Dog", "Frog", "Horse", "Ship", "Truck"]

def build(blocks=2, bn=False, drop=False, aug=False):
    m = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    if aug:
        m.add(layers.RandomFlip("horizontal"))
        m.add(layers.RandomTranslation(0.1, 0.1))
    for f in [32, 64, 128][:blocks]:
        m.add(layers.Conv2D(f, 3, padding="same"))
        if bn:
            m.add(layers.BatchNormalization())
        m.add(layers.Activation("relu"))
        m.add(layers.MaxPooling2D())
        if drop:
            m.add(layers.Dropout(0.25))
    m.add(layers.Flatten())
    m.add(layers.Dense(128, activation="relu"))
    m.add(layers.Dense(10, activation="softmax"))
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

tests = {
    "Baseline": {},
    "BatchNorm": {"bn": True},
    "Dropout": {"drop": True},
    "Augmentation": {"aug": True},
    "1 CNN layer": {"blocks": 1},
    "3 CNN layers": {"blocks": 3},
    "All combined": {"blocks": 3, "bn": True, "drop": True, "aug": True},
}

results, models, histories = {}, {}, {}
for name, cfg in tests.items():
    print("\n=====", name, "=====")
    model = build(**cfg)
    stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    h = model.fit(x_train, y_train, epochs=EPOCHS, batch_size=64,
                  validation_split=0.1, callbacks=[stop], verbose=2)
    results[name] = model.evaluate(x_test, y_test, verbose=0)[1]
    models[name] = (model, max(h.history["val_accuracy"]))
    histories[name] = h.history

print("\nTest accuracy:")
for name, acc in results.items():
    print(f"{name:<15}{acc:.2%}")

best = max(models, key=lambda n: models[n][1])
print("Best model:", best)

plt.figure(figsize=(10, 5))
plt.bar(results.keys(), results.values())
plt.title("Test Accuracy Comparison")
plt.xticks(rotation=30)
plt.tight_layout()

plt.figure(figsize=(10, 4))
for i, key in enumerate(["accuracy", "loss"]):
    plt.subplot(1, 2, i + 1)
    plt.plot(histories[best][key], label="train")
    plt.plot(histories[best]["val_" + key], label="validation")
    plt.title(key)
    plt.legend()
plt.tight_layout()

pred = np.argmax(models[best][0].predict(x_test, verbose=0), axis=1)
cm = tf.math.confusion_matrix(y_test, pred).numpy()
plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(10), names, rotation=45)
plt.yticks(range(10), names)
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i])
    plt.title(f"P: {names[pred[i]]}\nA: {names[y_test[i]]}", fontsize=9)
    plt.axis("off")
plt.tight_layout()

plt.show()
