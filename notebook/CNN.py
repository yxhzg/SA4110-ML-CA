
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# -----------------------------------
# 1. GPU Detection
# -----------------------------------

print("TensorFlow Version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")
print("Available GPUs:", gpus)

if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU is available.")
else:
    print("No GPU detected. Training will use CPU.")


# -----------------------------------
# 2. Dataset Paths
# -----------------------------------

# Example: Dataset stored in Windows C: drive
# When running inside WSL2, C: becomes /mnt/c/

import os

dataset_path = r"C:\Users\ASUS\PycharmProjects\SA4110\CAproject\CNN"

train_dir = os.path.join(
    dataset_path, "seg_train", "seg_train"
)

test_dir = os.path.join(
    dataset_path, "seg_test", "seg_test"
)

pred_dir = os.path.join(
    dataset_path, "seg_pred", "seg_pred"
)

print("Train:", train_dir)
print("Test:", test_dir)
print("Pred:", pred_dir)

print("Training Classes:", os.listdir(train_dir))

# -----------------------------------
# 3. Load Dataset
# -----------------------------------

IMG_SIZE = (150, 150)
BATCH_SIZE = 32

train_ds, val_ds = keras.utils.image_dataset_from_directory(
    directory=train_dir,
    validation_split=0.2,
    subset="both",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

test_ds = keras.utils.image_dataset_from_directory(
    directory=test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names

print("Classes:", class_names)

assert class_names == test_ds.class_names


# -----------------------------------
# 4. Dataset Performance
# -----------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)
test_ds = test_ds.prefetch(AUTOTUNE)

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1)
])
# -----------------------------------
# 5. Build Baseline CNN
# -----------------------------------

model = keras.Sequential([

    layers.Input(shape=(150, 150, 3)),
    data_augmentation,
    layers.Rescaling(1./255),

    # First Convolution
    layers.Conv2D(
        filters=16,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D(pool_size=(2, 2)),

    # Second Convolution
    layers.Conv2D(
        filters=32,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D(pool_size=(2, 2)),

    # Third Convolution
    layers.Conv2D(
        filters=64,
        kernel_size=(3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D(pool_size=(2, 2)),

    
   # layers.Flatten(), Flatten and GlobalAveragePooling2D() can only choose one since GlobalAveragePooling2D() only accept (width*height*channel)
    layers.GlobalAveragePooling2D(), # to make the 18*18*64 to 1*1*64 reduce the amount of weight
    layers.Dense(128, activation="relu"),
    layers.Dense(6, activation="softmax")

])

model.summary()


# -----------------------------------
# 6. Compile Model
# -----------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)


# -----------------------------------
# 7. Train CNN
# -----------------------------------

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[early_stop]
)


# -----------------------------------
# 8. Evaluate CNN
# -----------------------------------

test_loss, test_accuracy = model.evaluate(test_ds)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# -----------------------------------
# 9. Save Model
# -----------------------------------

model.save("cnn_baseline.keras")


# -----------------------------------
# 10. Plot Training History
# -----------------------------------

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("CNN Training and Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
