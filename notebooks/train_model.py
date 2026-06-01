import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

from tensorflow.keras.utils import to_categorical

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# =====================================
# LOAD DATASET
# =====================================

(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# =====================================
# CLASS NAMES
# =====================================

class_names = [

    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck"

]

# =====================================
# NORMALIZATION
# =====================================

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# =====================================
# ONE HOT ENCODING
# =====================================

y_train_cat = to_categorical(
    y_train,
    10
)

y_test_cat = to_categorical(
    y_test,
    10
)

# =====================================
# CNN MODEL
# =====================================

model = Sequential()

# Conv Block 1
model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu",
        padding="same",
        input_shape=(32,32,3)
    )
)

model.add(
    BatchNormalization()
)

model.add(
    Conv2D(
        32,
        (3,3),
        activation="relu"
    )
)

model.add(
    MaxPooling2D(
        pool_size=(2,2)
    )
)

model.add(
    Dropout(0.25)
)

# Conv Block 2
model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu",
        padding="same"
    )
)

model.add(
    BatchNormalization()
)

model.add(
    Conv2D(
        64,
        (3,3),
        activation="relu"
    )
)

model.add(
    MaxPooling2D(
        pool_size=(2,2)
    )
)

model.add(
    Dropout(0.25)
)

# Dense Layers
model.add(
    Flatten()
)

model.add(
    Dense(
        512,
        activation="relu"
    )
)

model.add(
    Dropout(0.5)
)

model.add(
    Dense(
        10,
        activation="softmax"
    )
)

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# MODEL SUMMARY
# =====================================

model.summary()

# =====================================
# TRAINING
# =====================================

history = model.fit(

    x_train,
    y_train_cat,

    epochs=15,

    batch_size=64,

    validation_data=(
        x_test,
        y_test_cat
    )

)

# =====================================
# EVALUATION
# =====================================

loss, accuracy = model.evaluate(
    x_test,
    y_test_cat
)

print("\nTest Accuracy :", accuracy)

# =====================================
# PREDICTIONS
# =====================================

y_pred = model.predict(
    x_test
)

y_pred_classes = np.argmax(
    y_pred,
    axis=1
)

# =====================================
# CLASSIFICATION REPORT
# =====================================

print(
    classification_report(
        y_test,
        y_pred_classes
    )
)

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred_classes
)

print("\nConfusion Matrix\n")
print(cm)

# =====================================
# ACCURACY GRAPH
# =====================================

plt.figure(
    figsize=(6,4)
)

plt.plot(
    history.history["accuracy"],
    label="Train Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title(
    "Model Accuracy"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Accuracy"
)

plt.legend()

plt.show()

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(
    figsize=(6,4)
)

plt.plot(
    history.history["loss"],
    label="Train Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    "Model Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "Loss"
)

plt.legend()

plt.show()

# =====================================
# SAVE MODEL
# =====================================

model.save(
    "../models/cnn_model.h5"
)

print(
    "\n✅ CNN Model Saved Successfully"
)