import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

# ------------------------------------------
# Parameters
# ------------------------------------------
batch_size = 32
img_height = 250
img_width = 250

# ------------------------------------------
# Load Dataset
# ------------------------------------------
train_dir = 'New Plant Diseases Dataset(Augmented)/train'
val_dir = 'New Plant Diseases Dataset(Augmented)/valid'

training_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir,
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

validation_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir,
    seed=42,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = training_ds.class_names
print("Classes:", class_names)

# ------------------------------------------
# CNN Model
# ------------------------------------------
model = tf.keras.Sequential([
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(256, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

# ------------------------------------------
# Compile Model
# ------------------------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ------------------------------------------
# Train Model
# ------------------------------------------
history = model.fit(
    training_ds,
    validation_data=validation_ds,
    epochs=10
)

# ------------------------------------------
# Plot Training Graph
# ------------------------------------------
plt.figure(figsize=(10,5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title("Loss Graph")
plt.show()

plt.figure(figsize=(10,5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title("Accuracy Graph")
plt.show()

# ------------------------------------------
# Prediction Visualization
# ------------------------------------------
plt.figure(figsize=(12,12))

for images, labels in validation_ds.take(1):
    predictions = model.predict(images)

    for i in range(12):
        ax = plt.subplot(3, 4, i + 1)

        plt.imshow(images[i].numpy().astype("uint8"))

        predicted_label = class_names[np.argmax(predictions[i])]
        actual_label = class_names[labels[i]]

        plt.title(f"Pred: {predicted_label}\nActual: {actual_label}")
        plt.axis("off")

plt.show()