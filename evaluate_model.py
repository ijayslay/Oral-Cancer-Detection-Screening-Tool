# evaluate_model.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# --- Parameters ---
MODEL_PATH = 'best_model.keras'
TEST_DIR = 'data/test'
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# --- Load the best model that was saved during training ---
print(f"Loading model from: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

# --- Create a data generator for the test set ---
# NOTE: No data augmentation is applied, only rescaling.
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False  # Crucial for a consistent evaluation
)

# --- Evaluate the model on the test data ---
print("\nEvaluating model on the unseen test dataset...")
results = model.evaluate(test_generator)

# --- Print the results in a clean format ---
print("\n--- Final Test Results ---")
print(f"Test Loss:      {results[0]:.4f}")
print(f"Test Accuracy:  {results[1] * 100:.2f}%")