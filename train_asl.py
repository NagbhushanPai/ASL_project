"""
Minimal training script adapted from the notebook. Uses ASL_DATASET_DIR env var or defaults to the inner dataset folder.
Saves trained model to ./models/asl_model.h5
"""
import os
import re
import splitfolders
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Config
ASL_DATASET_DIR = os.environ.get('ASL_DATASET_DIR', 'd:/projects/American Sign Language/asl_dataset/asl_dataset')
if not ASL_DATASET_DIR.endswith(os.sep):
    ASL_DATASET_DIR = ASL_DATASET_DIR + os.sep

output_dir = os.path.join(os.getcwd(), 'asl_split')
if not os.path.exists(output_dir):
    os.makedirs(output_dir, exist_ok=True)

# split dataset (only if not already split)
if not (os.path.exists(os.path.join(output_dir, 'train')) and os.listdir(os.path.join(output_dir, 'train'))):
    print('Splitting dataset...')
    splitfolders.ratio(ASL_DATASET_DIR, output=output_dir, seed=1333, ratio=(0.8, 0.1, 0.1))

# safe removal of possible extra folder
import shutil
for split in ['train', 'val', 'test']:
    extra = os.path.join(output_dir, split, 'asl_dataset')
    if os.path.exists(extra):
        shutil.rmtree(extra)

train_path = os.path.join(output_dir, 'train')
val_path = os.path.join(output_dir, 'val')
test_path = os.path.join(output_dir, 'test')

batch = 32
image_size = 200
img_channel = 3
n_classes = 36

# data generator
datagen = ImageDataGenerator(rescale=1.0/255)
train_data = datagen.flow_from_directory(directory=train_path, target_size=(image_size, image_size), batch_size=batch, class_mode='categorical')
val_data = datagen.flow_from_directory(directory=val_path, target_size=(image_size, image_size), batch_size=batch, class_mode='categorical')
test_data = datagen.flow_from_directory(directory=test_path, target_size=(image_size, image_size), batch_size=batch, class_mode='categorical', shuffle=False)

# model
model = Sequential()
model.add(Conv2D(32, 3, activation='relu', padding='same', input_shape=(image_size, image_size, img_channel)))
model.add(Conv2D(32, 3, activation='relu', padding='same'))
model.add(MaxPooling2D(padding='same'))
model.add(Dropout(0.2))

model.add(Conv2D(64, 3, activation='relu', padding='same'))
model.add(Conv2D(64, 3, activation='relu', padding='same'))
model.add(MaxPooling2D(padding='same'))
model.add(Dropout(0.3))

model.add(Conv2D(128, 3, activation='relu', padding='same'))
model.add(Conv2D(128, 3, activation='relu', padding='same'))
model.add(MaxPooling2D(padding='same'))
model.add(Dropout(0.4))

model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(n_classes, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

early_stoping = EarlyStopping(monitor='val_loss', min_delta=0.001, patience=5, restore_best_weights=True, verbose=1)
reduce_learning_rate = ReduceLROnPlateau(monitor='val_accuracy', patience=2, factor=0.5, verbose=1)

# Train
epochs = 10
model.fit(train_data, validation_data=val_data, epochs=epochs, callbacks=[early_stoping, reduce_learning_rate])

# Save model
os.makedirs('models', exist_ok=True)
model_path = os.path.join('models', 'asl_model_script.h5')
model.save(model_path)
print('Saved model to', model_path)

# Evaluate
loss, acc = model.evaluate(test_data, verbose=0)
print(f'Test accuracy: {acc*100:.2f}%', 'loss:', loss)
