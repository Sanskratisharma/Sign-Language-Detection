
from function import *

from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Input, Dense, Dropout
import tensorflow as tf

import numpy as np
import os

# Map actions to numerical values
label_map = {label: num for num, label in enumerate(actions)}

# Load keypoints and labels
sequences = []
labels = []

for action in actions:
    for sequence in range(no_sequences):

        npy_path = os.path.join(
            DATA_PATH, action, str(sequence), '29.npy'
        )

        if os.path.exists(npy_path):
            res = np.load(npy_path)
            sequences.append(res)
            labels.append(label_map[action])
        else:
            print(f'Missing file: {npy_path}')

# Convert to arrays
X = np.array(sequences)
y = to_categorical(labels, num_classes=len(actions)).astype(int)

print("X shape:", X.shape)
print("Y shape:", y.shape)

# Split training and testing data
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

# TensorBoard logs
log_dir = os.path.join('Logs')
tb_callback = tf.keras.callbacks.TensorBoard(
    log_dir='./Logs',
    histogram_freq=0,
    write_graph=False,
    profile_batch=0,
    update_freq='epoch'
)

# Build Dense Neural Network
model = Sequential([
    Input(shape=(126,)),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(len(actions), activation='softmax')
])

# Compile model
model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)

# Train model
model.fit(
    x_train,
    y_train,
    epochs=100,
    callbacks=[tb_callback],
    validation_data=(x_test, y_test)
)

# Display model summary
model.summary()

# Save model
model_json = model.to_json()

with open('model.json', 'w') as json_file:
    json_file.write(model_json)

model.save('model.h5')

print('Saved model successfully!')


