from keras.src.utils.dataset_utils import labels_to_dataset_tf
from tensorflow import keras

# Phases:
# 0 - Right Ground Contact
# 1 - Right Propulsion
# 2 - Right Flight
# 3 - Left Ground Contact
# 4 - Left Propulsion
# 5 - Left Flight

def model_format(window_size, num_features):
    model = keras.Sequential([
        # Input
        keras.layers.Input(shape=(window_size, num_features)),

        keras.layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
        keras.layers.MaxPooling1D(pool_size=2),

        keras.layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
        keras.layers.MaxPooling1D(pool_size=2),

        keras.layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),

        keras.layers.GlobalAveragePooling1D(),
        keras.layers.Dense(64, activation='relu'),

        # Output
        keras.layers.Dense(6, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_models(engines):
    window_size = 9

    for name in engines:
        num_features = 58 if 'front' in name else 62

        model = model_format(window_size, num_features)
        model.summary()
        model.save(f'assets/phase_classifier_models/{name}_phase_classifier.keras')

