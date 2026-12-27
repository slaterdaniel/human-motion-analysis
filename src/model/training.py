from tensorflow import keras

def train_models(training_data, side_view_answer_key, front_view_answer_key, engines):

    for name, data in zip(engines, training_data):
        answer_key = front_view_answer_key if 'front' in name else side_view_answer_key
        print(len(data), len(side_view_answer_key), len(front_view_answer_key))
        model = keras.models.load_model(f'assets/phase_classifier_models/{name}_phase_classifier.keras')
        model.fit(data, answer_key, epochs=40, batch_size=64, validation_split=0.2, shuffle=True)
        model.save(f'assets/phase_classifier_models/{name}_phase_classifier.keras')

