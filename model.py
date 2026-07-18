import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

def build_model(input_shape, output_size, learning_rate=0.001):
    """
    Builds a simple DQN model.
    """
    inputs = layers.Input(shape=(input_shape,))
    x = layers.Dense(256, activation='relu')(inputs)
    x = layers.Dense(256, activation='relu')(x)
    outputs = layers.Dense(output_size, activation='linear')(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(loss='mse', optimizer=optimizers.Adam(learning_rate=learning_rate))
    return model