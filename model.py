from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Flatten
from keras.layers import Dense

def build_model():
    model = Sequential() # Neural network

    # First conv. layer w/ max pooling (next 2 lines)
    model.add(
        Conv2D( # Conv2D: Convolutional layer, applies filters across an image (2D grid) to extract spatial features
            20, # 20 is the amount of filters -- the amount of feature maps learned/generated in the layer
            (5, 5), # (5, 5) is the size of each filter, so the window is a 5x5 sliding window that computes features
            padding="same", # padding is how the convolution deals with borders of the input. Options are "valid" or "same"
            input_shape=(20, 20, 1), # input_shape=(20,20,1) is the shape of the input. the height and width of the image are 20 pixels, and the 1 is the amount of channels, so 1 means it's grayscale
            activation="relu"# ReLU is rectified linear unit activation which introduces non-linearity (helps model learn complex patterns more effectively)
        )
    )

    model.add(
        MaxPooling2D( # Downsampling operation, reduces spatial size of feature maps while keeping depth the same
            pool_size=(2, 2), # Size of pooling window -- for each 2x2 block in the image, we only keep the max value
            strides=(2, 2) # how far the pooling window moves each step, so 2 pixels horiz. and vert. 
        )
    )

    # First layer done

    # Second conv. layer w/ max pooling (next 2 lines)
    model.add(
        Conv2D(
            50,
            (5, 5),
            padding="same",
            activation="relu"
        )
    )

    model.add(
        MaxPooling2D(
            pool_size=(2,2),
            strides=(2,2)
        )
    )
    # Second layer done

    # Hidden layer w/ 500 nodes
    model.add(
        Flatten() # Turns a 3D feature map into a 1D vector -- necessary because Dense (fully connected) layers expect 1D inputs
    )

    model.add(
        Dense(
            500, # 500 layers
            activation="relu" # Rectified linear unit activation again
        )
    )
    # End of hidden layer

    # Output layer 
    model.add(
        Dense(
            32, # 32 is the amount of characters (since O/0 and I/1 are excluded)
            activation="softmax" # Turns raw numbers into probabilities between 0 and 1, sum of all outputs is 1
        )
    )
    # Compile TensorFlow model
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

