from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping
import data_prepare

target_train_cat = to_categorical(data_prepare.target_train, num_classes = 5)
target_test_cat = to_categorical(data_prepare.target_test, num_classes = 5)

model = Sequential(
    Dense(256, activation = 'relu', input_shape = (1000,)),
    Dropout(0.3),
    Dense(128, activation = 'relu'),
    Dropout(0.3),
    Dense(5, activation = 'softmax')
)

model.compile(
    optimizer = 'adam',
    loss = 'categorical_crossentopy',
    metrics = ['accuracy']
)

model.summary()