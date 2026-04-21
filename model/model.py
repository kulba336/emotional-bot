from keras.models import Sequential
from keras.layers import Dense
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping
import data_prepare

target_train_cat = to_categorical(data_prepare.target_train, num_classes = 5)
target_test_cat = to_categorical(data_prepare.target_test, num_classes = 5)
