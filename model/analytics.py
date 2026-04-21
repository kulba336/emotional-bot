import numpy as np
import model
import data_prepare

predictions = model.model.predict(data_prepare.data_test)
pred_class = np.argmax(predictions, axis = 1)

emotions = ['радость','грусть','злость','страх','нейтральное']
