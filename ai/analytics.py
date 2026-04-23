import numpy as np
import model
import data_prepare
from sklearn.metrics import confusion_matrix, classification_report

predictions = model.model.predict(data_prepare.data_test)
pred_classes = np.argmax(predictions, axis = 1)

emotions = ['радость','грусть','злость','страх','нейтральное']

conf_matrix = confusion_matrix(data_prepare.target_test, pred_classes)
print(conf_matrix)

print(classification_report(data_prepare.target_test, pred_classes, target_names = emotions))

model.model.save('emotional_model.h5')