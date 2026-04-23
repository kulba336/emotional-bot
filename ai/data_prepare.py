import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import pickle

# чтение csv файла
dataset = pd.read_csv('sentiment_dataset.csv')
print(dataset)

data = dataset['text'] # достаем текстовые данные
target = dataset['label']

# векторизуем текстовые данные (преобразование в вектор чисел)
vectorizer = TfidfVectorizer(max_features = 1000) # преобразовываем в массив
data = vectorizer.fit_transform(data.text).toarray()

data_train, data_test, target_train, target_test = train_test_split(data, target, test_size = 0.2, random_state = 42, stratify = target)

with open('vectorizer.pkl','wb') as file:
    pickle.dump(vectorizer,file)
