import telebot
import pickle 
from keras.models import load_model

model = load_model('emotional_model.h5')

with open('vectorizer.pkl', 'rb') as file:
    vectorizer = pickle.load(file)

token = ''
bot = telebot.TeleBot(token)

