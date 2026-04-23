import telebot
import pickle 
from keras.models import load_model
import numpy as np

model = load_model('emotional_model.h5')

with open('vectorizer.pkl', 'rb') as file:
    vectorizer = pickle.load(file)

token = ''
bot = telebot.TeleBot(token)

emotions = ['радость','грусть','злость','страх','нейтральное']

def convert_message_text(text):
    text_vec = vectorizer.transform([text]).toarray()
    predict = model.predict(text_vec, verbose = 0)
    index = np.argmax(predict)
    return emotions[index]

@bot.message_handler(commands = ['start'])
def start(message):
    bot.send_message(message.chat.id, 'Привет! Я бот, который может определять эмоции по тексту\nНапиши любое предложение')

@bot.message_handler(content_types = ['text'])
def get_text(message):
    emotion = convert_message_text(message.text)
    bot.send_message(message.chat.id, f'Эмоция: {emotion}')

bot.infinity_polling()