import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import tkinter as tk
from tkinter import Button, Canvas

# Загрузка и подготовка данных MNIST
print("Загрузка данных MNIST...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Нормализация данных
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Создание модели
print("Создание модели...")
model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10, activation='softmax')
])

# Компиляция модели
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Обучение модели
print("Обучение модели...")
model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.1, verbose=1)

# Оценка модели
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nТочность на тестовых данных: {test_acc:.4f}")

# Сохранение модели
model.save('digit_model.h5')
print("Модель сохранена как 'digit_model.h5'")


# Графический интерфейс для рисования
class DigitRecognizer:
    def __init__(self, root, model):
        self.root = root
        self.root.title("Распознавание цифр")
        self.model = model

        # Создание холста для рисования
        self.canvas = Canvas(root, width=280, height=280, bg='white', cursor='cross')
        self.canvas.pack(pady=10)

        # Изображение для сохранения рисунка
        self.image = Image.new('L', (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)

        # Метка для результата
        self.label = tk.Label(root, text="Нарисуйте цифру", font=('Arial', 20))
        self.label.pack(pady=10)

        # Кнопки
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=10)

        Button(btn_frame, text="Распознать", command=self.predict, bg='green', fg='white',
               font=('Arial', 12), padx=20).pack(side=tk.LEFT, padx=5)
        Button(btn_frame, text="Очистить", command=self.clear, bg='red', fg='white',
               font=('Arial', 12), padx=20).pack(side=tk.LEFT, padx=5)

        # Привязка событий мыши
        self.canvas.bind('<B1-Motion>', self.paint)

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        self.canvas.create_oval(x1, y1, x2, y2, fill='black', width=20)
        self.draw.ellipse([x1, y1, x2, y2], fill='black', width=20)

    def predict(self):
        # Изменение размера изображения до 28x28
        img = self.image.resize((28, 28), Image.LANCZOS)
        img_array = np.array(img)

        # Инвертирование цветов (MNIST: белые цифры на черном фоне)
        img_array = 255 - img_array

        # Нормализация
        img_array = img_array.astype('float32') / 255.0

        # Добавление batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Предсказание
        predictions = self.model.predict(img_array, verbose=0)
        predicted_digit = np.argmax(predictions[0])
        confidence = predictions[0][predicted_digit] * 100

        self.label.config(text=f"Цифра: {predicted_digit} (уверенность: {confidence:.1f}%)")

    def clear(self):
        self.canvas.delete('all')
        self.image = Image.new('L', (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.label.config(text="Нарисуйте цифру")


# Запуск приложения
print("\nЗапуск графического интерфейса...")
root = tk.Tk()
app = DigitRecognizer(root, model)
root.mainloop()