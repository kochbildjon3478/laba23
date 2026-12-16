import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Лабораторная работа 23. Компьютерное зрение: распознавание цифр.

# Задание 1. Смотрим на пиксели первой цифры.
digits = load_digits()
img = digits.images[0]

print("Форма изображения:", img.shape)
print("Правильная цифра:", digits.target[0])
print(img)
print("Количество признаков:", img.ravel().size)

# Задание 2. Применяем усредняющий фильтр 3 на 3.
blur = img.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img[row - 1:row + 2, col - 1:col + 2]
        blur[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2, figsize=(6, 3))
for ax, picture, name in zip(
    axes, [img, blur], ["Original", "Blur"]
):
    ax.imshow(picture, cmap="gray", vmin=0, vmax=16)
    ax.set_title(name)
    ax.axis("off")
fig.tight_layout()
fig.savefig("pixels.png", dpi=150)
plt.close(fig)

# Самостоятельное задание 1. Повторяем просмотр для изображения с индексом 8.
img_8 = digits.images[8]
blur_8 = img_8.copy()
for row in range(1, 7):
    for col in range(1, 7):
        patch = img_8[row - 1:row + 2, col - 1:col + 2]
        blur_8[row, col] = patch.mean()

fig, axes = plt.subplots(1, 2, figsize=(6, 3))
for ax, picture, name in zip(
    axes, [img_8, blur_8], ["Original 8", "Blur 8"]
):
    ax.imshow(picture, cmap="gray", vmin=0, vmax=16)
    ax.set_title(name)
    ax.axis("off")
fig.tight_layout()
fig.savefig("pixels_8.png", dpi=150)
plt.close(fig)
print("Цифра с индексом 8 имеет метку:", digits.target[8])

# Обучаем нейронную сеть для распознавания цифр.
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16,
    digits.target,
    test_size=0.25,
    stratify=digits.target,
    random_state=42
)

model = MLPClassifier(
    hidden_layer_sizes=(32,),
    max_iter=300,
    random_state=42,
    early_stopping=True
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print("Матрица ошибок:")
print(confusion_matrix(y_test, pred))

joblib.dump(model, "digits_model.joblib")
restored_model = joblib.load("digits_model.joblib")
print("Прогноз первой тестовой цифры:",
      restored_model.predict(X_test[:1])[0])

# Самостоятельное задание 2. Сравниваем прогноз для исходной и сглаженной цифры.
original_prediction = restored_model.predict((img / 16).reshape(1, -1))[0]
blur_prediction = restored_model.predict((blur / 16).reshape(1, -1))[0]
print("\nПроверка одной картинки:")
print("Правильная цифра:", digits.target[0])
print("Прогноз исходной:", original_prediction)
print("Прогноз после фильтра:", blur_prediction)

# Самостоятельное задание 3. Сохраняем галерею до четырёх ошибок модели.
wrong = np.flatnonzero(pred != y_test)
fig, axes = plt.subplots(2, 2, figsize=(6, 6))
axes = axes.ravel()

for ax in axes:
    ax.axis("off")

for ax, index in zip(axes, wrong[:4]):
    picture = X_test[index].reshape(8, 8) * 16
    ax.imshow(picture, cmap="gray", vmin=0, vmax=16)
    ax.set_title(
        f"Правильно: {y_test[index]}\nМодель: {pred[index]}"
    )
    ax.axis("off")

fig.tight_layout()
fig.savefig("errors.png", dpi=150)
plt.close(fig)

print("Количество ошибок:", len(wrong))
if len(wrong) > 0:
    first = wrong[0]
    print(
        "Пример ошибки: правильная цифра",
        y_test[first],
        ", модель предсказала",
        pred[first]
    )
else:
    print("На тестовой выборке ошибок нет.")

print("\nРабота завершена. Созданы pixels.png, pixels_8.png и errors.png.")
