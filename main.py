# main.py

import os
import time
from abc import ABC, abstractmethod
from functools import wraps
from io import BytesIO

import cv2
import numpy as np
import requests                             # тут responce зарезервирован как объект
from PIL import Image


# Декоратор для измерения времени
def time_it(func):
    """Декоратор для измерения времени выполнения метода."""

    @wraps(func)
    def wrapper(*args, **kwargs):           # Создание обертки над функцией
        start_time = time.time()
        result = func(*args, **kwargs)      # Выполнение исходной функции со всеми аргументами
        end_time = time.time()
        print(f"Метод '{func.__name__}' выполнялся {end_time - start_time:.4f} секунд.")
        return result

    return wrapper                          # Возвращение новой функии-обертки


# --- Иерархия классов для изображений ---

class DogImage(ABC):
    """Абстрактный базовый класс для представления изображения собаки."""

    def __init__(self, image_url, breed_info):
        self._image_url = image_url
        self._breed_info = breed_info
        self._image_array = self._download_and_convert_image()

    def _download_and_convert_image(self):
        """Загружает изображение по URL и преобразует его в массив NumPy."""
        try:
            response = requests.get(self._image_url)            # отправка GET запроса
            response.raise_for_status()                         # Проверка на ошибки HTTP (200 Ok/ 404 not found)
            image = Image.open(BytesIO(response.content))       # Создание файла с содержимым из байтов в "BytesIO(response.content)" для доступа к методам read/write. BytesIO это класс-обертка над строкой байтов
            return np.array(image)                              # от Pillow изображения конверт в np поток байтов
        except requests.RequestException as e:
            print(f"Ошибка при загрузке изображения: {e}")
            return None

    # ИЗВЛЕЧЕНИЕ ПОРОДЫ СОБАКИ
    @property
    def breed_name(self):
        """Возвращает название породы как свойство объекта."""
        return self._breed_info.get('name', 'Unknown') if self._breed_info else 'Unknown'

    @abstractmethod
    def detect_edges_custom(self):
        """Абстрактный метод для выделения контуров (реализован в дочерних классах)."""
        pass

    # Преобразование массива в чб изображение и вызов метода Кэнни заменяет ручные
    # реализации, где для каждой цветовой палитры свой метод обработки
    def detect_edges_library(self):
        """Выделение контуров с использованием готовой функции из библиотеки OpenCV (метод Кэнни)."""
        if self._image_array is not None:
            # Метод Кэнни лучше всего работает с одноканальным (серым) изображением

            gray = cv2.cvtColor(self._image_array, cv2.COLOR_RGB2GRAY)
            return cv2.Canny(gray, 50, 200)
        return None


    # Из-за дублирования логики в кастомных реализациях для цветных и чб изобр. логика объединена тут:
    def _detect_edges_sobel(self, gray_image):
        """
        Общая логика выделения границ оператором Собеля.
        Принимает на вход уже готовое черно-белое изображение.
        """
        # Размытие по Гауссу для удаления шума.
        blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)     # 0 - размер колокола ядра гаусса - default

        # Вычисление градиентов по X и Y.
        sobelx = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)     # Вычисление поэлементного умножения ядра Gx на вход
        sobely = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)     # Вычисление поэлементного умножения ядра Gy на вход

        # Вычисление магнитуды градиента для усреднения значимости по двум осям
        magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)

        # Нормализация результата в диапазон 0-255.
        output_uint8 = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)  # None - выходная матрица, минимаксная нормализация, тип возвращ. данных - cv_8u = byte

        return output_uint8

    def save_image(self, directory, filename):
        """Сохраняет текущее изображение в указанную директорию."""
        if self._image_array is not None:
            path = os.path.join(directory, filename)
            Image.fromarray(self._image_array).save(path)

    def save_processed_image(self, directory, filename, processed_array):
        """Сохраняет обработанное изображение (например, с контурами)."""
        if processed_array is not None:
            path = os.path.join(directory, filename)
            Image.fromarray(processed_array.astype(np.uint8)).save(path)

    def __str__(self):
        """Строковое представление объекта."""
        return f"Изображение собаки породы: {self.breed_name}, URL: {self._image_url}"

    def __add__(self, other):
        """Перегрузка оператора сложения (+) для смешивания двух изображений."""
        if isinstance(other, DogImage) and self._image_array.shape == other._image_array.shape:
            blended_array = cv2.addWeighted(self._image_array, 0.5, other._image_array, 0.5, 0)
            new_dog_image = ColorDogImage(self._image_url, self._breed_info)
            new_dog_image._image_array = blended_array
            return new_dog_image
        return NotImplemented

    def __sub__(self, other):
        """Перегрузка оператора вычитания (-) для нахождения разницы между изображениями."""
        if isinstance(other, DogImage) and self._image_array.shape == other._image_array.shape:
            subtracted_array = cv2.subtract(self._image_array, other._image_array)
            new_dog_image = ColorDogImage(self._image_url, self._breed_info)
            new_dog_image._image_array = subtracted_array
            return new_dog_image
        return NotImplemented


class ColorDogImage(DogImage):
    """Конкретная реализация класса для цветного изображения собаки."""

    def detect_edges_custom(self):
        if self._image_array is not None:
            # Перевод в ЧБ
            gray = cv2.cvtColor(self._image_array, cv2.COLOR_RGB2GRAY)

            return self._detect_edges_sobel(gray)
        return None


class GrayscaleDogImage(DogImage):
    """Конкретная реализация класса для черно-белого изображения собаки."""

    def __init__(self, image_url, breed_info):
        super().__init__(image_url, breed_info)
        # Дополнительно конвертируем изображение в Ч/Б сразу после загрузки
        if self._image_array is not None:
            self._image_array = cv2.cvtColor(self._image_array, cv2.COLOR_RGB2GRAY)

    def detect_edges_custom(self):
        """Реализация выделения контуров для уже черно-белого изображения."""
        if self._image_array is not None:
            return self._detect_edges_sobel(self._image_array)
        return None


# --- Класс-API-обработчик ---
class DogImageProcessor:
    """Управляет процессом: получает данные от API, обрабатывает и сохраняет изображения."""

    def __init__(self, api_key, output_dir="dog_images"):
        self._api_key = api_key
        self._output_dir = output_dir
        self._api_url = "https://api.thedogapi.com/v1/images/search"
        self._create_output_directory()

    @time_it
    def _create_output_directory(self):                                 # ясно
        """Создает директорию для сохранения изображений, если она не существует."""
        os.makedirs(self._output_dir, exist_ok=True)
        print(f"Директория '{self._output_dir}' для изображений готова.")

    @time_it
    def fetch_dog_images(self, limit=3, image_type='color'):
        """Загружает данные об изображениях собак с TheDogAPI."""
        headers = {"x-api-key": self._api_key}                          # В заголовке только api_key
        params = {"has_breeds": 1, "limit": limit}                      # Только с породами=true и число изображений
        try:
            response = requests.get(self._api_url, headers=headers, params=params)
            response.raise_for_status()
            images_data = response.json()                               # Преобразование JSON-ответа в список словарей
            print(images_data[0])
            dog_images = []                                             # Хранение всех данных об ОДНОЙ собаке на фото, извлечение породы через ключ breed_name внутри функции Собеля
            for data in images_data:
                breed_info = data['breeds'][0] if data['breeds'] else {}
                if image_type == 'color':
                    dog_images.append(ColorDogImage(data['url'], breed_info))
                elif image_type == 'bw':
                    dog_images.append(GrayscaleDogImage(data['url'], breed_info))
            return dog_images
        except requests.RequestException as e:
            print(f"Ошибка при запросе к API: {e}")
            return []

    @time_it
    def process_and_save_images(self, dog_images):
        """Последовательно обрабатывает и сохраняет все полученные изображения."""
        for i, dog_image in enumerate(dog_images, 1):
            if dog_image._image_array is not None:
                print(f"Обработка изображения {i}: {dog_image}")
                breed_name = dog_image.breed_name.lower().replace(" ", "_")

                # Сохранение исходного изображения
                original_filename = f"{i}_{breed_name}_original.png"
                dog_image.save_image(self._output_dir, original_filename)

                # Обработка и сохранение (кастомный метод)
                edges_custom = dog_image.detect_edges_custom()
                processed_custom_filename = f"{i}_{breed_name}_processed_custom.png"
                dog_image.save_processed_image(self._output_dir, processed_custom_filename, edges_custom)

                # Обработка и сохранение (библиотечный метод)
                edges_library = dog_image.detect_edges_library()
                processed_library_filename = f"{i}_{breed_name}_processed_library.png"
                dog_image.save_processed_image(self._output_dir, processed_library_filename, edges_library)


# --- Точка входа в программу ---

def main():
    """Основная функция для запуска всего процесса."""
    API_KEY = "live_8Od9TaTem2eUd0bw6L2SuWJc5C7Yevgy1MvyoWofQ7vYOUHmiumURCrZ5hKFQpVf"   # Вынужденная мера хранения ключа

    processor = DogImageProcessor(api_key=API_KEY)                                      # Внутри класса по умолчанию указана директория

    # Запрашиваем 3 цветных изображения
    dog_images_to_process = processor.fetch_dog_images(limit=3, image_type='color')
    if dog_images_to_process:
        processor.process_and_save_images(dog_images_to_process)
    else:
        print("Не удалось получить изображения для обработки.")


if __name__ == "__main__":
    main()