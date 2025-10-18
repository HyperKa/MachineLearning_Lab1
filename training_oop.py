from abc import ABC, abstractmethod
import math


# 1. Абстрактный базовый класс
class Shape(ABC):
    # Атрибут класса
    shape_count = 0
    PI = 3.14159

    def __init__(self, name, color="white"):
        self.name = name
        self._color = color  # защищенный атрибут
        self.__id = id(self)  # приватный атрибут
        Shape.shape_count += 1

    # Абстрактные методы (должны быть реализованы в дочерних классах)
    @abstractmethod
    def area(self):
        pass

    @abstractmethod
    def perimeter(self):
        pass

    # Property (геттер/сеттер)
    @property
    def color(self):
        return self._color

    @color.setter
    def color(self, value):
        if isinstance(value, str) and value:
            self._color = value
        else:
            print("Color must be non-empty string")

    # Метод для демонстрации доступа к приватному атрибуту
    def get_id(self):
        return self.__id

    # Метод класса
    @classmethod
    def get_shape_count(cls):
        return f"Total shapes created: {cls.shape_count}"

    # Статический метод
    @staticmethod
    def is_valid_dimension(value):
        return isinstance(value, (int, float)) and value > 0

    # Магические методы
    def __str__(self):
        return f"{self.name} (Color: {self.color}, Area: {self.area():.2f})"

    def __repr__(self):
        return f"Shape('{self.name}', '{self.color}')"

    def __eq__(self, other):
        if not isinstance(other, Shape):
            return False
        return self.area() == other.area()

    def __lt__(self, other):
        if not isinstance(other, Shape):
            return NotImplemented
        return self.area() < other.area()

    def __add__(self, other):
        """Сложение площадей"""
        if isinstance(other, Shape):
            return self.area() + other.area()
        return NotImplemented


# 2. Родительский класс (не абстрактный)
class Polygon(Shape):
    def __init__(self, name, sides, color="white"):
        super().__init__(name, color)
        self.sides = sides
        self._dimensions = []  # защищенный список размеров

    @property
    def dimensions(self):
        return self._dimensions.copy()  # возвращаем копию для инкапсуляции

    @dimensions.setter
    def dimensions(self, values):
        if all(self.is_valid_dimension(v) for v in values):
            self._dimensions = list(values)
        else:
            print("All dimensions must be positive numbers")

    def is_regular(self):
        """Проверяет, является ли многоугольник правильным"""
        if len(self._dimensions) < 2:
            return True
        return all(d == self._dimensions[0] for d in self._dimensions)

    def __str__(self):
        return f"{self.name} ({self.sides} sides, Color: {self.color})"


# 3. Дочерний класс 1 - Прямоугольник
class Rectangle(Polygon):
    def __init__(self, width, height, color="blue"):
        super().__init__("Rectangle", 4, color)
        self.dimensions = [width, height]  # используем property setter

    @property
    def width(self):
        return self._dimensions[0] if self._dimensions else 0

    @property
    def height(self):
        return self._dimensions[1] if len(self._dimensions) > 1 else 0

    def area(self):
        return self.width * self.height

    def perimeter(self):
        return 2 * (self.width + self.height)

    def diagonal(self):
        return math.sqrt(self.width ** 2 + self.height ** 2)

    def is_square(self):
        return self.width == self.height

    def __str__(self):
        base_str = super().__str__()
        return f"{base_str} | Size: {self.width}x{self.height} | Area: {self.area()}"


# 4. Дочерний класс 2 - Круг
class Circle(Shape):
    def __init__(self, radius, color="red"):
        super().__init__("Circle", color)
        self._radius = radius

    @property
    def radius(self):
        return self._radius

    @radius.setter
    def radius(self, value):
        if self.is_valid_dimension(value):
            self._radius = value
        else:
            print("Radius must be positive number")

    def area(self):
        return self.PI * self.radius ** 2

    def perimeter(self):
        return 2 * self.PI * self.radius

    def circumference(self):  # синоним для perimeter
        return self.perimeter()

    def diameter(self):
        return 2 * self.radius

    def __str__(self):
        return f"{self.name} (Color: {self.color}, Radius: {self.radius})"


def main():
    print("=" * 60)
    print("ДЕМОНСТРАЦИЯ ВСЕХ КОНЦЕПЦИЙ ООП В PYTHON")
    print("=" * 60)

    # 1. Создание объектов
    print("\n1. СОЗДАНИЕ ОБЪЕКТОВ:")
    rect = Rectangle(5, 3, "blue")
    circle = Circle(4, "red")
    square = Rectangle(4, 4, "green")

    print(f"Создан: {rect}")
    print(f"Создан: {circle}")
    print(f"Создан: {square}")

    # 2. Property и инкапсуляция
    print("\n2. PROPERTY И ИНКАПСУЛЯЦИЯ:")
    print(f"Цвет прямоугольника: {rect.color}")
    rect.color = "yellow"  # используем setter
    print(f"Новый цвет прямоугольника: {rect.color}")

    print(f"Радиус круга: {circle.radius}")
    circle.radius = 5  # используем setter
    print(f"Новый радиус круга: {circle.radius}")

    # 3. Наследование и полиморфизм
    print("\n3. НАСЛЕДОВАНИЕ И ПОЛИМОРФИЗМ:")
    shapes = [rect, circle, square]

    for shape in shapes:
        print(f"{shape.name}: Площадь = {shape.area():.2f}, Периметр = {shape.perimeter():.2f}")

    # 4. Абстрактные методы
    print("\n4. АБСТРАКТНЫЕ МЕТОДЫ (реализованы в дочерних классах):")
    print(f"Площадь прямоугольника: {rect.area()}")
    print(f"Площадь круга: {circle.area():.2f}")

    # 5. Методы класса
    print("\n5. МЕТОДЫ КЛАССА:")
    print(Shape.get_shape_count())
    print(Rectangle.get_shape_count())

    # 6. Статические методы
    print("\n6. СТАТИЧЕСКИЕ МЕТОДЫ:")
    print(f"5 - валидное измерение? {Shape.is_valid_dimension(5)}")
    print(f"-2 - валидное измерение? {Shape.is_valid_dimension(-2)}")

    # 7. Магические методы
    print("\n7. МАГИЧЕСКИЕ МЕТОДЫ:")
    print(f"str: {rect}")
    print(f"repr: {repr(rect)}")
    print(f"rect == square? {rect == square}")
    print(f"rect < circle? {rect < circle}")
    print(f"Сумма площадей rect + circle: {rect + circle:.2f}")

    # 8. Дополнительные методы дочерних классов
    print("\n8. УНИКАЛЬНЫЕ МЕТОДЫ ДОЧЕРНИХ КЛАССОВ:")
    print(f"Прямоугольник - квадрат? {square.is_square()}")
    print(f"Прямоугольник - квадрат? {rect.is_square()}")
    print(f"Диагональ прямоугольника: {rect.diagonal():.2f}")
    print(f"Диаметр круга: {circle.diameter()}")
    print(f"Окружность круга: {circle.circumference():.2f}")

    # 9. Проверка типов и наследования
    print("\n9. ПРОВЕРКА ТИПОВ И НАСЛЕДОВАНИЯ:")
    print(f"rect является Shape? {isinstance(rect, Shape)}")
    print(f"rect является Polygon? {isinstance(rect, Polygon)}")
    print(f"rect является Rectangle? {isinstance(rect, Rectangle)}")
    print(f"circle является Polygon? {isinstance(circle, Polygon)}")

    print(f"Тип rect: {type(rect)}")
    print(f"Базовые классы Rectangle: {Rectangle.__bases__}")

    # 10. Работа с защищенными и приватными атрибутами
    print("\n10. ДОСТУП К АТРИБУТАМ:")
    print(f"Защищенный атрибут цвета: {rect._color}")  # convention - не рекомендуется
    # print(f"Приватный атрибут: {rect.__id}")  # Ошибка!
    print(f"Приватный атрибут через name mangling: {rect._Shape__id}")  # возможно, но не рекомендуется

    # 11. MRO (Method Resolution Order)
    print("\n11. ПОРЯДОК РАЗРЕШЕНИЯ МЕТОДОВ (MRO):")
    print(f"MRO Rectangle: {Rectangle.__mro__}")
    print(f"MRO Circle: {Circle.__mro__}")

    print("\n" + "=" * 60)
    print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА!")
    print("=" * 60)


if __name__ == "__main__":
    main()