# -*- coding: utf-8 -*-
"""
RAcmSDK.py — библиотека автора мода для игры RAcm.

Направление зависимости: SDK импортирует RAcm, а НЕ наоборот.
Весь API определён в RAcm.py; этот файл — тонкая обёртка: переэкспортирует
классы и добавляет мелкие удобства (цвета, константы, хелперы).

Мод — это файл .ram (обычный ZIP-архив) со структурой:

    conf.json   — описание мода (name, version, title, description,
                  author, links, dependencies, entry)
    main.py     — главный входной файл мода
    Assets/     — ресурсы мода

В main.py мод получает готовые объекты и может НЕ импортировать ничего:

    class MyMod(Mod):
        def on_load(self):
            self.ctx.log("Я загрузился!")
            self.ctx.api["hello"] = lambda: "привет из MyMod"
            self.cube = self.ctx.add("box", pos=(0, 0.5, 0), color=sdk.RED)

        def on_update(self, dt):
            self.cube.rot.y += 90 * dt          # вращение куба

        def on_unload(self):
            pass

Либо через sdk-обёртку (эквивалентно):

    import RAcmSDK as sdk

    class MyMod(sdk.Mod):
        ...

Доступ к другому моду:

    other = self.ctx.get_mod("Core")
    other.call("some_api_function", 1, 2)       # None, если функции нет
    other.assets.read_text("data.json")
"""

import math

# Весь игровой API живёт в RAcm.py. SDK зависит от RAcm, а не наоборот.
from RAcm import (  # noqa: F401
    GAME_TITLE,
    GAME_VERSION,
    PRIMITIVE_BUILDERS,
    Camera,
    Entity,
    Mod,
    ModAssets,
    ModContext,
    ModHandle,
    ModInfo,
    Vec3,
    mesh_from_json,
)

__version__ = "2.0.0"


# ---------------------------------------------------------------------------
# Константы примитивов
# ---------------------------------------------------------------------------

BOX = "box"
PLANE = "plane"
SPHERE = "sphere"
CYLINDER = "cylinder"
CONE = "cone"

# Оси
UP = Vec3(0, 1, 0)
DOWN = Vec3(0, -1, 0)
RIGHT = Vec3(1, 0, 0)
LEFT = Vec3(-1, 0, 0)
FORWARD = Vec3(0, 0, -1)
BACK = Vec3(0, 0, 1)
ORIGIN = Vec3(0, 0, 0)

# Базовые цвета (RGB, 0.0..1.0)
WHITE = (1.0, 1.0, 1.0)
BLACK = (0.0, 0.0, 0.0)
RED = (0.90, 0.25, 0.20)
GREEN = (0.25, 0.80, 0.35)
BLUE = (0.25, 0.45, 0.90)
YELLOW = (0.95, 0.85, 0.25)
ORANGE = (0.95, 0.55, 0.15)
PURPLE = (0.60, 0.30, 0.85)
GRAY = (0.55, 0.55, 0.58)
SKY = (0.45, 0.70, 0.95)


# ---------------------------------------------------------------------------
# Мелкие удобства
# ---------------------------------------------------------------------------

def color(hex_value):
    """Цвет из '#RRGGBB' в кортеж (r, g, b) 0.0..1.0."""
    s = str(hex_value).lstrip("#")
    if len(s) == 8:
        s = s[:6]
    if len(s) != 6:
        raise ValueError("ожидается '#RRGGBB', получено %r" % hex_value)
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def vec(x=0.0, y=0.0, z=0.0):
    """Сокращение для Vec3."""
    return Vec3(x, y, z)


def lerp(a, b, t):
    """Линейная интерполяция чисел или Vec3 (t в 0..1)."""
    if isinstance(a, Vec3) and isinstance(b, Vec3):
        return Vec3(a.x + (b.x - a.x) * t,
                    a.y + (b.y - a.y) * t,
                    a.z + (b.z - a.z) * t)
    return a + (b - a) * t


def approach(current, target, rate, dt):
    """Плавно тянет current к target со скоростью rate (число или Vec3)."""
    if isinstance(current, Vec3) and isinstance(target, Vec3):
        delta = (target - current)
        dist = delta.length()
        if dist <= rate * dt or dist == 0:
            return Vec3(*target.as_tuple())
        return current + delta.normalized() * (rate * dt)
    if abs(target - current) <= rate * dt:
        return target
    return current + math.copysign(rate * dt, target - current)


def load_mesh_json(ctx, asset_name):
    """Загружает mesh из Assets мода: mesh = sdk.load_mesh_json(ra, 'models/tree.json')."""
    return mesh_from_json(ctx.assets.read_json(asset_name))


def as_mod(cls):
    """Декоратор-помощник: помечает класс как главный модуль мода.

    Ничего не меняет — движок и так найдёт подкласс Mod. Нужен только для
    читаемости и автодополнения в IDE.
    """
    if not (isinstance(cls, type) and issubclass(cls, Mod)):
        raise TypeError("as_mod применим только к подклассу Mod")
    return cls
