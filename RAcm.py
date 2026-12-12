# -*- coding: utf-8 -*-
"""
RAcm.py — пустая 3D-игра-платформа RAcm (GUI + OpenGL).

Игра не содержит контента: весь контент добавляется модами.

Мод — файл <ИмяМода>.ram в папке ./mods (обычный ZIP-архив) со структурой:

    conf.json   — описание мода: name, version, title, description,
                  author, links, dependencies, entry (по умолчанию main.py)
    main.py     — главный входной файл мода
    Assets/     — ресурсы мода

В main.py мода доступны:
    ra    — ModContext, игровой API этого мода (сцена, события, другие моды)
    sdk   — RAcmSDK (тонкая обёртка над этим файлом, опционально)
    Mod   — базовый класс модуля мода (on_load / on_update / on_event / on_unload)
    Entity, Vec3 — примитивы 3D-сцены

Текстуры: ra.add("box", texture="textures/dirt1.png") — файл берётся из
папки Assets мода-владельца, загружается один раз и кэшируется. Для
повтора текстуры на большой плоскости используйте uv_scale=N.

Этот файл НЕ зависит от RAcmSDK.py: весь API модов определён здесь.
RAcmSDK.py — необязательная библиотека автора мода, она импортирует RAcm.

Запуск:      python RAcm.py [--fps N] [--mods DIR] [--ticks N] [--no-window]
Управление:  WASD / стрелки — движение, Space/Ctrl — вверх/вниз, Shift — быстрее,
             ЛКМ (удерживать) — обзор мышью, колесо — скорость, F3 — HUD, Esc — выход.

Консоль (строки на stdin):
    help | mods | info <Мод> | emit <событие> [json] | call <Мод> <функция> | quit
"""

import ctypes
import io
import json
import math
import os
import sys
import threading
import time
import traceback
import zipfile
from collections import OrderedDict

try:
    import pygame
    from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE
except ImportError:
    sys.exit("RAcm: требуется pygame — pip install pygame")

try:
    import numpy as np
except ImportError:
    sys.exit("RAcm: требуется numpy — pip install numpy")

try:
    from OpenGL import GL
    from OpenGL.error import GLError
except ImportError:
    sys.exit("RAcm: требуется PyOpenGL — pip install PyOpenGL")

GAME_TITLE = "RAcm"
GAME_VERSION = "2.0.0"
MAX_UPDATE_ERRORS = 3   # после этого мод отключается
DEFAULT_FPS = 60

# При запуске `python RAcm.py` файл выполняется как __main__, а RAcmSDK делает
# `from RAcm import ...`. Без алиаса создался бы второй экземпляр модуля, и
# подклассы Mod из mod-ов не прошли бы issubclass-проверку движка.
if __name__ == "__main__" and "RAcm" not in sys.modules:
    sys.modules["RAcm"] = sys.modules["__main__"]


def _key_code(key):
    """'w'/'F'/'escape'/'return' -> код клавиши pygame.

    Уже готовый числовой код возвращается как есть. Константы pygame
    появляются только после pygame.init().
    """
    if not isinstance(key, str):
        return key
    for name in ("K_" + key.upper(), "K_" + key.lower(), "K_" + key):
        code = getattr(pygame, name, None)
        if code is None:
            code = getattr(getattr(pygame, "constants", None), name, None)
        if code is not None:
            return code
    raise ValueError("неизвестная клавиша: %s (или pygame.init() ещё не вызван)" % key)


# ===========================================================================
# Математика
# ===========================================================================

class Vec3:
    """Простой 3D-вектор для API модов."""

    __slots__ = ("x", "y", "z")

    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def as_tuple(self):
        return (self.x, self.y, self.z)

    def length(self):
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self):
        ln = self.length() or 1.0
        return Vec3(self.x / ln, self.y / ln, self.z / ln)

    def __add__(self, o):
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o):
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s):
        return Vec3(self.x * s, self.y * s, self.z * s)

    def __iter__(self):
        return iter(self.as_tuple())

    def __repr__(self):
        return "Vec3(%.2f, %.2f, %.2f)" % self.as_tuple()


def _perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype="float32")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye, target):
    ex, ey, ez = eye
    tx, ty, tz = target
    ux, uy, uz = 0.0, 1.0, 0.0
    zx, zy, zz = ex - tx, ey - ty, ez - tz
    ln = math.sqrt(zx * zx + zy * zy + zz * zz) or 1.0
    zx, zy, zz = zx / ln, zy / ln, zz / ln
    xx = uy * zz - uz * zy
    xy = uz * zx - ux * zz
    xz = ux * zy - uy * zx
    ln = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / ln, xy / ln, xz / ln
    yx = zy * xz - zz * xy
    yy = zz * xx - zx * xz
    yz = zx * xy - zy * xx
    m = np.eye(4, dtype="float32")
    m[0, 0], m[0, 1], m[0, 2] = xx, xy, xz
    m[1, 0], m[1, 1], m[1, 2] = yx, yy, yz
    m[2, 0], m[2, 1], m[2, 2] = zx, zy, zz
    m[0, 3] = -(xx * ex + xy * ey + xz * ez)
    m[1, 3] = -(yx * ex + yy * ey + yz * ez)
    m[2, 3] = -(zx * ex + zy * ey + zz * ez)
    return m


def _model_matrix(pos, rot, scale):
    """Модельная матрица: translate * Rz * Ry * Rx * scale (углы в градусах)."""
    rx, ry, rz = (math.radians(a) for a in rot)
    cx, sx_ = math.cos(rx), math.sin(rx)
    cy, sy_ = math.cos(ry), math.sin(ry)
    cz, sz_ = math.cos(rz), math.sin(rz)
    r00 = cz * cy
    r01 = cz * sy_ * sx_ - sz_ * cx
    r02 = cz * sy_ * cx + sz_ * sx_
    r10 = sz_ * cy
    r11 = sz_ * sy_ * sx_ + cz * cx
    r12 = sz_ * sy_ * cx - cz * sx_
    r20 = -sy_
    r21 = cy * sx_
    r22 = cy * cx
    sx, sy, sz = scale
    m = np.eye(4, dtype="float32")
    m[0, 0], m[0, 1], m[0, 2] = r00 * sx, r01 * sy, r02 * sz
    m[1, 0], m[1, 1], m[1, 2] = r10 * sx, r11 * sy, r12 * sz
    m[2, 0], m[2, 1], m[2, 2] = r20 * sx, r21 * sy, r22 * sz
    m[0, 3], m[1, 3], m[2, 3] = pos
    return m


# ===========================================================================
# Геометрия примитивов
# ===========================================================================

def _make_mesh(positions, normals, indices, uvs=None):
    """Собирает mesh (плоские numpy-массивы) из описания вершин/граней.

    uvs — опциональные UV-координаты по индексу вершины; без них UV нулевые.
    """
    if uvs is None:
        uvs = [(0.0, 0.0)] * len(positions)
    verts = np.zeros((len(indices) * 3, 8), dtype="float32")
    for i, (a, b, c) in enumerate(indices):
        for j, k in enumerate((a, b, c)):
            verts[i * 3 + j, 0:3] = positions[k]
            verts[i * 3 + j, 3:6] = normals[k]
            verts[i * 3 + j, 6:8] = uvs[k]
    return {"vertex": verts[:, 0:3].copy(), "normal": verts[:, 3:6].copy(),
            "uv": verts[:, 6:8].copy()}


def _mesh_box():
    pos, nrm, idx, uv = [], [], [], []
    quad_uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    faces = [
        ((0, 0, 1), [(-.5, -.5, .5), (.5, -.5, .5), (.5, .5, .5), (-.5, .5, .5)]),
        ((0, 0, -1), [(.5, -.5, -.5), (-.5, -.5, -.5), (-.5, .5, -.5), (.5, .5, -.5)]),
        ((1, 0, 0), [(.5, -.5, .5), (.5, -.5, -.5), (.5, .5, -.5), (.5, .5, .5)]),
        ((-1, 0, 0), [(-.5, -.5, -.5), (-.5, -.5, .5), (-.5, .5, .5), (-.5, .5, -.5)]),
        ((0, 1, 0), [(-.5, .5, .5), (.5, .5, .5), (.5, .5, -.5), (-.5, .5, -.5)]),
        ((0, -1, 0), [(-.5, -.5, -.5), (.5, -.5, -.5), (.5, -.5, .5), (-.5, -.5, .5)]),
    ]
    for n, quad in faces:
        base = len(pos)
        pos.extend(quad)
        nrm.extend([n] * 4)
        uv.extend(quad_uv)
        idx.append((base, base + 1, base + 2))
        idx.append((base, base + 2, base + 3))
    return _make_mesh(pos, nrm, idx, uv)


def _mesh_plane(size=1.0):
    h = size * 0.5
    pos = [(-h, 0, -h), (-h, 0, h), (h, 0, h), (h, 0, -h)]
    n = (0.0, 1.0, 0.0)
    uv = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]
    return _make_mesh(pos, [n] * 4, [(0, 1, 2), (0, 2, 3)], uv)


def _mesh_sphere(radius=0.5, stacks=12, sectors=16):
    pos, nrm, idx, uv = [], [], [], []
    for i in range(stacks + 1):
        phi = math.pi * i / stacks
        for j in range(sectors + 1):
            theta = 2.0 * math.pi * j / sectors
            x = math.sin(phi) * math.cos(theta)
            y = math.cos(phi)
            z = math.sin(phi) * math.sin(theta)
            pos.append((x * radius, y * radius, z * radius))
            nrm.append((x, y, z))
            uv.append((j / sectors, 1.0 - i / stacks))
    stride = sectors + 1
    for i in range(stacks):
        for j in range(sectors):
            a = i * stride + j
            b = a + stride
            idx.append((a, b, a + 1))
            idx.append((a + 1, b, b + 1))
    return _make_mesh(pos, nrm, idx, uv)


def _mesh_cylinder(radius=0.5, height=1.0, sectors=16):
    pos, nrm, idx, uv = [], [], [], []
    hy = height * 0.5
    for j in range(sectors):
        t0 = 2.0 * math.pi * j / sectors
        t1 = 2.0 * math.pi * (j + 1) / sectors
        base = len(pos)
        pos.extend([(math.cos(t0) * radius, -hy, math.sin(t0) * radius),
                    (math.cos(t1) * radius, -hy, math.sin(t1) * radius),
                    (math.cos(t1) * radius, hy, math.sin(t1) * radius),
                    (math.cos(t0) * radius, hy, math.sin(t0) * radius)])
        nrm.extend([(math.cos(t0), 0, math.sin(t0)), (math.cos(t1), 0, math.sin(t1)),
                    (math.cos(t1), 0, math.sin(t1)), (math.cos(t0), 0, math.sin(t0))])
        uv.extend([(j / sectors, 0.0), ((j + 1) / sectors, 0.0),
                   ((j + 1) / sectors, 1.0), (j / sectors, 1.0)])
        idx.append((base, base + 1, base + 2))
        idx.append((base, base + 2, base + 3))
    return _make_mesh(pos, nrm, idx, uv)


def _mesh_cone(radius=0.5, height=1.0, sectors=16):
    pos, nrm, idx, uv = [], [], [], []
    hy = height * 0.5
    for j in range(sectors):
        t0 = 2.0 * math.pi * j / sectors
        t1 = 2.0 * math.pi * (j + 1) / sectors
        tm = (t0 + t1) * 0.5
        base = len(pos)
        pos.extend([(math.cos(t0) * radius, -hy, math.sin(t0) * radius),
                    (math.cos(t1) * radius, -hy, math.sin(t1) * radius),
                    (0.0, hy, 0.0)])
        nx, nz = math.cos(tm), math.sin(tm)
        nl = math.sqrt(nx * nx + nz * nz + (height * 0.5) ** 2) or 1.0
        nrm.extend([(nx / nl, (height * 0.5) / nl, nz / nl)] * 3)
        uv.extend([(j / sectors, 0.0), ((j + 1) / sectors, 0.0),
                   ((j + 0.5) / sectors, 1.0)])
        idx.append((base, base + 1, base + 2))
    return _make_mesh(pos, nrm, idx, uv)


PRIMITIVE_BUILDERS = {
    "box": _mesh_box,
    "cube": _mesh_box,
    "plane": _mesh_plane,
    "sphere": _mesh_sphere,
    "cylinder": _mesh_cylinder,
    "cone": _mesh_cone,
}


def mesh_from_json(data):
    """Mesh из JSON: {'positions': [[x,y,z]...], 'indices': [[a,b,c]...],
    'uvs': [[u,v]...] (опционально)}.

    Назначение: ra.mesh_from_json(ra.assets.read_json('models/tree.json')).
    """
    positions = [tuple(map(float, p)) for p in data.get("positions", [])]
    indices = [tuple(map(int, i)) for i in data.get("indices", [])]
    if not positions or not indices:
        raise ValueError("mesh: пустые positions/indices")
    uvs = [tuple(map(float, t)) for t in data.get("uvs", [])]
    if len(uvs) != len(positions):
        uvs = [(0.0, 0.0)] * len(positions)
    normals = [[0.0, 0.0, 0.0] for _ in positions]
    for (a, b, c) in indices:
        p0, p1, p2 = positions[a], positions[b], positions[c]
        u = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        v = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        n = (u[1] * v[2] - u[2] * v[1],
             u[2] * v[0] - u[0] * v[2],
             u[0] * v[1] - u[1] * v[0])
        for k in (a, b, c):
            normals[k][0] += n[0]
            normals[k][1] += n[1]
            normals[k][2] += n[2]
    fixed = []
    for n in normals:
        ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        fixed.append((n[0] / ln, n[1] / ln, n[2] / ln))
    return _make_mesh(positions, fixed, indices, uvs)


# ===========================================================================
# API модов (определён здесь; RAcm от RAcmSDK НЕ зависит)
# ===========================================================================

class ModInfo:
    """Информация о моде из conf.json."""

    def __init__(self, data, fallback_name="Unknown"):
        data = data if isinstance(data, dict) else {}
        self.raw = dict(data)
        self.name = str(data.get("name") or fallback_name)
        self.version = str(data.get("version", "0.0.0"))
        self.title = str(data.get("title", self.name))
        self.description = str(data.get("description", ""))
        self.author = str(data.get("author", "unknown"))
        links = data.get("links", [])
        if isinstance(links, str):
            links = [links]
        self.links = [str(x) for x in links]
        deps = data.get("dependencies", [])
        if isinstance(deps, str):
            deps = [deps]
        self.dependencies = [str(x) for x in deps]
        self.entry = str(data.get("entry", "main.py"))

    def __repr__(self):
        return "<ModInfo %s v%s>" % (self.name, self.version)


class ModAssets:
    """Чтение файлов из папки Assets внутри .ram-архива мода."""

    def __init__(self, archive, folder="Assets"):
        self._archive = archive
        self._folder = folder.strip("/") + "/"

    def _full(self, name):
        return self._folder + str(name).replace("\\", "/").lstrip("/")

    def exists(self, name):
        return self._full(name) in (self._archive.namelist() if self._archive else [])

    def read(self, name):
        if self._archive is None:
            raise IOError("Assets недоступны")
        return self._archive.read(self._full(name))

    def read_text(self, name, encoding="utf-8"):
        return self.read(name).decode(encoding)

    def read_json(self, name):
        return json.loads(self.read_text(name))

    def list(self):
        if self._archive is None:
            return []
        return [n[len(self._folder):] for n in self._archive.namelist()
                if n.startswith(self._folder) and not n.endswith("/")]


class ModHandle:
    """Публичный интерфейс чужого мода: info, api, assets."""

    def __init__(self, info, api, assets):
        self.info = info
        self.api = api if isinstance(api, dict) else {}
        self.assets = assets

    @property
    def name(self):
        return self.info.name

    @property
    def version(self):
        return self.info.version

    def call(self, func_name, *args, **kwargs):
        """Вызвать функцию из api другого мода. None, если её нет."""
        func = self.api.get(func_name)
        return func(*args, **kwargs) if callable(func) else None

    def __repr__(self):
        return "<ModHandle %s v%s>" % (self.info.name, self.info.version)


class Mod:
    """Базовый класс модуля мода. Переопределяйте нужные хуки."""

    def __init__(self, ctx):
        self.ctx = ctx

    def on_load(self):
        """Один раз после загрузки мода."""

    def on_update(self, dt):
        """Каждый кадр. dt — секунды между кадрами."""

    def on_event(self, event, data):
        """Любое событие в игре (включая чужие)."""

    def on_unload(self):
        """При остановке игры / выгрузке мода."""


class Camera:
    """Камера от первого лица (ra.camera)."""

    def __init__(self):
        self.position = Vec3(0.0, 1.7, 6.0)
        self.yaw = 0.0        # градусы вокруг Y
        self.pitch = 0.0      # градусы вверх/вниз
        self.fov = 70.0
        self.move_speed = 5.0

    @property
    def direction(self):
        cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        return Vec3(-sy * cp, sp, -cy * cp)

    def look_at(self, target):
        tx, ty, tz = (target.as_tuple() if isinstance(target, Vec3)
                      else tuple(target))
        dx = tx - self.position.x
        dy = ty - self.position.y
        dz = tz - self.position.z
        ln = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        self.pitch = math.degrees(math.asin(max(-1.0, min(1.0, dy / ln))))
        self.yaw = math.degrees(math.atan2(-dx, -dz))


class ModContext:
    """Игровой API мода. Один экземпляр на мод, доступен в main.py как `ra`."""

    def __init__(self, engine, info, assets):
        self._engine = engine
        self.info = info
        self.assets = assets
        self.api = {}                     # публичный API: виден другим модам
        self.scene = engine.scene()       # ra.scene.add(...) / entities() / ...
        self.camera = engine.camera       # ra.camera.position / yaw / pitch
        self.input = engine.input_state   # ra.input.key(...) / mouse_dx() / ...
        self.time = engine.time_api       # ra.time.now() / frame / elapsed / dt
        self.ui = engine.ui               # ra.ui.text(...) / rect(...) / size()
        self.audio = engine.audio         # ra.audio.play('TXPACK:sounds/x.wav')

    # -- лог -----------------------------------------------------------------

    def log(self, *args):
        self._engine.log(self.info.name, *args)

    # -- сущности --------------------------------------------------------------

    def add(self, primitive="box", pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1),
            color=(0.8, 0.8, 0.8), wireframe=False, mesh=None,
            texture=None, uv_scale=(1.0, 1.0)):
        """Создать сущность в сцене. Возвращает Entity (владелец — этот мод).

        texture — путь к файлу в Assets мода (например 'textures/dirt1.png').
        uv_scale — множитель UV для повторения текстуры (для больших плоскостей).
        """
        entity = self._engine.add_entity(primitive=primitive, pos=pos, rot=rot,
                                         scale=scale, color=color,
                                         wireframe=wireframe, mesh=mesh,
                                         owner=self.info.name,
                                         texture=texture, uv_scale=uv_scale)
        return entity

    def remove(self, entity):
        """Удалить сущность из сцены (True, если она была)."""
        return self._engine.remove_entity(entity)

    def entities(self):
        """Все сущности этого мода."""
        return [e for e in self._engine.entities() if e.owner == self.info.name]

    def mesh_from_json(self, data):
        """Mesh из JSON-описания (для параметра mesh= у add)."""
        return mesh_from_json(data)

    # -- взаимодействие между модами ------------------------------------------

    def get_mod(self, name):
        """ModHandle загруженного мода по имени (или None)."""
        return self._engine.get_mod(name)

    def mod_loaded(self, name):
        return self._engine.get_mod(name) is not None

    def mods(self):
        """Список ModHandle всех загруженных модов."""
        return self._engine.list_mods()

    # -- события ---------------------------------------------------------------

    def on(self, event, callback):
        """Подписаться на событие. Снимается автоматически при выгрузке."""
        self._engine.on(event, callback)
        self._engine.track(self.info.name, "sub", (event, callback))
        return callback

    def off(self, event, callback):
        self._engine.off(event, callback)

    def emit(self, event, data=None):
        """Отправить событие всем подписчикам и модам."""
        self._engine.emit(event, data, sender=self.info.name)

    # -- хранилище мода ----------------------------------------------------------

    def data_path(self, filename=""):
        """Путь к личной папке данных мода data/<ИмяМода>/."""
        path = os.path.join(self._engine.data_dir, self.info.name)
        os.makedirs(path, exist_ok=True)
        return os.path.join(path, filename) if filename else path

    def save_json(self, obj, filename="state.json"):
        with open(self.data_path(filename), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)

    def load_json(self, filename="state.json", default=None):
        try:
            with open(self.data_path(filename), "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    # -- ввод/вывод ----------------------------------------------------------------

    def hud(self, text):
        """Строка в HUD окна (префиксывается именем мода)."""
        self._engine.hud_add(self.info.name, text)

    def quit(self):
        """Запросить остановку игры (закрыть окно)."""
        self._engine.request_quit()

    def keybind(self, key, callback):
        """Клавиша -> колбэк. key: 'w', 'f', ... или pygame.K_..."""
        key = _key_code(key)
        self._engine.binds.append((key, callback, self.info.name))
        return key


# ===========================================================================
# Вспомогательные обёртки для ra.time / ra.input
# ===========================================================================

class _TimeApi:
    """ra.time — доступ ко времени."""

    def __init__(self, engine):
        self._engine = engine

    def now(self):
        return time.time()

    @property
    def frame(self):
        return self._engine.frame

    @property
    def elapsed(self):
        return self._engine.elapsed

    @property
    def dt(self):
        return self._engine.dt


class _InputApi:
    """ra.input — состояние ввода."""

    def __init__(self, engine):
        self._engine = engine

    def key(self, key):
        """Зажата ли клавиша: 'w' или pygame.K_..."""
        try:
            return bool(pygame.key.get_pressed()[_key_code(key)])
        except (pygame.error, ValueError):
            return False

    def mouse_dx(self):
        """Дельта мыши за кадр (при захваченном курсоре)."""
        return self._engine.mouse_dx

    def mouse_dy(self):
        return self._engine.mouse_dy

    def mouse_wheel(self):
        return self._engine.mouse_wheel

    def mouse_pos(self):
        """Позиция курсора в пикселях окна (когда курсор не захвачен)."""
        return self._engine.mouse_pos

    def mouse_clicked(self, button=1):
        """Был ли клик этой кнопкой в текущем кадре."""
        return button in self._engine.mouse_clicks

    def mouse_down(self, button=1):
        """Зажата ли кнопка мыши сейчас."""
        return button in self._engine.mouse_buttons

    def escape_pressed(self):
        """Нажат ли Esc в текущем кадре (если выход по Esc отключён)."""
        return self._engine.escape_pressed

    def capture(self, captured=True):
        """Захватить/освободить курсор (автозахват для шутера)."""
        self._engine.set_mouse_captured(bool(captured))

    def set_escape_exit(self, enabled=True):
        """Разрешать ли движку закрывать игру по Esc."""
        self._engine.escape_exits = bool(enabled)

    def set_camera_control(self, enabled=True):
        """Управляет ли движок камерой (WASD + мышь)."""
        self._engine.camera_control = bool(enabled)

    def set_auto_capture(self, enabled=True):
        """Захватывать ли курсор по ЛКМ автоматически (мешает меню)."""
        self._engine.auto_capture = bool(enabled)

    @property
    def mouse_captured(self):
        return self._engine.mouse_captured

    def typed(self):
        """Символы, набранные в этом кадре (для полей ввода)."""
        return self._engine.typed_text

    def backspace_pressed(self):
        """Нажат ли Backspace в этом кадре."""
        return self._engine.backspace_pressed


class _AudioApi:
    """ra.audio — звуки из Assets мода (WAV).

    Путь можно указывать с префиксом мода: 'TXPACK:sounds/shot.wav'.
    """

    def __init__(self, engine):
        self._engine = engine

    def available(self):
        """Есть ли звуковое устройство."""
        return self._engine.audio_ready

    def play(self, path, volume=1.0, loops=0):
        """Играть звук. Возвращает Channel или None (если звука нет)."""
        return self._engine.play_sound(path, volume, loops)

    def play_at(self, path, pos, volume=1.0, max_dist=40.0):
        """Звук в точке мира: громкость падает с расстоянием до камеры."""
        return self._engine.play_sound_at(path, pos, volume, max_dist)

    def stop_all(self):
        self._engine.stop_sounds()

    def set_volume(self, volume):
        """Общая громкость (0.0 .. 1.0)."""
        self._engine.master_volume = max(0.0, min(1.0, float(volume)))

    @property
    def volume(self):
        return self._engine.master_volume


class _UiApi:
    """ra.ui — 2D-оверлей поверх 3D-сцены (меню, HUD, прицел)."""
    def __init__(self, engine):
        self._engine = engine

    def size(self):
        """Размер окна (ширина, высота)."""
        return self._engine.viewport_size()

    def text(self, x, y, text, color=(255, 255, 255), size=16, center=False):
        """Нарисовать текст в экранных координатах."""
        self._engine._ui_queue.append(
            ("text", (float(x), float(y), str(text), tuple(color), int(size), bool(center))))

    def rect(self, x, y, w, h, color=(0, 0, 0, 160)):
        """Залить прямоугольник (цвет может иметь альфу)."""
        self._engine._ui_queue.append(
            ("rect", (float(x), float(y), float(w), float(h), tuple(color))))

    def line(self, x1, y1, x2, y2, color=(255, 255, 255), width=1):
        """Линия (для прицела)."""
        self._engine._ui_queue.append(
            ("line", (float(x1), float(y1), float(x2), float(y2), tuple(color), int(width))))

    def hide_default(self, hidden=True):
        """Скрыть стандартную шапку движка (FPS, подсказки)."""
        self._engine.hide_default_hud = bool(hidden)


# ===========================================================================
# Сущность сцены и загруженный мод
# ===========================================================================

class Entity:
    """Объект 3D-сцены, добавленный модом."""

    __slots__ = ("primitive", "mesh", "pos", "rot", "scale", "color",
                 "wireframe", "visible", "owner", "data", "remove",
                 "texture", "uv_scale")

    def __init__(self, primitive="box", pos=(0, 0, 0), rot=(0, 0, 0),
                 scale=(1, 1, 1), color=(0.8, 0.8, 0.8), wireframe=False,
                 mesh=None, owner=None, texture=None, uv_scale=(1.0, 1.0)):
        self.primitive = str(primitive)
        self.mesh = mesh                      # None -> примитив из PRIMITIVE_BUILDERS
        self.pos = Vec3(*pos)
        self.rot = Vec3(*rot)                 # углы Эйлера, градусы
        self.scale = Vec3(*scale)
        self.color = tuple(float(c) for c in color)
        self.wireframe = bool(wireframe)
        self.visible = True
        self.owner = owner
        self.data = {}                        # свободный словарь для мода
        self.remove = False                   # True -> объект удалится на след. кадре
        # Текстура: путь к файлу в Assets мода-владельца (например 'textures/dirt1.png')
        self.texture = texture
        # Во сколько раз повторять UV (для больших плоскостей)
        if isinstance(uv_scale, (int, float)):
            uv_scale = (float(uv_scale), float(uv_scale))
        self.uv_scale = (float(uv_scale[0]), float(uv_scale[1]))

    def as_dict(self):
        return {
            "primitive": self.primitive,
            "pos": self.pos.as_tuple(), "rot": self.rot.as_tuple(),
            "scale": self.scale.as_tuple(), "color": self.color,
            "wireframe": self.wireframe, "visible": self.visible,
            "owner": self.owner, "texture": self.texture,
        }

    def __repr__(self):
        return "<Entity %s @%s owner=%s>" % (self.primitive, self.pos, self.owner)


class LoadedMod:
    """Внутреннее представление мода в движке."""

    def __init__(self, path, info, context, handle, instance):
        self.path = path
        self.info = info
        self.context = context
        self.handle = handle
        self.instance = instance      # экземпляр Mod либо None (скрипт-мод)
        self.enabled = True
        self.update_errors = 0


# ===========================================================================
# Шейдеры
# ===========================================================================

VERT_SRC = """
#version 330
in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_uv_scale;
out vec3 v_normal;
out vec3 v_world;
out vec2 v_uv;
void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world = world.xyz;
    v_normal = mat3(u_model) * in_normal;
    v_uv = in_uv * u_uv_scale;
    gl_Position = u_proj * u_view * world;
}
"""

FRAG_SRC = """
#version 330
in vec3 v_normal;
in vec3 v_world;
in vec2 v_uv;
uniform vec3 u_color;
uniform vec3 u_light;
uniform sampler2D u_tex;
uniform int u_use_tex;
out vec4 frag;
void main() {
    vec3 n = normalize(v_normal);
    float diff = max(dot(n, normalize(u_light)), 0.0);
    vec3 base = u_color;
    if (u_use_tex == 1) {
        vec3 tex = texture(u_tex, v_uv).rgb;
        base = tex * u_color;
    } else {
        // шахматная сетка по горизонтальным поверхностям — только без текстуры
        float grid = 0.0;
        if (abs(n.y) > 0.9) {
            ivec2 c = ivec2(floor(v_world.xz));
            grid = ((c.x + c.y) & 1) == 0 ? 0.05 : 0.0;
        }
        base = u_color + vec3(grid);
    }
    frag = vec4(base * (0.35 + 0.65 * diff), 1.0);
}
"""


# ===========================================================================
# Движок
# ===========================================================================

class Engine:
    """GUI 3D-движок RAcm: окно, OpenGL-рендер, камера, шина событий, моды."""

    def __init__(self, root=None, mods_dir=None, fps=DEFAULT_FPS,
                 headless=False, size=(1280, 720)):
        self.root = os.path.dirname(os.path.abspath(__file__)) if root is None else root
        self.mods_dir = mods_dir or os.path.join(self.root, "mods")
        self.data_dir = os.path.join(self.root, "data")
        os.makedirs(self.mods_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

        self.size = size
        self.fps = fps
        self.headless = headless
        self.show_hud = True

        self.camera = Camera()
        self._entities = []
        self._listeners = {}
        self._hud = OrderedDict()
        self.binds = []                       # (key, callback, mod_name)
        self._tracked = {}                    # mod_name -> [("sub", (ev, cb)), ...]
        self._mods = OrderedDict()            # name -> LoadedMod
        self._archives = []
        self._lock = threading.RLock()
        self._stop = threading.Event()

        self.frame = 0
        self.elapsed = 0.0
        self.dt = 1.0 / max(fps, 1)
        self.fps_now = 0.0

        self.mouse_dx = 0.0
        self.mouse_dy = 0.0
        self.mouse_wheel = 0.0
        self.mouse_captured = False
        self.mouse_pos = (0, 0)
        self.mouse_clicks = set()      # кнопки, нажатые в этом кадре
        self.mouse_buttons = set()     # зажатые кнопки
        self.escape_pressed = False    # Esc нажат в этом кадре
        self.escape_exits = True       # Esc закрывает игру (мод может отключить)
        self.camera_control = True     # движок управляет камерой WASD/мышью
        self.auto_capture = True       # ЛКМ захватывает курсор автоматически

        self._ui_queue = []            # 2D-элементы, собранные модами за кадр
        self.hide_default_hud = False  # мод скрывает стандартную шапку
        self._font_cache = {}

        self.typed_text = ""           # символы, набранные в этом кадре
        self.backspace_pressed = False

        self.audio_ready = False       # удалось ли инициализировать микшер
        self.master_volume = 1.0
        self._sounds = {}              # (owner, path) -> pygame.mixer.Sound | None

        self.input_state = _InputApi(self)
        self.time_api = _TimeApi(self)
        self.ui = _UiApi(self)
        self.audio = _AudioApi(self)

        self._gl_ready = False
        self._gpu_meshes = {}
        self._gpu_textures = {}
        self._prog = None
        self._loc = {}
        self._clock = None
        self._hud_tex = None

    # -- лог, HUD, трекинг ----------------------------------------------------------

    def log(self, source, *args):
        print("[%s] %s" % (source, " ".join(str(a) for a in args)))

    def hud_add(self, mod_name, text):
        self._hud[mod_name] = str(text)

    def hud_clear(self, mod_name):
        self._hud.pop(mod_name, None)

    def request_quit(self):
        """Остановить главный цикл игры."""
        self._stop.set()

    # -- звук ---------------------------------------------------------------------

    def _init_audio(self):
        """Инициализация микшера (не критично: без звука игра работает дальше)."""
        try:
            if pygame.mixer.get_init():
                pygame.mixer.quit()
            pygame.mixer.pre_init(22050, -16, 1, 512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(32)
            self.audio_ready = True
        except Exception as exc:
            self.audio_ready = False
            self.log("AUDIO", "звук недоступен: %s" % exc)

    def _resolve_asset(self, path, default_owner):
        """'Мод:путь' или 'путь' → (имя_мода, путь_в_Assets) или (None, None)."""
        path = str(path).replace("\\", "/").lstrip("/")
        owner = default_owner
        if ":" in path and "/" not in path.split(":")[0]:
            name, _, rel = path.partition(":")
            if name and rel:
                owner, path = name, rel
        return owner, path

    def _sound_for(self, path, owner=None):
        """pygame.mixer.Sound по пути из Assets (с кэшем). None, если недоступен."""
        if not self.audio_ready:
            return None
        owner, rel = self._resolve_asset(path, owner)
        key = (owner, rel)
        if key in self._sounds:
            return self._sounds[key]
        sound = None
        try:
            raw = None
            loaded = self._mods.get(owner)
            if loaded is not None:
                try:
                    raw = loaded.handle.assets.read(rel)
                except Exception:
                    raw = None
            if raw is None:
                for other in self._mods.values():
                    if other.handle.name == owner:
                        continue
                    try:
                        raw = other.handle.assets.read(rel)
                        break
                    except Exception:
                        continue
            if raw is None:
                raise IOError("файл '%s' не найден у мода '%s'" % (rel, owner))
            sound = pygame.mixer.Sound(io.BytesIO(raw))
        except Exception as exc:
            self.log("AUDIO", "не удалось загрузить '%s': %s" % (path, exc))
        self._sounds[key] = sound
        return sound

    def play_sound(self, path, volume=1.0, loops=0, owner=None):
        sound = self._sound_for(path, owner)
        if sound is None:
            return None
        try:
            channel = sound.play(loops=int(loops))
            if channel is not None:
                channel.set_volume(max(0.0, min(1.0, float(volume))) * self.master_volume)
            return channel
        except Exception:
            return None

    def play_sound_at(self, path, pos, volume=1.0, max_dist=40.0, owner=None):
        """Звук в мировой точке: громкость падает с расстоянием до камеры."""
        try:
            cam = self.camera.position
            dx = cam.x - pos[0]
            dy = cam.y - pos[1]
            dz = cam.z - pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        except (TypeError, IndexError, ValueError):
            dist = 0.0
        max_dist = max(1.0, float(max_dist))
        if dist >= max_dist:
            return None
        falloff = 1.0 - (dist / max_dist)
        return self.play_sound(path, volume * falloff * falloff, 0, owner)

    def stop_sounds(self):
        if self.audio_ready:
            try:
                pygame.mixer.stop()
            except Exception:
                pass

    def track(self, mod_name, kind, payload):
        """Учёт подписок мода, чтобы снять их при выгрузке."""
        if kind == "sub":
            self._tracked.setdefault(mod_name, []).append(payload)

    def untrack_sub(self, mod_name, sub):
        subs = self._tracked.get(mod_name, [])
        if sub in subs:
            subs.remove(sub)

    # -- шина событий ---------------------------------------------------------

    def on(self, event, callback):
        with self._lock:
            self._listeners.setdefault(str(event), []).append(callback)

    def off(self, event, callback):
        with self._lock:
            listeners = self._listeners.get(str(event))
            if listeners and callback in listeners:
                listeners.remove(callback)

    def emit(self, event, data=None, sender=None):
        event = str(event)
        with self._lock:
            listeners = list(self._listeners.get(event, ()))
            mods = [m for m in self._mods.values() if m.enabled]
        for callback in listeners:
            try:
                callback(data)
            except Exception:
                self.log("EVENT", "ошибка в обработчике '%s':\n%s"
                         % (event, traceback.format_exc()))
        for mod in mods:
            if mod.instance is not None:
                try:
                    mod.instance.on_event(event, data)
                except Exception:
                    self.log(mod.info.name, "ошибка в on_event:\n%s" % traceback.format_exc())

    # -- сцена --------------------------------------------------------------------

    def scene(self):
        """Возвращает сам движок как интерфейс сцены (add_entity/entities/...)."""
        return self

    def add_entity(self, primitive="box", pos=(0, 0, 0), rot=(0, 0, 0),
                   scale=(1, 1, 1), color=(0.8, 0.8, 0.8), wireframe=False,
                   mesh=None, owner=None, texture=None, uv_scale=(1.0, 1.0),
                   **_ignored):
        entity = Entity(primitive, pos, rot, scale, color, wireframe, mesh,
                        owner, texture, uv_scale)
        with self._lock:
            self._entities.append(entity)
        return entity

    def remove_entity(self, entity):
        with self._lock:
            if entity in self._entities:
                self._entities.remove(entity)
                return True
        return False

    def entities(self):
        with self._lock:
            return list(self._entities)

    # -- реестр модов -----------------------------------------------------------

    def get_mod(self, name):
        with self._lock:
            loaded = self._mods.get(str(name))
            return loaded.handle if loaded else None

    def list_mods(self):
        with self._lock:
            return [m.handle for m in self._mods.values()]

    # -- загрузка модов -----------------------------------------------------------

    def load_mods(self):
        files = sorted(f for f in os.listdir(self.mods_dir)
                       if f.lower().endswith(".ram"))
        if not files:
            self.log("ENGINE", "папка %s пуста — игра без контента" % self.mods_dir)
            return
        candidates = OrderedDict()
        for fname in files:
            path = os.path.join(self.mods_dir, fname)
            try:
                archive = zipfile.ZipFile(path)
                info = ModInfo(json.loads(archive.read("conf.json").decode("utf-8")),
                               fallback_name=os.path.splitext(fname)[0])
                if info.name in candidates:
                    raise ValueError("мод с именем '%s' уже найден" % info.name)
                candidates[info.name] = (path, info, archive)
            except Exception as exc:
                self.log("ENGINE", "не удалось прочитать %s: %s" % (fname, exc))
        for name in self._topo_sort(candidates):
            path, info, archive = candidates[name]
            try:
                self._load_one(path, info, archive)
            except Exception as exc:
                self.log("ENGINE", "ошибка загрузки '%s': %s" % (name, exc))
                self.log("ENGINE", traceback.format_exc())

    def _topo_sort(self, candidates):
        """Порядок загрузки: сначала зависимости. Циклы и пропуски — в лог."""
        order, state = [], {}

        def visit(name, stack):
            if state.get(name) == "done":
                return
            if name in stack:
                self.log("ENGINE", "циклическая зависимость: %s, пропуск"
                         % " -> ".join(stack[stack.index(name):] + [name]))
                return
            for dep in candidates[name][1].dependencies:
                if dep not in candidates:
                    self.log("ENGINE", "'%s' зависит от '%s' (не найден) — пропуск"
                             % (name, dep))
                    candidates[name] = None
                    return
                visit(dep, stack + [name])
            if candidates.get(name) is None:
                return
            state[name] = "done"
            order.append(name)

        for name in list(candidates):
            visit(name, [])
        return [n for n in order if candidates.get(n) is not None]

    def _load_one(self, path, info, archive):
        assets = ModAssets(archive)
        context = ModContext(self, info, assets)
        handle = ModHandle(info, context.api, assets)

        loaded = LoadedMod(path, info, context, handle, None)
        with self._lock:
            self._mods[info.name] = loaded
        self._archives.append(archive)

        try:
            source = archive.read(info.entry.replace("\\", "/"))
        except KeyError:
            raise ValueError("в архиве нет входного файла %s" % info.entry)

        namespace = {
            "__name__": "ra_mod_%s" % info.name,
            "__file__": "%s!%s" % (os.path.basename(path), info.entry),
            # SDK-обвязка для мода:
            "ra": context,
            "Mod": Mod,
            "Entity": Entity,
            "Vec3": Vec3,
            "ModContext": ModContext,
            "ModInfo": ModInfo,
            "ModHandle": ModHandle,
        }
        try:
            import RAcmSDK
            namespace["sdk"] = RAcmSDK
        except ImportError:
            namespace["sdk"] = None

        code = compile(source, namespace["__file__"], "exec")
        exec(code, namespace)

        # 1) init(ctx)  2) подкласс Mod  3) скрипт-мод (просто заполнил ra.api)
        instance = None
        if callable(namespace.get("init")):
            namespace["init"](context)
        for value in namespace.values():
            if (isinstance(value, type) and issubclass(value, Mod)
                    and value is not Mod
                    and getattr(value, "__module__", None) == namespace["__name__"]):
                instance = value(context)
                break

        loaded.instance = instance
        if instance is not None:
            try:
                instance.on_load()
            except Exception:
                loaded.instance = None
                loaded.enabled = False
                self._cleanup_mod(loaded)
                raise
        self.log("ENGINE", "загружен мод '%s' v%s (автор: %s)"
                 % (info.name, info.version, info.author))

    def _cleanup_mod(self, loaded):
        """Снять подписки, бинды, HUD и сущности мода."""
        for event, callback in self._tracked.pop(loaded.info.name, []):
            self.off(event, callback)
        self.binds = [b for b in self.binds if b[2] != loaded.info.name]
        self._hud.pop(loaded.info.name, None)
        with self._lock:
            self._entities = [e for e in self._entities
                              if e.owner != loaded.info.name]

    # -- GUI / OpenGL ---------------------------------------------------------------

    def _init_gui(self):
        pygame.init()
        self._init_audio()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK,
                                        pygame.GL_CONTEXT_PROFILE_COMPATIBILITY)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        try:
            pygame.display.set_mode(self.size, DOUBLEBUF | OPENGL | RESIZABLE)
        except pygame.error as exc:
            sys.exit("RAcm: не удалось создать OpenGL-окно: %s\n"
                     " (нужен рабочий дисплей; для теста без окна используйте --no-window)"
                     % exc)
        pygame.display.set_caption("%s v%s" % (GAME_TITLE, GAME_VERSION))
        self._clock = pygame.time.Clock()
        try:
            self._init_gl()
            self._gl_ready = True
        except Exception as exc:
            self.log("ENGINE", "OpenGL 3.3 недоступен (%s), рендер отключён" % exc)
            self._gl_ready = False

    @staticmethod
    def _compile_shader(kind, src):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, src)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS, GL.GL_TRUE):
            log = GL.glGetShaderInfoLog(shader)
            if isinstance(log, bytes):
                log = log.decode("utf-8", "replace")
            raise GLError("shader compile error: " + log)
        return shader

    def _init_gl(self):
        vs = self._compile_shader(GL.GL_VERTEX_SHADER, VERT_SRC)
        fs = self._compile_shader(GL.GL_FRAGMENT_SHADER, FRAG_SRC)
        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, vs)
        GL.glAttachShader(prog, fs)
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS, GL.GL_TRUE):
            log = GL.glGetProgramInfoLog(prog)
            if isinstance(log, bytes):
                log = log.decode("utf-8", "replace")
            raise GLError("program link error: " + log)
        self._prog = prog
        for name in ("u_model", "u_view", "u_proj", "u_color", "u_light",
                     "u_tex", "u_use_tex", "u_uv_scale"):
            self._loc[name] = GL.glGetUniformLocation(prog, name)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)

    def _mesh_key(self, entity):
        if entity.mesh is not None:
            return ("custom", id(entity.mesh))
        return ("prim", entity.primitive.lower())

    def _mesh_for(self, entity):
        """Возвращает (vao, количество вершин), загружая mesh в GPU при необходимости."""
        key = self._mesh_key(entity)
        if key not in self._gpu_meshes:
            mesh = entity.mesh
            if mesh is None:
                builder = PRIMITIVE_BUILDERS.get(entity.primitive.lower())
                if builder is None:
                    self.log("RENDER", "неизвестный примитив '%s', использую box"
                             % entity.primitive)
                    builder = _mesh_box
                mesh = builder()
            vao = GL.glGenVertexArrays(1)
            GL.glBindVertexArray(vao)
            data = np.concatenate([mesh["vertex"], mesh["normal"], mesh["uv"]], axis=1)
            vbo = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data, GL.GL_STATIC_DRAW)
            stride = 32  # 3 pos + 3 normal + 2 uv = 8 float
            pos_loc = GL.glGetAttribLocation(self._prog, "in_pos")
            nrm_loc = GL.glGetAttribLocation(self._prog, "in_normal")
            uv_loc = GL.glGetAttribLocation(self._prog, "in_uv")
            GL.glVertexAttribPointer(pos_loc, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
            GL.glEnableVertexAttribArray(pos_loc)
            GL.glVertexAttribPointer(nrm_loc, 3, GL.GL_FLOAT, GL.GL_FALSE, stride,
                                     ctypes.c_void_p(12))
            GL.glEnableVertexAttribArray(nrm_loc)
            GL.glVertexAttribPointer(uv_loc, 2, GL.GL_FLOAT, GL.GL_FALSE, stride,
                                     ctypes.c_void_p(24))
            GL.glEnableVertexAttribArray(uv_loc)
            GL.glBindVertexArray(0)
            self._gpu_meshes[key] = (vao, len(mesh["vertex"]))
        return self._gpu_meshes[key]

    def _texture_for(self, entity):
        """Возвращает GL-id текстуры сущности (или None), загружая её при необходимости.

        Путь может быть вида 'Мод:путь/файл.png' — тогда текстура берётся из
        архива указанного мода. Если путь найден у владельца, а его нет —
        ищем такой же путь в остальных модах (текстуры можно переиспользовать).
        """
        if not entity.texture:
            return None
        path = str(entity.texture)
        owner = entity.owner
        if ":" in path and "\\" not in path and not path[1:2] == ":":
            name, _, rel = path.partition(":")
            if name and rel:
                owner, path = name, rel
        key = (owner, path)
        if key in self._gpu_textures:
            return self._gpu_textures[key]
        tex_id = None
        try:
            raw = None
            loaded = self._mods.get(owner)
            if loaded is not None:
                try:
                    raw = loaded.handle.assets.read(path)
                except Exception:
                    raw = None
            if raw is None:
                for other in self._mods.values():
                    if other.handle.name == owner:
                        continue
                    try:
                        raw = other.handle.assets.read(path)
                        break
                    except Exception:
                        continue
            if raw is None:
                raise IOError("файл '%s' не найден у мода '%s' и у остальных модов"
                              % (path, owner))
            surf = pygame.image.load(io.BytesIO(raw))
            if pygame.display.get_surface() is not None:
                surf = (surf.convert_alpha() if surf.get_alpha() is not None
                        else surf.convert())
            w, h = surf.get_size()
            data = pygame.image.tostring(surf, "RGBA", True)
            tex_id = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex_id)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0,
                            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER,
                               GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER,
                               GL.GL_NEAREST)
        except Exception as exc:
            self.log("RENDER", "не удалось загрузить текстуру '%s': %s"
                     % (entity.texture, exc))
        self._gpu_textures[key] = tex_id
        return tex_id

    def _render(self):
        GL.glClearColor(0.06, 0.07, 0.09, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self._gl_ready:
            return
        w, h = pygame.display.get_surface().get_size()
        w, h = max(w, 1), max(h, 1)
        GL.glViewport(0, 0, w, h)
        GL.glUseProgram(self._prog)
        proj = _perspective(self.camera.fov, w / h, 0.1, 500.0)
        eye = self.camera.position.as_tuple()
        d = self.camera.direction.as_tuple()
        view = _look_at(eye, (eye[0] + d[0], eye[1] + d[1], eye[2] + d[2]))
        GL.glUniformMatrix4fv(self._loc["u_view"], 1, GL.GL_TRUE, view)
        GL.glUniformMatrix4fv(self._loc["u_proj"], 1, GL.GL_TRUE, proj)
        GL.glUniform3f(self._loc["u_light"], 0.45, 0.85, 0.30)
        GL.glUniform1i(self._loc["u_tex"], 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        for entity in self.entities():
            if not entity.visible:
                continue
            vao, count = self._mesh_for(entity)
            tex = self._texture_for(entity)
            if tex:
                GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                GL.glUniform1i(self._loc["u_use_tex"], 1)
            else:
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
                GL.glUniform1i(self._loc["u_use_tex"], 0)
            GL.glUniform2f(self._loc["u_uv_scale"],
                           entity.uv_scale[0], entity.uv_scale[1])
            GL.glPolygonMode(GL.GL_FRONT_AND_BACK,
                             GL.GL_LINE if entity.wireframe else GL.GL_FILL)
            GL.glUniformMatrix4fv(self._loc["u_model"], 1, GL.GL_TRUE,
                                  _model_matrix(entity.pos.as_tuple(),
                                                entity.rot.as_tuple(),
                                                entity.scale.as_tuple()))
            GL.glUniform3f(self._loc["u_color"], *entity.color)
            GL.glBindVertexArray(vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, count)
        GL.glBindVertexArray(0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glUniform1i(self._loc["u_use_tex"], 0)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)

    def _draw_hud(self):
        """2D HUD поверх GL-сцены (fixed-function оверлей, compatibility-профиль)."""
        if not self._gl_ready:
            return
        w, h = pygame.display.get_surface().get_size()
        w, h = max(w, 1), max(h, 1)
        surface = pygame.Surface((w, h), pygame.SRCALPHA)
        font = self._font(16)
        big = self._font(20, bold=True)
        y = 8

        # стандартная шапка
        if not self.hide_default_hud:
            surface.blit(big.render("%s v%s" % (GAME_TITLE, GAME_VERSION),
                                    True, (235, 235, 235)), (10, y))
            y += 26
            content = len([e for e in self._entities if e.owner != "__engine__"])
            surface.blit(font.render("FPS %.0f | сущностей %d | модов %d"
                                     % (self.fps_now, content, len(self._mods)),
                                     True, (170, 200, 255)), (10, y))
            y += 20
            if self.show_hud:
                for mod_name, text in self._hud.items():
                    surface.blit(font.render("%s: %s" % (mod_name, text),
                                             True, (255, 220, 120)), (10, y))
                    y += 18
                surface.blit(font.render(
                    "WASD — движение, ЛКМ — обзор, Shift — бег, F3 — HUD, Esc — выход",
                    True, (140, 140, 150)), (10, y))

        # очередь UI-элементов от модов
        if self._ui_queue:
            self._draw_ui_queue(surface, font)

        raw = pygame.image.tostring(surface, "RGBA", False)
        if self._hud_tex is None:
            self._hud_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._hud_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0,
                        GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, raw)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)

        # отключаем шейдерную программу и рисуем экранного квада фикс. конвейером
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, w, h, 0, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glBegin(GL.GL_QUADS)
        GL.glTexCoord2f(0, 0); GL.glVertex2f(0, 0)
        GL.glTexCoord2f(1, 0); GL.glVertex2f(w, 0)
        GL.glTexCoord2f(1, 1); GL.glVertex2f(w, h)
        GL.glTexCoord2f(0, 1); GL.glVertex2f(0, h)
        GL.glEnd()
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_TEXTURE_2D)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_ui_queue(self, surface, font):
        """Отрисовать очередь UI-элементов (rect, text, line)."""
        for elem in self._ui_queue:
            if elem[0] == "rect":
                _, (x, y, w, h, color) = elem
                alpha = int(color[3]) if len(color) >= 4 else 255
                r, g, b = int(color[0]), int(color[1]), int(color[2])
                rect = pygame.Surface((int(w), int(h)), pygame.SRCALPHA)
                rect.fill((r, g, b, alpha))
                surface.blit(rect, (int(x), int(y)))
            elif elem[0] == "text":
                _, (x, y, txt, color, size, center) = elem
                f = self._font(size)
                surf = f.render(txt, True, (int(color[0]), int(color[1]), int(color[2])))
                if center:
                    sx = int(x) - surf.get_width() // 2
                    sy = int(y) - surf.get_height() // 2
                else:
                    sx, sy = int(x), int(y)
                surface.blit(surf, (sx, sy))
            elif elem[0] == "line":
                _, (x1, y1, x2, y2, color, width) = elem
                alpha = int(color[3]) if len(color) >= 4 else 255
                r, g, b = int(color[0]), int(color[1]), int(color[2])
                line_surf = pygame.Surface((max(abs(int(x2-x1)), abs(int(y2-y1))),
                                            max(1, int(width)*2)), pygame.SRCALPHA)
                dx = int(x2) - int(x1)
                dy = int(y2) - int(y1)
                lens = max(1, int(math.sqrt(dx*dx + dy*dy)))
                pygame.draw.line(line_surf, (r, g, b, alpha), (0, 0),
                                 (lens, 0), int(width))
                line_surf = pygame.transform.rotate(line_surf,
                                                    math.degrees(math.atan2(-dy, dx)))
                ox = line_surf.get_width() // 2
                oy = line_surf.get_height() // 2
                surface.blit(line_surf, (int(x1) - ox, int(y1) - oy))

    # -- ввод -----------------------------------------------------------------------

    def viewport_size(self):
        """Текущий размер окна (w, h)."""
        if not self.headless:
            try:
                return pygame.display.get_surface().get_size()
            except (AttributeError, pygame.error):
                pass
        return self.size

    def _font(self, size, bold=False):
        """Кэшированный шрифт (создание SysFont каждый кадр — дорого)."""
        key = (int(size), bool(bold))
        if key not in self._font_cache:
            self._font_cache[key] = pygame.font.SysFont(
                "consolas,dejavusansmono,monospace", int(size), bold=bold)
        return self._font_cache[key]

    def set_mouse_captured(self, captured):
        """Захватить/освободить курсор программно (для автозахвата в шутере)."""
        if self.headless:
            self.mouse_captured = bool(captured)
            return
        self.mouse_captured = bool(captured)
        try:
            pygame.event.set_grab(self.mouse_captured)
            pygame.mouse.set_visible(not self.mouse_captured)
        except pygame.error:
            pass

    def _handle_events(self):
        self.mouse_dx = self.mouse_dy = 0.0
        self.mouse_wheel = 0.0
        self.mouse_clicks = set()
        self.escape_pressed = False
        self.typed_text = ""
        self.backspace_pressed = False
        if not self.headless:
            self.mouse_pos = pygame.mouse.get_pos()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self._stop.set()
            elif ev.type == pygame.TEXTINPUT:
                text = str(getattr(ev, "text", "") or "")
                self.typed_text += "".join(c for c in text if c.isprintable())
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_BACKSPACE:
                    self.backspace_pressed = True
                    continue
                if ev.key == pygame.K_ESCAPE:
                    if self.escape_exits:
                        self._stop.set()
                    else:
                        self.escape_pressed = True
                elif ev.key == pygame.K_F3:
                    self.show_hud = not self.show_hud
                else:
                    for key, callback, _owner in list(self.binds):
                        if ev.key == key:
                            try:
                                callback()
                            except Exception:
                                self.log("INPUT", "ошибка бинда:\n%s"
                                         % traceback.format_exc())
                            break
            elif ev.type == pygame.MOUSEBUTTONDOWN:
                self.mouse_buttons.add(ev.button)
                self.mouse_clicks.add(ev.button)
                if ev.button == 1 and self.auto_capture and not self.mouse_captured:
                    self.set_mouse_captured(True)
                elif ev.button in (4, 5):
                    self.mouse_wheel = 1.0 if ev.button == 4 else -1.0
            elif ev.type == pygame.MOUSEMOTION:
                self.mouse_pos = ev.pos
                if self.mouse_captured:
                    self.mouse_dx += ev.rel[0]
                    self.mouse_dy += ev.rel[1]
            elif ev.type == pygame.MOUSEBUTTONUP:
                self.mouse_buttons.discard(ev.button)
            elif ev.type == pygame.VIDEORESIZE:
                self.size = ev.size

    def _update_camera(self, dt):
        if not self.camera_control:
            return
        keys = pygame.key.get_pressed()
        speed = self.camera.move_speed * (2.0 if keys[pygame.K_LSHIFT] else 1.0)
        if self.mouse_captured:
            self.camera.yaw -= self.mouse_dx * 0.15
            self.camera.pitch -= self.mouse_dy * 0.15
            self.camera.pitch = max(-89.0, min(89.0, self.camera.pitch))
        if self.mouse_wheel:
            self.camera.move_speed = max(0.5, min(50.0, self.camera.move_speed
                                                  * (1.15 ** self.mouse_wheel)))
        forward = self.camera.direction
        right = Vec3(-forward.z, 0.0, forward.x).normalized()
        move = Vec3()
        if keys[pygame.K_w] or keys[pygame.K_UP]:
            move = move + forward
        if keys[pygame.K_s] or keys[pygame.K_DOWN]:
            move = move - forward
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            move = move + right
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            move = move - right
        if keys[pygame.K_SPACE]:
            move = move + Vec3(0, 1, 0)
        if keys[pygame.K_LCTRL]:
            move = move + Vec3(0, -1, 0)
        if move.length() > 0:
            self.camera.position = self.camera.position + move.normalized() * (speed * dt)

    # -- главный цикл -----------------------------------------------------------

    def run(self, max_ticks=None):
        print("=" * 64)
        print(" %s v%s — пустая 3D-игра с модификациями (.ram)" % (GAME_TITLE, GAME_VERSION))
        print(" Папка модов: %s" % self.mods_dir)
        print("=" * 64)

        if not self.headless:
            self._init_gui()  # внутри уже вызывает pygame.init()
        else:
            pygame.init()  # для keybind в headless-тестах
            self._init_audio()
        pygame.font.init()

        self.load_mods()
        self.log("ENGINE", "загружено модов: %d" % len(self._mods))

        # фоновая сетка-пол — часть движка (не контент), чтобы пустую сцену было видно
        self.add_entity("plane", pos=(0, 0, 0), scale=(400, 1, 400),
                        color=(0.34, 0.36, 0.40), owner="__engine__")

        self._stop.clear()
        threading.Thread(target=self._console_loop, daemon=True).start()
        self.emit("started")

        tick = 1.0 / max(self.fps, 1)
        last = time.perf_counter()
        fps_timer, fps_count = time.perf_counter(), 0
        try:
            while not self._stop.is_set():
                if not self.headless:
                    self._handle_events()
                    self._update_camera(self.dt)
                now = time.perf_counter()
                self.dt = now - last
                last = now
                self.elapsed += self.dt
                self.frame += 1

                self._ui_queue.clear()
                self._tick_mods(self.dt)

                if not self.headless:
                    self._render()
                    self._draw_hud()
                    pygame.display.flip()
                self._process_removals()

                fps_count += 1
                if time.perf_counter() - fps_timer >= 0.5:
                    self.fps_now = fps_count / (time.perf_counter() - fps_timer)
                    fps_timer, fps_count = time.perf_counter(), 0
                if max_ticks is not None and self.frame >= max_ticks:
                    break
                if not self.headless:
                    self._clock.tick(self.fps)
                else:
                    time.sleep(tick)
        except KeyboardInterrupt:
            print()
            self.log("ENGINE", "остановка по Ctrl+C...")
        finally:
            self._stop.set()
            self._unload_all()
            if not self.headless:
                pygame.quit()
            self.log("ENGINE", "игра остановлена. Пока!")

    def _process_removals(self):
        for entity in self.entities():
            if entity.remove:
                self.remove_entity(entity)

    def _tick_mods(self, dt):
        with self._lock:
            mods = [m for m in self._mods.values() if m.enabled]
        for mod in mods:
            if mod.instance is None:
                continue
            try:
                mod.instance.on_update(dt)
                mod.update_errors = 0
            except Exception:
                mod.update_errors += 1
                self.log(mod.info.name, "ошибка в on_update:\n%s" % traceback.format_exc())
                if mod.update_errors >= MAX_UPDATE_ERRORS:
                    mod.enabled = False
                    self.log("ENGINE", "мод '%s' отключён после %d ошибок подряд"
                             % (mod.info.name, MAX_UPDATE_ERRORS))

    def _unload_all(self):
        self.emit("stopping")
        self.stop_sounds()
        for loaded in list(self._mods.values()):
            if loaded.instance is not None:
                try:
                    loaded.instance.on_unload()
                except Exception:
                    self.log(loaded.info.name,
                             "ошибка в on_unload:\n%s" % traceback.format_exc())
            self._cleanup_mod(loaded)
        for archive in self._archives:
            try:
                archive.close()
            except Exception:
                pass
        self._archives = []

    # -- консоль ------------------------------------------------------------------

    def _console_loop(self):
        while not self._stop.is_set():
            try:
                line = input("").strip()
            except (EOFError, OSError):
                return
            if not line:
                continue
            if line.lower() in ("quit", "exit"):
                self._stop.set()
                return
            self._console_command(line)

    def _console_command(self, line):
        parts = line.split(None, 2)
        cmd = parts[0].lower()
        if cmd == "help":
            print("Команды: mods | info <Мод> | emit <событие> [json] | "
                  "call <Мод> <функция> | quit")
        elif cmd == "mods":
            mods = self.list_mods()
            if not mods:
                print("Модов нет.")
            for h in mods:
                print("  %-20s v%-8s автор: %s" % (h.name, h.version, h.info.author))
        elif cmd == "info" and len(parts) >= 2:
            handle = self.get_mod(parts[1])
            if handle is None:
                print("Мод '%s' не найден." % parts[1])
            else:
                info = handle.info
                print("  Название: %s (%s) v%s" % (info.title, info.name, info.version))
                print("  Описание: %s" % info.description)
                print("  Автор:    %s" % info.author)
                print("  Ссылки:   %s" % (", ".join(info.links) or "—"))
                print("  Зависимости: %s" % (", ".join(info.dependencies) or "—"))
                print("  API:      %s" % (", ".join(sorted(handle.api)) or "—"))
        elif cmd == "emit" and len(parts) >= 2:
            data = None
            if len(parts) >= 3:
                try:
                    data = json.loads(parts[2])
                except ValueError:
                    print("Некорректный JSON-аргумент.")
                    return
            self.emit(parts[1], data)
            print("Событие '%s' отправлено." % parts[1])
        elif cmd == "call" and len(parts) >= 3:
            handle = self.get_mod(parts[1])
            if handle is None:
                print("Мод '%s' не найден." % parts[1])
            else:
                print("Результат:", handle.call(parts[2]))
        else:
            print("Неизвестная команда. Напишите help.")


# ===========================================================================
# Аргументы командной строки и точка входа
# ===========================================================================

def _parse_args(argv):
    fps, mods_dir, ticks, headless = DEFAULT_FPS, None, None, False
    i = 0
    while i < len(argv):
        arg = argv[i]
        try:
            if arg == "--fps" and i + 1 < len(argv):
                fps = max(1, int(argv[i + 1]))
                i += 2
            elif arg == "--mods" and i + 1 < len(argv):
                mods_dir = argv[i + 1]
                i += 2
            elif arg == "--ticks" and i + 1 < len(argv):
                ticks = max(1, int(argv[i + 1]))
                i += 2
            elif arg == "--no-window":
                headless = True
                i += 1
            else:
                i += 1
        except ValueError:
            print("RAcm: некорректное значение для %s, пропускаю" % arg)
            i += 2
    return fps, mods_dir, ticks, headless


def main():
    fps, mods_dir, ticks, headless = _parse_args(sys.argv[1:])
    engine = Engine(mods_dir=mods_dir, fps=fps, headless=headless)
    engine.run(max_ticks=ticks)


if __name__ == "__main__":
    main()
