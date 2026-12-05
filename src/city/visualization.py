"""Interactive, fixed-resolution city viewport and dashboard."""
from collections import deque
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import pygame as pg

from . import isometric as iso
from .simulation import BUILDINGS, ROLES

SIZE = (1920, 1080)
VIEWPORT = pg.Rect(24, 102, 1416, 904)
INK = "#edf3eb"
MUTED = "#9eaeaa"
ACCENT = "#a8d290"
PANEL = "#1b292c"


@lru_cache(maxsize=512)
def tile_sprite(kind, variant, zoom, phase=0):
    if kind in {"land", "river"}:
        source = iso.landscape(variant, water=kind == "river")
    elif kind == "road":
        source = iso.road(variant)
    elif kind == "construction":
        source = iso.construction(phase, variant)
    else:
        source = iso.building(kind, variant)
    return pg.transform.smoothscale(source, tuple(max(1, round(d * zoom)) for d in source.get_size()))


class View:
    def __init__(self, visible=False):
        pg.font.init()
        self.surface = pg.Surface(SIZE)
        self.visible = visible
        self.fullscreen = False
        if visible:
            pg.display.init()
            self.window = pg.display.set_mode((1280, 720), pg.RESIZABLE)
            pg.display.set_caption("Autonomous AI City")
        self.zoom_factor = 1.0
        self.pan = pg.Vector2()
        self.drag = False
        self.last_quarter = -1
        self.last_city = None
        self.last_tiles = {}
        self.recent = ()
        self.history = deque(maxlen=161)
        self.transition_start = perf_counter()
        self.terrain_key = None
        self.terrain = pg.Surface(VIEWPORT.size)
        self.fonts = {
            size: pg.font.SysFont("segoeui", size, bold=size in {25, 31, 44})
            for size in (17, 20, 23, 25, 31, 44)
        }

    @staticmethod
    def window_layout(size):
        scale = min(size[0] / SIZE[0], size[1] / SIZE[1])
        dimensions = tuple(round(length * scale) for length in SIZE)
        return scale, ((size[0] - dimensions[0]) // 2, (size[1] - dimensions[1]) // 2), dimensions

    def control(self, event):
        """Handle camera controls and return whether they changed the viewport."""
        if event.type == pg.KEYDOWN:
            if event.key == pg.K_F11:
                self.fullscreen = not self.fullscreen
                flags = pg.FULLSCREEN if self.fullscreen else pg.RESIZABLE
                self.window = pg.display.set_mode((0, 0) if self.fullscreen else (1280, 720), flags)
            elif event.key == pg.K_HOME:
                self.pan.update(0, 0)
                self.zoom_factor = 1
            elif event.key in (pg.K_LEFT, pg.K_RIGHT, pg.K_UP, pg.K_DOWN):
                movement = {pg.K_LEFT: (54, 0), pg.K_RIGHT: (-54, 0),
                            pg.K_UP: (0, 54), pg.K_DOWN: (0, -54)}
                self.pan += movement[event.key]
            else:
                return False
            return True
        if event.type == pg.VIDEORESIZE:
            self.window = pg.display.get_surface()
            return True
        scale, offset, _ = self.window_layout(self.window.get_size())
        if event.type == pg.MOUSEBUTTONDOWN and event.button in (1, 2):
            self.drag = VIEWPORT.collidepoint((pg.Vector2(event.pos) - offset) / scale)
        if event.type == pg.MOUSEBUTTONUP and event.button in (1, 2):
            self.drag = False
        if event.type == pg.MOUSEMOTION and self.drag:
            self.pan += pg.Vector2(event.rel) / scale
            return True
        if event.type == pg.MOUSEWHEEL:
            point = (pg.Vector2(pg.mouse.get_pos()) - offset) / scale
            if VIEWPORT.collidepoint(point):
                old = self.zoom_factor
                self.zoom_factor = min(2.75, max(.60, old * 1.12 ** event.y))
                center = pg.Vector2(VIEWPORT.center)
                self.pan = point - center - (point - center - self.pan) * (self.zoom_factor / old)
                return True
        return False

    def label(self, value, point, size=20, color=INK, right=False):
        surface = self.fonts[size].render(str(value), True, color)
        x, y = point
        self.surface.blit(surface, (x - surface.get_width() if right else x, y))

    def observe(self, city):
        if self.last_city is not city or self.last_quarter != city.quarter:
            if self.last_city is not city:
                self.history.clear()
                self.last_tiles = city.tiles.copy()
            self.recent = frozenset(city.tiles.keys() - self.last_tiles.keys())
            self.last_tiles = city.tiles.copy()
            self.last_city, self.last_quarter = city, city.quarter
            self.metrics = city.metrics()
            self.history.append(self.metrics["population"])
            self.transition_start = perf_counter()

    def map(self, city, phase, transition):
        zoom = round(min(VIEWPORT.width / (city.config.size * 96 + 80),
                         (VIEWPORT.height - 90) / (city.config.size * 48)) * self.zoom_factor, 2)
        origin = (round(VIEWPORT.width / 2 + self.pan.x),
                  round(VIEWPORT.height / 2 - city.config.size * 24 * zoom + self.pan.y + 20))
        key = (id(city), zoom, origin)
        if key != self.terrain_key:
            self.terrain_key = key
            self.terrain.fill("#18272a")
            self.sites = sorted(city.land, key=lambda p: (sum(p), p[0]))
            self.points = {}
            for x, y in self.sites:
                dx, dy = iso.project(x, y)
                self.points[x, y] = (round(origin[0] + dx * zoom),
                                     round(origin[1] + dy * zoom))
            self.draw_terrain(city, zoom)
        self.surface.blit(self.terrain, VIEWPORT)
        self.surface.set_clip(VIEWPORT)
        bounds = VIEWPORT.inflate(220 * zoom, 220 * zoom)
        for site in self.sites:
            x, y = site
            px, py = self.points[site]
            point = (px + VIEWPORT.x, py + VIEWPORT.y)
            if not bounds.collidepoint(point):
                continue
            variant = (x * 17 + y * 23) % 3
            kind = city.tiles.get(site)
            project = city.projects.get(site)
            if project:
                label, due = project
                progress = BUILDINGS[label].quarters - (due - city.quarter)
                self.blit_tile(self.surface, "construction", min(4, progress), zoom, point, phase)
            elif site in self.recent and transition < .35:
                self.blit_tile(self.surface, "construction", 4, zoom, point, phase)
            elif kind == "road":
                mask = sum(1 << i for i, (dx, dy) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1)))
                           if city.tiles.get((x + dx, y + dy)) == "road")
                self.blit_tile(self.surface, "road", mask or (3 if (x + y) % 2 else 12), zoom, point)
            elif kind:
                self.blit_tile(self.surface, kind, variant, zoom, point)
                if site in self.recent and transition < .85:
                    radius = max(4, round((12 + 48 * transition) * zoom))
                    pg.draw.ellipse(self.surface, "#e3d696",
                                    (point[0] - radius, point[1] + 10 - radius // 2,
                                     2 * radius, radius), 2)
            elif site not in city.river and (x * 43 + y * 137 + (city.seed or 0) % 17) % 19 < 3:
                self.blit_tile(self.surface, "tree", variant, zoom, point)
        self.surface.set_clip(None)
        pg.draw.rect(self.surface, "#3a504d", VIEWPORT, 2)

    def draw_terrain(self, city, zoom):
        size = city.config.size
        for x, y in self.sites:
            px, py = self.points[x, y]
            if x == size - 1 or y == size - 1:
                center = (px, py + round(48 * zoom))
                for edge, exposed in ((1, x == size - 1), (-1, y == size - 1)):
                    if exposed:
                        outer = (px + round(edge * 48 * zoom), py + round(24 * zoom))
                        points = [center, outer, (outer[0], outer[1] + 18 * zoom),
                                  (center[0], center[1] + 18 * zoom)]
                        pg.draw.polygon(self.terrain, "#45674d" if edge == 1 else "#535d46", points)
            self.blit_tile(self.terrain, "river" if (x, y) in city.river else "land",
                           (x * 13 + y * 7) % 11, zoom, (px, py))

    @staticmethod
    def blit_tile(target, kind, variant, zoom, point, phase=0):
        sprite = tile_sprite(kind, variant, zoom, phase)
        x, y = point
        target.blit(sprite, (x - round(iso.ANCHOR[0] * zoom), y - round(iso.ANCHOR[1] * zoom)))

    def dashboard(self, city, infos, mode, paused):
        year, quarter = divmod(city.quarter, 4)
        m = self.metrics
        self.label("Autonomous AI City", (28, 22), 44)
        self.label(f"{mode.title()} policy", (540, 39), 23, MUTED)
        self.label(f"{city.config.start_year + year}  /  Q{quarter + 1}", (1886, 23), 31, ACCENT, True)
        self.label(f"Quarter {city.quarter} of {city.config.years * 4}", (1886, 61), 17, MUTED, True)

        x = 1460
        pg.draw.rect(self.surface, PANEL, (x, 102, 436, 904), border_radius=15)
        self.label("City overview", (x + 24, 122), 31)
        for i, (label, value) in enumerate((
            ("Residents", f"{m['population']:,}"), ("Treasury", f"{m['budget']:,.0f}"),
            ("Development", f"{m['score']:.1f}"), ("Buildings", f"{m['buildings']:,}"),
        )):
            cx, cy = x + 24 + i % 2 * 199, 178 + i // 2 * 91
            pg.draw.rect(self.surface, "#253638", (cx, cy, 190, 81), border_radius=8)
            self.label(label, (cx + 13, cy + 7), 17, MUTED)
            self.label(value, (cx + 13, cy + 29), 31)

        graph = pg.Rect(x + 24, 376, 388, 76)
        self.label("Population over time", graph.topleft, 17, MUTED)
        pg.draw.line(self.surface, "#43534f", graph.bottomleft, graph.bottomright)
        values = list(self.history)
        high, low = max(values), min(values)
        if len(values) > 1:
            points = [(graph.x + i * graph.width / max(1, len(values) - 1),
                       graph.bottom - 3 - (graph.height - 28) * (v - low) / max(1, high - low))
                      for i, v in enumerate(values)]
            pg.draw.lines(self.surface, ACCENT, False, points, 3)
        for i, (name, field) in enumerate((("Satisfaction", "satisfaction"),
                                           ("Employment", "employment"),
                                           ("Healthcare", "healthcare"),
                                           ("Education", "education"),
                                           ("Electricity", "electricity"), ("Water", "water"))):
            xx, yy = x + 24 + i % 2 * 199, 478 + i // 2 * 47
            value = m[field]
            self.label(name, (xx, yy), 17)
            self.label(f"{value:.0%}", (xx + 186, yy), 17, ACCENT, True)
            pg.draw.rect(self.surface, "#314548", (xx, yy + 25, 186, 5), border_radius=2)
            if value > 0:
                pg.draw.rect(self.surface, ACCENT, (xx, yy + 25, round(186 * value), 5),
                             border_radius=2)
        self.label("Agent decisions", (x + 24, 632), 25)
        for i, role in enumerate(ROLES):
            y = 675 + i * 41
            info = infos.get(role, {})
            action = info.get("action", "Ready").replace("_", " ").title()
            outcome = info.get("outcome", "")
            if outcome not in {"", "wait"}:
                action += f" · {outcome}"
            self.label(role.replace("_", " ").title(), (x + 24, y), 17)
            self.label(action, (x + 411, y), 17, ACCENT if outcome == "started" else MUTED, True)
            pg.draw.line(self.surface, "#314346", (x + 24, y + 33), (x + 412, y + 33))
        self.label(f"{len(city.projects)} active sites   ·   {len(self.recent)} completed this quarter",
                   (x + 24, 903), 20, ACCENT)
        self.label(f"Hospital capacity  {m['healthcare_capacity']:,} residents",
                   (x + 24, 947), 17, MUTED)
        if self.visible:
            status = "Paused" if paused else "Space  Pause"
            self.label(f"{status}     Drag / Arrows  Pan     Wheel  Zoom     Home  Reset     F11  Fullscreen     Esc  Finish",
                       (28, 1027), 20, MUTED)
        else:
            self.label("Grassland & river district", (28, 1027), 20, MUTED)

    def draw(self, city, infos, paused=False, mode="", transition=None, present=True):
        self.observe(city)
        if transition is None:
            elapsed = perf_counter() - self.transition_start
            transition = min(1, 2 * elapsed)
            phase = int(elapsed * 12) % 16
        else:
            phase = (city.quarter * 5 + round(transition * 8)) % 16
        self.surface.fill("#101b1e")
        self.map(city, phase, transition)
        self.dashboard(city, infos, mode, paused)
        if self.visible and present:
            _, offset, dimensions = self.window_layout(self.window.get_size())
            self.window.fill("#101b1e")
            self.window.blit(pg.transform.smoothscale(self.surface, dimensions), offset)
            pg.display.flip()

    def save(self, path: Path):
        pg.image.save(self.surface, str(path))

    def rgb(self):
        return pg.image.tobytes(self.surface, "RGB")
