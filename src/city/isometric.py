"""Original procedural isometric sprite atlas, drawn once per zoom level."""
from math import cos, pi, sin
from random import Random

import pygame as pg

HALF_W, HALF_H = 48, 24
ANCHOR = (64, 104)
SPRITE_SIZE = (128, 160)


def project(x, y, z=0):
    return round((x - y) * HALF_W), round((x + y) * HALF_H - z)


class Sprite:
    """Draw shaded solids and landscape details in tile coordinates."""

    def __init__(self):
        self.surface = pg.Surface(SPRITE_SIZE, pg.SRCALPHA)

    @staticmethod
    def point(x, y, z=0):
        dx, dy = project(x, y, z)
        return ANCHOR[0] + dx, ANCHOR[1] + dy

    def polygon(self, color, points):
        pg.draw.polygon(self.surface, color, [self.point(*p) for p in points])

    def line(self, color, a, b, width=1):
        pg.draw.line(self.surface, color, self.point(*a), self.point(*b), width)

    def box(self, x, y, w, d, h, colors, z=0):
        top, east, south = colors
        a, b = x + w, y + d
        upper = z + h
        self.polygon(east, [(a, y, z), (a, b, z), (a, b, upper), (a, y, upper)])
        self.polygon(south, [(x, b, z), (a, b, z), (a, b, upper), (x, b, upper)])
        self.polygon(top, [(x, y, upper), (a, y, upper), (a, b, upper), (x, b, upper)])

    def windows(self, x, y, w, d, floors, columns=4):
        for level in floors:
            for col in range(columns):
                offset = (col + .22) / columns
                width = .50 / columns
                for east in (False, True):
                    if east:
                        a = (x + w, y + d * offset, level)
                        b = (x + w, y + d * (offset + width), level + 5)
                        color = "#5a919f"
                    else:
                        a = (x + w * offset, y + d, level)
                        b = (x + w * (offset + width), y + d, level + 5)
                        color = "#315762"
                    self.polygon(color, [a, (b[0], b[1], a[2]), b, (a[0], a[1], b[2])])
                    self.line("#b9d7d4", (a[0], a[1], b[2]), b)

    def tree(self, x, y, height=20, warm=False):
        cx, cy = self.point(x, y)
        pg.draw.ellipse(self.surface, (25, 52, 39, 100), (cx - 7, cy - 3, 22, 9))
        self.line("#675344", (x, y, 0), (x, y, height * .65), 3)
        palette = ("#976535", "#bd8642", "#daa656") if warm else (
            "#285b49", "#3e7953", "#709853")
        for color, dx, dy, radius in zip(palette, (3, -3, -4), (3, 0, -5), (9, 9, 6)):
            pg.draw.circle(self.surface, color, (cx + dx, cy - height + dy), radius)

    def tank(self, x, y, radius, height, colors):
        cx, cy = self.point(x, y)
        top, light, dark = colors
        pg.draw.ellipse(self.surface, dark, (cx - radius, cy - 5, radius * 2, 10))
        pg.draw.rect(self.surface, dark, (cx - radius, cy - height, radius * 2, height))
        pg.draw.rect(self.surface, light, (cx - radius + 3, cy - height, radius - 3, height))
        pg.draw.ellipse(self.surface, top, (cx - radius, cy - height - 5, radius * 2, 10))
        pg.draw.ellipse(self.surface, light, (cx - radius, cy - height - 5, radius * 2, 10), 1)


def landscape(variant, water=False):
    sprite = Sprite()
    rng = Random(variant)
    grass = ("#618b57", "#668e58", "#6c925d", "#628857", "#719461")
    fill = "#356d7d" if water else grass[variant % len(grass)]
    sprite.polygon(fill, [(0, 0), (1, 0), (1, 1), (0, 1)])
    for _ in range(17 if not water else 11):
        x, y = rng.uniform(.08, .80), rng.uniform(.08, .90)
        color = rng.choice(("#759c60", "#517449", "#87a967") if not water else
                           ("#407d8b", "#528c97", "#326373"))
        sprite.line(color, (x, y), (x + rng.uniform(.025, .12), y))
    if water:
        sprite.line("#76a5a1", (0, 0), (0, 1), 2)
        sprite.line("#5d969c", (1, 0), (1, 1), 2)
    return sprite.surface


def road(mask):
    sprite = Sprite()
    directions = ((0, .5), (1, .5), (.5, 0), (.5, 1))
    sprite.polygon("#a4a49a", [(0, 0), (1, 0), (1, 1), (0, 1)])
    sprite.polygon("#48535b", [(.22, .22), (.78, .22), (.78, .78), (.22, .78)])
    for i, (x, y) in enumerate(directions):
        if not mask & (1 << i):
            continue
        left, right = sorted((x, .5))
        top, bottom = sorted((y, .5))
        if y == .5:
            top, bottom = .21, .79
        else:
            left, right = .21, .79
        sprite.polygon("#48535b", [(left, top), (right, top), (right, bottom), (left, bottom)])
        sprite.line("#e1c479", (.5 + (x - .5) * .7, .5 + (y - .5) * .7),
                    (x, y))
    if mask.bit_count() >= 3:
        for i in range(4):
            start = .29 + i * .11
            sprite.line("#b2b9b6", (start, .74), (start + .05, .74), 2)
    return sprite.surface


def building(kind, variant=0):
    s = Sprite()
    if kind == "tree":
        s.tree(.57, .55, 19 + variant * 3, variant == 2)
        return s.surface
    paved = kind not in {"house", "park"}
    base = "#9c9e90" if paved else "#7da065"
    s.polygon(base, [(.04, .04), (.96, .04), (.96, .96), (.04, .96)])
    if kind == "house":
        s.box(.26, .25, .50, .45, 17, ("#ead7ae", "#c9ab80", "#e1c39c"))
        s.windows(.26, .25, .50, .45, (5,), 2)
        roof = ("#a35945", "#586d76", "#886848")[variant % 3]
        s.polygon("#724c42", [(.21, .20, 17), (.81, .20, 17), (.81, .48, 30), (.21, .48, 30)])
        s.polygon(roof, [(.21, .48, 30), (.81, .48, 30), (.81, .76, 17), (.21, .76, 17)])
        s.polygon("#ae8c71", [(.81, .20, 17), (.81, .76, 17), (.81, .48, 30)])
        s.box(.65, .40, .08, .08, 8, ("#e1baa1", "#98654d", "#b97f65"), 25)
        s.line("#d7cda9", (.49, .72), (.49, .96), 4)
        s.tree(.18, .73, 15, variant == 2)
    elif kind == "park":
        s.polygon("#c7bb8d", [(.43, .05), (.59, .05), (.59, .93), (.43, .93)])
        s.polygon("#c7bb8d", [(.05, .44), (.94, .44), (.94, .57), (.05, .57)])
        for x, y in ((.22, .23), (.75, .25), (.27, .73), (.79, .74)):
            s.tree(x, y, 14 + int(x * 6), y > .7 and variant == 1)
        s.tank(.51, .51, 6, 3, ("#76aeb5", "#b5c7bb", "#4a797f"))
    elif kind == "water":
        s.box(.10, .10, .77, .72, 4, ("#a9b5ac", "#697a73", "#829690"))
        for x, y in ((.28, .28), (.67, .53)):
            s.tank(x, y, 13, 16, ("#6498a9", "#8bb6be", "#507987"))
        s.line("#496571", (.32, .65, 6), (.78, .65, 6), 4)
    elif kind == "power":
        s.box(.16, .14, .68, .72, 17, ("#acb0a1", "#76837e", "#8c9b90"))
        s.box(.18, .25, .16, .17, 33, ("#d8c4a3", "#826e58", "#a08767"), 10)
        s.box(.38, .23, .14, .15, 25, ("#d6bea0", "#806850", "#a78965"), 10)
        s.windows(.16, .14, .68, .72, (5,), 3)
        s.box(.52, .49, .22, .21, 4, ("#eab760", "#a6764a", "#c49755"), 17)
    else:
        palette = {
            "hospital": (("#d8e1d9", "#9eb9b7", "#b9cdca"), 47),
            "school": (("#dfb984", "#ab7259", "#cb9470"), 29),
            "shop": (("#d0c7b0", "#989084", "#afa292"), 21),
            "factory": (("#a5a9a0", "#657b7c", "#859192"), 30),
        }
        colors, height = palette[kind]
        s.box(.15, .15, .69, .69, height, colors)
        s.windows(.15, .15, .69, .69, range(6, height - 6, 11))
        if kind == "hospital":
            s.box(.41, .24, .27, .22, 7, ("#bdcbc2", "#869e96", "#9eb4a8"), height)
            for a, b in (((.39, .59, height + 1), (.67, .59, height + 1)),
                         ((.53, .46, height + 1), (.53, .74, height + 1))):
                s.line("#ce6961", a, b, 4)
        elif kind == "school":
            s.box(.22, .22, .53, .49, 5, ("#a76852", "#7d523f", "#925e47"), height)
            s.line("#6b6f58", (.79, .87, 0), (.79, .87, 19), 2)
            s.polygon("#d8ad56", [(.79, .87, 19), (.58, .87, 17), (.79, .87, 13)])
        elif kind == "shop":
            s.polygon("#478e84", [(.13, .83, 13), (.86, .83, 13),
                                  (.86, .98, 9), (.13, .98, 9)])
            for i in (0, 2, 4, 6):
                x = .15 + i * .1
                s.line("#e6dbb8", (x, .84, 13), (x, .97, 9), 3)
        else:
            for x in (.21, .46):
                s.box(x, .25, .18, .43, 6, ("#b3bfb8", "#687b7f", "#8a9796"), height)
            s.tank(.74, .28, 5, 28, ("#d1aa91", "#aa816a", "#806b60"))
    return s.surface


def construction(phase, progress):
    s = Sprite()
    s.polygon("#ab8f62", [(.06, .06), (.94, .06), (.94, .94), (.06, .94)])
    s.box(.20, .23, .55, .52, 3 + progress * 4, ("#b3b5a8", "#79847a", "#969b8d"))
    for i in range(5):
        a = .10 + i * .16
        s.line("#eebf68" if i % 2 == 0 else "#695b47", (a, .91, 3), (a + .16, .91, 3), 3)
    s.box(.21, .28, .10, .10, 32, ("#f1c06f", "#aa7742", "#d29d53"))
    angle = phase * pi / 16
    end = (.27 + .57 * cos(angle), .31 + .45 * sin(angle), 32)
    s.line("#f3c479", (.27, .31, 32), end, 3)
    s.line("#554e42", end, (end[0], end[1], 8 + phase % 5 * 2))
    return s.surface
