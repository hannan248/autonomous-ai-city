"""Render and interaction regressions for the portfolio viewport."""
import pygame as pg

from city.isometric import Sprite, landscape
from city.simulation import City, Config
from city.visualization import SIZE, VIEWPORT, View


def test_ground_sprite_reaches_all_four_corners():
    """A cropped sprite exposes triangular holes across the terrain."""
    ground = landscape(3)
    for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
        assert ground.get_at(Sprite.point(x, y)).a == 255


def test_construction_animation_leaves_simulation_unchanged():
    city = City(Config(), 11)
    view = View()
    view.draw(city, {}, transition=1)
    assert city.build("park") == "started"
    city.advance()
    before = city.metrics()
    view.draw(city, {}, transition=0)
    scaffolding = view.rgb()
    assert view.recent
    view.draw(city, {}, transition=1)
    assert view.rgb() != scaffolding
    assert view.surface.get_size() == SIZE
    assert city.metrics() == before


def test_camera_controls_on_sdl_window(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    view = View(visible=True)
    try:
        keys = [pg.K_LEFT, pg.K_HOME, pg.K_F11, pg.K_F11]
        for key in keys:
            assert view.control(pg.event.Event(pg.KEYDOWN, key=key))
        assert not view.fullscreen
        scale, offset, _ = view.window_layout(view.window.get_size())
        point = tuple(round(value * scale + margin) for value, margin in zip(VIEWPORT.center, offset))
        monkeypatch.setattr(pg.mouse, "get_pos", lambda: point)
        assert view.control(pg.event.Event(pg.MOUSEWHEEL, y=1))
        assert view.zoom_factor > 1
        view.control(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=point))
        assert view.control(pg.event.Event(pg.MOUSEMOTION, rel=(20, 10)))
        assert view.pan.length() > 0
        view.draw(City(Config(), 11), {}, paused=True)
    finally:
        pg.display.quit()
