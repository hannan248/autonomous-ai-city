"""Encode deterministic 1080p playback and a quarter-sampled timelapse."""
from contextlib import ExitStack

from .visualization import SIZE


def video_frames(path, fps):
    """Use packaged FFmpeg or the system OpenCV FFmpeg backend."""
    try:
        from imageio_ffmpeg import write_frames
    except ModuleNotFoundError:
        import cv2
        import numpy as np

        writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, SIZE)
        try:
            if not writer.isOpened():
                raise RuntimeError(f"Unable to open OpenCV FFmpeg video writer for {path}")
            while True:
                frame = np.frombuffer((yield), dtype=np.uint8).reshape(SIZE[1], SIZE[0], 3)
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
    else:
        yield from write_frames(str(path), SIZE, fps=fps, codec="libx264", macro_block_size=1,
                                quality=8, output_params=["-preset", "veryfast", "-movflags", "+faststart"])


class Recording:
    def __init__(self, directory):
        self.directory = directory
        self.stack = ExitStack()

    def __enter__(self):
        (self.directory / "screenshots").mkdir(parents=True, exist_ok=True)
        (self.directory / "videos").mkdir(exist_ok=True)
        try:
            self.writers = []
            for name, fps in (("simulation", 24), ("timelapse", 16)):
                video = self.directory / "videos" / f"{name}.mp4"
                writer = video_frames(video, fps)
                self.stack.callback(writer.close)
                writer.send(None)
                self.writers.append(writer)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def quarter(self, view, city, infos, mode, final=False):
        """Use six animation frames per quarter and one completed view for the timelapse."""
        video, timelapse = self.writers
        for index in range(6):
            view.draw(city, infos, mode=mode, transition=index / 5, present=False)
            data = view.rgb()
            video.send(data)
        timelapse.send(data)
        if city.quarter % 20 == 0 or final:
            view.save(self.directory / "screenshots" / f"quarter-{city.quarter:04d}.png")
