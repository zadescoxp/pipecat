from PIL import Image, ImageDraw

from agentcall.vision.frame_buffer import FrameBuffer, downscale


def _scene(color: str, box: tuple[int, int, int, int]) -> Image.Image:
    img = Image.new("RGB", (1280, 720), "white")
    ImageDraw.Draw(img).rectangle(box, fill=color)
    return img


def test_downscale_keeps_aspect():
    assert downscale(Image.new("RGB", (1280, 720)), 448).size == (448, 252)
    assert downscale(Image.new("RGB", (300, 200)), 448).size == (300, 200)


def test_unchanged_frames_are_not_resent():
    buf = FrameBuffer(max_age=3)
    scene = _scene("red", (100, 100, 600, 500))
    buf.add("camera", scene, now=0)
    assert buf.take_if_changed("camera", now=0.5) is not None
    buf.add("camera", scene, now=1)  # same scene
    assert buf.take_if_changed("camera", now=1.5) is None
    buf.add("camera", _scene("blue", (700, 50, 1200, 650)), now=2)  # scene changed
    assert buf.take_if_changed("camera", now=2.5) is not None


def test_stale_source_is_inactive_and_unsend_restores():
    buf = FrameBuffer(max_age=3)
    buf.add("camera", _scene("red", (0, 0, 640, 720)), now=0)
    assert buf.take_if_changed("camera", now=10) is None  # camera off for a while
    assert buf.take_if_changed("camera", now=1) is not None
    buf.unsend("camera")  # that turn was cancelled
    assert buf.take_if_changed("camera", now=1.2) is not None


def test_colour_only_change_is_detected():
    buf = FrameBuffer(max_age=3)
    buf.add("camera", _scene("red", (300, 150, 900, 600)), now=0)
    assert buf.take_if_changed("camera", now=0.1) is not None
    buf.add("camera", _scene("gold", (300, 150, 900, 600)), now=1)  # same shape, new colour
    assert buf.take_if_changed("camera", now=1.1) is not None
