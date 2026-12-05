"""End-to-end call test without a human: talks to the running app over WebRTC.

Start the app first (`uv run python -m agentcall.main`), then:

    uv run python scripts/e2e_call.py

It speaks synthesized questions (macOS `say`) into a fake microphone, records the
agent's reply audio, and reports client-side latency (end of our speech -> first
reply audio, including WebRTC buffering), plus barge-in stop time. The reply audio is
saved to logs/e2e_bot.wav so you can listen to it.
"""

from __future__ import annotations

import argparse
import asyncio
import fractions
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame, VideoFrame
from PIL import Image, ImageDraw, ImageFont

RATE = 48000
FRAME = 960  # 20 ms
ROOT = Path(__file__).resolve().parents[1]


def tts_say(text: str, voice: str = "Samantha") -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "u.wav"
        subprocess.run(
            ["say", "-v", voice, "-o", str(out), f"--data-format=LEI16@{RATE}", text],
            check=True,
        )
        with wave.open(str(out)) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm


class FakeMic(MediaStreamTrack):
    kind = "audio"

    def __init__(self):
        super().__init__()
        self._buf = np.zeros(0, dtype=np.int16)
        self._pts = 0
        self._start: float | None = None
        self.speech_end_at: float | None = None
        self.speech_start_at: float | None = None

    def say(self, pcm: np.ndarray) -> float:
        """Queue speech; returns its duration in seconds."""
        pad = (-len(pcm)) % FRAME
        pcm = np.concatenate([pcm, np.zeros(pad, dtype=np.int16)])
        self._buf = np.concatenate([self._buf, pcm])
        self.speech_start_at = None
        self.speech_end_at = None
        self._pending_start = True
        return len(pcm) / RATE

    async def recv(self) -> AudioFrame:
        if self._start is None:
            self._start = time.time()
        target = self._start + self._pts / RATE
        delay = target - time.time()
        if delay > 0:
            await asyncio.sleep(delay)
        if len(self._buf) >= FRAME:
            chunk, self._buf = self._buf[:FRAME], self._buf[FRAME:]
            if getattr(self, "_pending_start", False):
                self.speech_start_at = time.time()
                self._pending_start = False
            if len(self._buf) == 0:
                self.speech_end_at = time.time()
        else:
            chunk = np.zeros(FRAME, dtype=np.int16)
        frame = AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, RATE)
        self._pts += FRAME
        return frame


def scene(label: str, color: str) -> np.ndarray:
    img = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(img)
    d.ellipse([170, 90, 470, 390], fill=color)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 56)
    except OSError:
        font = ImageFont.load_default()
    d.text((180, 400), label, fill="black", font=font)
    return np.asarray(img)


class FakeCamera(MediaStreamTrack):
    kind = "video"

    def __init__(self):
        super().__init__()
        self.image = scene("APPLE", "red")
        self._pts = 0
        self._start: float | None = None

    async def recv(self) -> VideoFrame:
        if self._start is None:
            self._start = time.time()
        self._pts += 1
        delay = self._start + self._pts / 5 - time.time()  # 5 fps
        if delay > 0:
            await asyncio.sleep(delay)
        frame = VideoFrame.from_ndarray(self.image, format="rgb24")
        frame.pts = self._pts
        frame.time_base = fractions.Fraction(1, 5)
        return frame


class Recorder:
    def __init__(self, threshold: float = 300.0):
        self.threshold = threshold
        self.events: list[tuple[float, bool]] = []  # (time, is_loud)
        self.audio: list[np.ndarray] = []
        self.rate = RATE
        self._loud = False
        self._last_loud = 0.0

    async def run(self, track):
        while True:
            try:
                frame = await track.recv()
            except Exception:  # noqa: BLE001
                return
            arr = frame.to_ndarray()
            mono = arr.reshape(-1, len(frame.layout.channels)).mean(axis=1) if arr.size else arr
            self.rate = frame.sample_rate
            self.audio.append(mono.astype(np.int16))
            rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
            now = time.time()
            if rms > self.threshold:
                self._last_loud = now
                if not self._loud:
                    self._loud = True
                    self.events.append((now, True))
            elif self._loud and now - self._last_loud > 0.6:
                self._loud = False
                self.events.append((self._last_loud, False))

    def first_loud_after(self, t: float) -> float | None:
        return next((e for e, loud in self.events if loud and e > t), None)

    def silent_after(self, t: float) -> float | None:
        return next((e for e, loud in self.events if not loud and e > t), None)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = np.concatenate(self.audio) if self.audio else np.zeros(0, np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(data.tobytes())


async def wait_for(cond, timeout: float, step: float = 0.05):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        await asyncio.sleep(step)
    return None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:7860")
    ap.add_argument("--no-bargein", action="store_true")
    ap.add_argument("--camera", action="store_true", help="send a fake camera and ask about it")
    ap.add_argument(
        "--task", action="store_true", help="delegate a task to the thinker, wait for its result"
    )
    ap.add_argument(
        "--tools",
        action="store_true",
        help="MCP write with spoken confirmation + profile switch (app needs an MCP config)",
    )
    args = ap.parse_args()

    questions = [
        "Hi! Can you hear me okay?",
        "What is the capital of France?",
        "Why is the sky blue?",
    ]
    long_q = "Tell me a long and detailed story about a dragon who learns to write software."
    barge = "Sorry, stop. Just tell me a quick joke instead."

    if args.task:
        questions = [
            "Please look at the file mlx worker dot py in this project and tell me what it does.",
            "__WAIT_RESULT__",
        ]

    if args.tools:
        questions = [
            "Please save a note that says buy oat milk.",
            "Yes, go ahead.",
            "__WAIT_RESULT__",
            "Switch to trading mode.",
        ]

    mic = FakeMic()
    rec = Recorder()
    pc = RTCPeerConnection()
    pc.addTrack(mic)
    cam = None
    if args.camera:
        cam = FakeCamera()
        pc.addTrack(cam)
        questions = [
            "What do you see on my camera right now?",
            "What color is it?",
            "__SWAP__",
            "And what about now? What is it?",
            "Thanks, that's all.",
        ]

    @pc.on("track")
    def on_track(track):
        if track.kind == "audio":
            asyncio.ensure_future(rec.run(track))

    await pc.setLocalDescription(await pc.createOffer())
    async with aiohttp.ClientSession() as s:
        r = await s.post(
            f"{args.url}/api/offer",
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
        )
        ans = await r.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=ans["sdp"], type=ans["type"]))
    settle = 5.0 if args.camera else 2.0  # the client's video encoder stalls audio at start
    print(f"connected; waiting {settle:.0f}s for pipeline start")
    await asyncio.sleep(settle)

    results = []
    for q in questions:
        if q == "__WAIT_RESULT__":
            t0 = time.time()
            print("  (waiting for the thinker's spoken result)")
            first = await wait_for(lambda t=t0: rec.first_loud_after(t), 90)
            if first:
                print(f"  task result spoken {first - t0:.1f}s after the acknowledgement ended")
                await wait_for(lambda f=first: rec.silent_after(f), 30)
            else:
                print("  task result NOT spoken")
            continue
        if q == "__SWAP__":
            cam.image = scene("BANANA", "gold")
            print("  (camera scene changed)")
            await asyncio.sleep(2.0)
            continue
        dur = mic.say(tts_say(q))
        end = await wait_for(lambda: mic.speech_end_at, dur + 5)
        first = await wait_for(lambda e=end: rec.first_loud_after(e), 10)
        lat = (first - end) * 1000 if first else None
        results.append((q, lat))
        print(f"  Q: {q!r} -> first reply audio {lat:.0f} ms" if lat else f"  Q: {q!r} -> NO REPLY")
        await wait_for(lambda f=first or end: rec.silent_after(f), 20)
        await asyncio.sleep(0.8)

    if not args.no_bargein and not args.camera and not args.task and not args.tools:
        dur = mic.say(tts_say(long_q))
        end = await wait_for(lambda: mic.speech_end_at, dur + 5)
        first = await wait_for(lambda e=end: rec.first_loud_after(e), 10)
        if first:
            await asyncio.sleep(2.0)  # let it talk a bit
            mic.say(tts_say(barge))
            start = await wait_for(lambda: mic.speech_start_at, 3)
            stopped = await wait_for(lambda s=start: rec.silent_after(s), 5)
            # silent_after reports the last loud frame time (before the 0.6s hold)
            print(
                f"  barge-in: bot audio stopped {(stopped - start) * 1000:.0f} ms after we "
                "started talking"
                if stopped
                else "  barge-in: bot did NOT stop"
            )
            end2 = await wait_for(lambda: mic.speech_end_at, 10)
            first2 = await wait_for(lambda e=end2: rec.first_loud_after(e), 10)
            if first2:
                print(f"  after barge-in, reply audio {(first2 - end2) * 1000:.0f} ms")
            else:
                print("  after barge-in: NO REPLY")
            await wait_for(lambda f=first2 or end2: rec.silent_after(f), 20)
        else:
            print("  long question got no reply; skipping barge-in")

    lats = [x for _, x in results if x]
    if lats:
        print(
            f"client-side latency: median {sorted(lats)[len(lats) // 2]:.0f} ms, "
            f"max {max(lats):.0f} ms"
        )
    rec.save(ROOT / "logs" / "e2e_bot.wav")
    print(f"saved reply audio to {ROOT / 'logs' / 'e2e_bot.wav'}")
    await pc.close()


if __name__ == "__main__":
    asyncio.run(main())
