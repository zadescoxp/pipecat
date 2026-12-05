"""Entrypoint: load models once, then serve the local WebRTC call page.

uv run python -m agentcall.main          # then open http://localhost:7860 (call UI)
"""

from __future__ import annotations

import sys

from loguru import logger
from pipecat.runner.types import RunnerArguments, SmallWebRTCRunnerArguments
from pipecat.transports.base_transport import TransportParams, VideoInSourceParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport

from agentcall.config import load_config
from agentcall.pipeline import Models, run_call

CFG = load_config()
_models: Models | None = None


def models() -> Models:
    global _models
    if _models is None:
        _models = Models.load(CFG)
    return _models


async def bot(runner_args: RunnerArguments) -> None:
    if not isinstance(runner_args, SmallWebRTCRunnerArguments):
        raise RuntimeError("agentcall only supports the local WebRTC transport")
    m = models()
    transport = SmallWebRTCTransport(
        webrtc_connection=runner_args.webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=m.tts.sample_rate,
            video_in_enabled=CFG["camera"]["enabled"],
            video_in_sources={"camera": VideoInSourceParams(framerate=CFG["camera"]["fps"])},
        ),
    )
    await run_call(transport, m, CFG)


def main() -> None:
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if CFG["app"]["dev_mode"] else "INFO")
    if CFG["screen"]["enabled"]:
        from agentcall.vision.screen import request_permissions

        logger.info(f"[screen] permissions: {request_permissions()}")
    models()  # load + warm everything before accepting calls
    from pipecat.runner.run import app
    from pipecat.runner.run import main as runner_main

    from agentcall.ui.server import install

    install(app, CFG)  # our call UI at /ui (the runner's prebuilt client stays at /client)
    logger.info(f"Call UI: http://{CFG['app']['host']}:{CFG['app']['port']}/ui/")

    sys.argv = [
        sys.argv[0],
        "-t",
        "webrtc",
        "--host",
        CFG["app"]["host"],
        "--port",
        str(CFG["app"]["port"]),
    ]
    runner_main()


if __name__ == "__main__":
    main()
