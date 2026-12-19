"""Keyboard episode controller for DSRL (single-key via pynput).

SPACE = start episode, UP = success, DOWN = failure, ESC = stop run. Each sets a
threading.Event that DSRLEnv reads, so the env stays decoupled from the input
source (bind a pedal/teleop button to the same events to swap it).
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)


class KeyboardEpisodeController:
    def __init__(self) -> None:
        self.start_event = threading.Event()
        self.success_event = threading.Event()
        self.fail_event = threading.Event()
        self.stop_event = threading.Event()
        self._listener = None

    def start(self) -> "KeyboardEpisodeController":
        from pynput import keyboard  # lazy: module imports even without pynput

        def on_press(key):
            if key == keyboard.Key.space:
                self.start_event.set()
            elif key == keyboard.Key.up:
                self.success_event.set()
            elif key == keyboard.Key.down:
                self.fail_event.set()
            elif key == keyboard.Key.esc:
                self.stop_event.set()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()
        logger.info("KeyboardEpisodeController: SPACE=start UP=success DOWN=fail ESC=stop")
        return self

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
