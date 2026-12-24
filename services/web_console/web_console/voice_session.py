"""Onboard microphone admission, before LLM streaming or tool dispatch."""
import os
import re
import threading
import time
from urllib.parse import urlsplit


def check_audio_destination(url: str) -> None:
    raw_url = str(url or "").strip()
    try:
        dst = urlsplit(raw_url)
        _ = dst.port
    except ValueError as exc:
        raise ValueError("音频仅允许传送到机端或本地工作站") from exc
    if dst.scheme not in ("http", "https") or dst.username is not None or dst.password is not None or not dst.hostname:
        raise ValueError("音频仅允许传送到机端或本地工作站")
    host = dst.hostname.strip().lower()
    allowed = {"127.0.0.1", "localhost", "::1"}
    robot_ip = (os.getenv("X2_ROBOT_IP") or os.getenv("ROBOT_IP") or "192.168.1.200").strip().lower()
    if robot_ip and "*" not in robot_ip and "/" not in robot_ip:
        allowed.add(robot_ip)
    ws_raw = os.getenv("X2_AUDIO_WORKSTATION_IP")
    if ws_raw is None:
        ws_raw = os.getenv("WORKSTATION_IP", "192.168.1.105")
    for tok in str(ws_raw).split(","):
        cand = tok.strip().lower()
        if cand and "*" not in cand and "/" not in cand:
            allowed.add(cand)
    if host not in allowed:
        raise ValueError("音频仅允许传送到机端或本地工作站")


class VoiceSession:
    def __init__(self, wake: str = '灵犀', wake_word_required: bool | None = None):
        self.wake = (wake or '灵犀').strip() or '灵犀'
        if wake_word_required is None:
            raw_env = os.getenv('X2_WAKE_WORD_REQUIRED', 'false').strip().lower()
            self._wake_word_required = raw_env in ('1', 'true', 'yes', 'on')
        else:
            self._wake_word_required = bool(wake_word_required)
        self._lock = threading.Lock()
        try:
            self._wake_window_s = max(0.0, float(os.getenv('X2_WAKE_WINDOW_S', '30.0') or '30.0'))
        except (TypeError, ValueError):
            self._wake_window_s = 30.0
        self._remaining = 0.
        self._last = time.monotonic()
        self._speaking = False
        self._playback_ts = 0.
        self._last_unwoken_text = ''
        self._last_unwoken_ts = -1e9

    def _tick(self):
        now = time.monotonic()
        # Telemetry normally arrives every 0.6 s. A lost stream must not leave the mic awake.
        if self._speaking and now - self._playback_ts > 3.:
            self._speaking = False
            self._remaining = 0.
        if not self._speaking:
            self._remaining = max(0., self._remaining - (now - self._last))
        self._last = now

    def configure(self, *, wake_word_required: bool | None = None, wake_word: str | None = None):
        with self._lock:
            self._tick()
            if wake_word_required is not None:
                self._wake_word_required = bool(wake_word_required)
                if not self._wake_word_required:
                    self._last_unwoken_text = ''
            if wake_word is not None and str(wake_word).strip():
                self.wake = str(wake_word).strip()
            return self._status_locked()

    def _status_locked(self):
        now = time.monotonic()
        unwoken = self._last_unwoken_text if (self._wake_word_required and 0 <= now - self._last_unwoken_ts < 15.) else ''
        return {
            'wake_word': self.wake,
            'wake_word_required': self._wake_word_required,
            'remaining_s': round(self._remaining, 1),
            'listening': True if not self._wake_word_required else (self._remaining > 0),
            'speaking': self._speaking,
            'last_unwoken_hint': unwoken,
        }

    def playback(self, speaking):
        with self._lock:
            self._tick()
            self._speaking = bool(speaking)
            self._playback_ts = self._last

    def status(self):
        with self._lock:
            self._tick()
            return self._status_locked()

    def admit(self, transcript):
        text = transcript.strip(' ，,。！？!?、')
        esc_wake = re.escape(self.wake)
        match = re.match(r'^(?:(?:你好|嗨|嘿|哈喽)[，, ]*)?' + esc_wake + r'[，,。！？!?、 ]*', text)
        if match:
            text = text[match.end():]
        else:
            tail = re.search(r'[，,。！？!?、 ]*(?:吧|呀|啊)?' + esc_wake + r'$', text)
            if tail:
                match = tail
                text = text[:tail.start()].strip(' ，,。！？!?、')
        with self._lock:
            self._tick()
            if re.search(r'^(?:请|快|马上|赶快)?(?:停(?:止|下|一停)?|别动|不要动|别走了|急停|取消导航|stop)', text, re.I):
                self._remaining = 0.
                self._last_unwoken_text = ''
                return 'stop', ''
            if not re.search(r'\w', text):
                if match:
                    self._remaining = max(10.0, self._wake_window_s)
                    self._last_unwoken_text = ''
                    return 'wake', ''
                return 'ignore', ''
            # Conservative isolated-filler filter when hands-free (prevents lab chatter/noise hallucinations)
            compact = re.sub(r'[\W_]+', '', text.lower())
            if not match and (
                compact in ('啊', '嗯', '哦', '噢', '呃', '额', '唔', '哎', '诶', '呀', '把', '有', '可', '是', '好', '对', '行', 'yeah', 'yep', 'ok', 'okay', 'いや')
                or re.fullmatch(r'(?:嗯|啊|呃|额|哦|噢|唔|哎|诶|呀|uh|um|hm|hmm|ah)+', compact)
            ):
                return 'ignore', ''
            if self._wake_word_required and not match and self._remaining <= 0:
                self._last_unwoken_text = text[:40]
                self._last_unwoken_ts = time.monotonic()
                return 'ignore', ''
            if match:
                self._remaining = self._wake_window_s
            else:
                # Never infinitely extend wake window on non-wake utterances; close after single follow-up if window==0
                if self._wake_window_s <= 0.0:
                    self._remaining = 0.
            self._last_unwoken_text = ''
            return 'query', text
