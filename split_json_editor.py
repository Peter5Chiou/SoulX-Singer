#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tkinter editor for MusicXML converter split JSON files.

Run ``python split_json_editor.py [song_SoulX.json]``. The timeline is indexed
by playback order, so repeated measures can appear more than once. Drag a red
cut marker to another bar line, or select a measure and add/remove a cut.
"""

from __future__ import annotations

import bisect
import ctypes
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mido
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk


LEFT = 24
MEASURE_WIDTH = 176
CANVAS_HEIGHT = 324
ROW_HEIGHT = 324
BAR_TOP = 22
BAR_BOTTOM = 202

COLORS = {
    "window": "#17191f",
    "panel": "#20232b",
    "panel_alt": "#262a34",
    "canvas": "#15181e",
    "canvas_border": "#3b414d",
    "text": "#e6e9ef",
    "muted": "#aab2c0",
    "accent": "#69adff",
    "accent_active": "#8abfff",
    "selected_cell": "#28394d",
    "cell_a": "#202630",
    "cell_b": "#1b2029",
    "grid": "#424a58",
    "cut": "#ff647c",
    "cut_selected": "#ff9aaa",
}


def _load_midi(path: str | Path) -> mido.MidiFile:
    """Read this converter's UTF-8 MIDI lyric events, with a legacy fallback."""
    try:
        return mido.MidiFile(str(path), charset="utf-8")
    except UnicodeDecodeError:
        return mido.MidiFile(str(path), charset="latin1")


def _enable_windows_dpi_awareness() -> None:
    """Keep Tk text and canvas lines crisp on scaled Windows displays."""
    if os.name != "nt":
        return
    try:
        user32 = ctypes.windll.user32
        set_per_monitor_v2 = user32.SetProcessDpiAwarenessContext
        set_per_monitor_v2.argtypes = [ctypes.c_void_p]
        set_per_monitor_v2.restype = ctypes.c_bool
        if set_per_monitor_v2(ctypes.c_void_p(-4)):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.windll.shcore
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        if shcore.SetProcessDpiAwareness(2) == 0:  # PROCESS_PER_MONITOR_DPI_AWARE
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


def _measure_times(midi: mido.MidiFile) -> Tuple[List[Dict[str, Any]], Tuple[int, int]]:
    """Infer bar ranges and lyrics for pre-schema-2 JSON using its MIDI file."""
    merged = mido.merge_tracks(midi.tracks)
    tick = 0
    total_ticks = 0
    time_signatures: List[Tuple[int, int, int]] = []
    lyric_events: List[Tuple[int, str]] = []
    tempo_points: List[Tuple[int, float, int]] = [(0, 0.0, 500000)]
    tempo = 500000
    elapsed = 0.0

    for msg in merged:
        elapsed += mido.tick2second(msg.time, midi.ticks_per_beat, tempo)
        tick += msg.time
        total_ticks = max(total_ticks, tick)
        if msg.type == "set_tempo":
            tempo = msg.tempo
            if tempo_points[-1][0] == tick:
                tempo_points[-1] = (tick, elapsed, tempo)
            else:
                tempo_points.append((tick, elapsed, tempo))
        elif msg.type == "time_signature":
            time_signatures.append((tick, msg.numerator, msg.denominator))
        elif msg.type == "lyrics":
            lyric_events.append((tick, msg.text))

    if total_ticks <= 0:
        return [], (4, 4)
    time_signatures.sort(key=lambda item: item[0])
    if not time_signatures or time_signatures[0][0] != 0:
        time_signatures.insert(0, (0, 4, 4))
    tempo_points.sort(key=lambda item: item[0])
    tempo_ticks = [point[0] for point in tempo_points]

    def tick_to_seconds(target: int) -> float:
        pos = max(0, bisect.bisect_right(tempo_ticks, target) - 1)
        start_tick, start_seconds, active_tempo = tempo_points[pos]
        return start_seconds + mido.tick2second(
            max(0, target - start_tick), midi.ticks_per_beat, active_tempo
        )

    measures: List[Dict[str, Any]] = []
    ts_index = 0
    numerator, denominator = time_signatures[0][1:]
    start_tick = 0
    while start_tick < total_ticks:
        while ts_index + 1 < len(time_signatures) and time_signatures[ts_index + 1][0] <= start_tick:
            ts_index += 1
            numerator, denominator = time_signatures[ts_index][1:]
        next_signature_tick = (
            time_signatures[ts_index + 1][0]
            if ts_index + 1 < len(time_signatures)
            else total_ticks
        )
        bar_length = max(1, round(numerator * 4 / denominator * midi.ticks_per_beat))
        end_tick = min(start_tick + bar_length, next_signature_tick, total_ticks)
        if end_tick <= start_tick:
            start_tick = next_signature_tick
            continue
        lyrics = "".join(text for event_tick, text in lyric_events if start_tick <= event_tick < end_tick)
        playback_index = len(measures) + 1
        start_s, end_s = tick_to_seconds(start_tick), tick_to_seconds(end_tick)
        measures.append({
            "playback_index": playback_index,
            "measure": playback_index,
            "lyrics_verse": 1,
            "is_refrain": False,
            "start_tick": start_tick,
            "end_tick": end_tick,
            "start_s": round(start_s, 6),
            "end_s": round(end_s, 6),
            "start_ms": round(start_s * 1000),
            "end_ms": round(end_s * 1000),
            "lyrics": lyrics,
        })
        start_tick = end_tick

    return measures, (time_signatures[0][1], time_signatures[0][2])


class WindowsMidiOutput:
    """Small WinMM wrapper using Windows' default MIDI synthesizer."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("內建 MIDI 播放器目前使用 Windows MIDI 合成器。")
        self._winmm = ctypes.WinDLL("winmm")
        self._handle = ctypes.c_void_p()
        self._winmm.midiOutOpen.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_uint,
        ]
        self._winmm.midiOutOpen.restype = ctypes.c_uint
        self._winmm.midiOutShortMsg.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self._winmm.midiOutShortMsg.restype = ctypes.c_uint
        self._winmm.midiOutReset.argtypes = [ctypes.c_void_p]
        self._winmm.midiOutReset.restype = ctypes.c_uint
        self._winmm.midiOutClose.argtypes = [ctypes.c_void_p]
        self._winmm.midiOutClose.restype = ctypes.c_uint
        result = self._winmm.midiOutOpen(ctypes.byref(self._handle), 0, 0, 0, 0)
        if result:
            raise RuntimeError(f"無法開啟 MIDI 輸出裝置 (WinMM {result})。")

    def send(self, message: mido.Message) -> None:
        raw = message.bytes()
        packed = sum((byte & 0xFF) << (8 * index) for index, byte in enumerate(raw))
        result = self._winmm.midiOutShortMsg(self._handle, packed)
        if result:
            raise RuntimeError(f"MIDI 輸出失敗 (WinMM {result})。")

    def reset(self) -> None:
        if self._handle:
            self._winmm.midiOutReset(self._handle)

    def close(self) -> None:
        if self._handle:
            self.reset()
            self._winmm.midiOutClose(self._handle)
            self._handle = ctypes.c_void_p()


class MidiPlayer:
    def __init__(self) -> None:
        self.midi: Optional[mido.MidiFile] = None
        self.events: List[Tuple[int, float, mido.Message]] = []
        self.tempo_points: List[Tuple[int, float, int]] = [(0, 0.0, 500000)]
        self.ticks_per_beat = 480
        self.output: Optional[WindowsMidiOutput] = None
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.error: Optional[str] = None
        self.playback_started_at: Optional[float] = None
        self.playback_start_seconds = 0.0

    def load(self, midi_path: str) -> None:
        self.stop()
        midi = _load_midi(midi_path)
        tick = 0
        elapsed = 0.0
        tempo = 500000
        points: List[Tuple[int, float, int]] = [(0, 0.0, tempo)]
        events = []
        for msg in mido.merge_tracks(midi.tracks):
            elapsed += mido.tick2second(msg.time, midi.ticks_per_beat, tempo)
            tick += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
                if points[-1][0] == tick:
                    points[-1] = (tick, elapsed, tempo)
                else:
                    points.append((tick, elapsed, tempo))
            elif not msg.is_meta:
                events.append((tick, elapsed, msg.copy()))
        self.midi = midi
        self.events = events
        self.tempo_points = points
        self.ticks_per_beat = midi.ticks_per_beat
        self.error = None

    def _seconds_at_tick(self, target: int) -> float:
        ticks = [point[0] for point in self.tempo_points]
        pos = max(0, bisect.bisect_right(ticks, target) - 1)
        base_tick, base_s, tempo = self.tempo_points[pos]
        return base_s + mido.tick2second(max(0, target - base_tick), self.ticks_per_beat, tempo)

    def ensure_output(self) -> None:
        if self.output is None:
            self.output = WindowsMidiOutput()

    def play_from(self, measures: List[Dict[str, Any]], start_index: int) -> None:
        if self.midi is None:
            raise RuntimeError("請先載入對應的 MIDI 檔。")
        if not measures or start_index < 0 or start_index >= len(measures):
            raise ValueError("請選擇有效的小節。")
        self.ensure_output()
        self.stop()
        start_tick = int(measures[start_index]["start_tick"])
        end_tick = int(measures[-1]["end_tick"])
        start_s = self._seconds_at_tick(start_tick)
        active: Dict[Tuple[int, int], int] = {}
        channel_state: Dict[Tuple[Any, ...], mido.Message] = {}
        for tick, _, msg in self.events:
            if tick >= start_tick:
                break
            if msg.type == "program_change":
                channel_state[(msg.channel, "program_change")] = msg
            elif msg.type == "control_change":
                channel_state[(msg.channel, "control_change", msg.control)] = msg
            elif msg.type in ("pitchwheel", "aftertouch"):
                channel_state[(msg.channel, msg.type)] = msg
            elif msg.type == "note_on" and msg.velocity > 0:
                key = (msg.channel, msg.note)
                active[key] = active.get(key, 0) + 1
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (msg.channel, msg.note)
                if active.get(key, 0) <= 1:
                    active.pop(key, None)
                else:
                    active[key] -= 1

        scheduled: List[Tuple[float, mido.Message]] = []
        touched_notes = set(active)
        for message in channel_state.values():
            scheduled.append((0.0, message.copy()))
        for (channel, note), count in active.items():
            for _ in range(count):
                scheduled.append((0.0, mido.Message("note_on", channel=channel, note=note, velocity=64)))
        for tick, seconds, msg in self.events:
            if start_tick <= tick < end_tick:
                scheduled.append((max(0.0, seconds - start_s), msg))
                if msg.type == "note_on" and msg.velocity > 0:
                    touched_notes.add((msg.channel, msg.note))
        end_s = self._seconds_at_tick(end_tick)
        for channel, note in touched_notes:
            scheduled.append((max(0.0, end_s - start_s), mido.Message("note_off", channel=channel, note=note, velocity=0)))
        scheduled.sort(key=lambda item: item[0])

        self.stop_event.clear()
        duration = max(0.0, end_s - start_s)
        self.playback_start_seconds = start_s
        self.playback_started_at = time.monotonic()
        self.thread = threading.Thread(target=self._run, args=(scheduled, duration), daemon=True)
        self.thread.start()

    def current_song_seconds(self) -> Optional[float]:
        if self.playback_started_at is None:
            return None
        return self.playback_start_seconds + (time.monotonic() - self.playback_started_at)

    def _run(self, scheduled: List[Tuple[float, mido.Message]], duration: float) -> None:
        started = time.monotonic()
        try:
            for at_s, message in scheduled:
                remaining = at_s - (time.monotonic() - started)
                if remaining > 0 and self.stop_event.wait(remaining):
                    break
                if self.stop_event.is_set():
                    break
                if self.output is not None:
                    self.output.send(message)
            remaining = duration - (time.monotonic() - started)
            if remaining > 0:
                self.stop_event.wait(remaining)
        except Exception as exc:  # surfaced in the UI polling callback
            self.error = str(exc)
        finally:
            if self.output is not None:
                self.output.reset()

    def stop(self) -> None:
        self.stop_event.set()
        self.playback_started_at = None
        if self.output is not None:
            self.output.reset()

    def close(self) -> None:
        self.stop()
        if self.output is not None:
            self.output.close()
            self.output = None


class SplitJsonEditor:
    def __init__(self, root: tk.Tk, json_path: Optional[str] = None) -> None:
        self.root = root
        self.root.title("MusicXML 切割 JSON 編輯器")
        self.root.geometry("1120x670")
        self.root.minsize(840, 540)
        try:
            self.root.state("zoomed")
        except tk.TclError:
            self.root.after(0, lambda: self.root.attributes("-zoomed", True))
        self.measure_width = MEASURE_WIDTH
        self._setup_dark_theme()

        self.json_path: Optional[Path] = None
        self.midi_path: Optional[Path] = None
        self.payload: Dict[str, Any] = {}
        self.measures: List[Dict[str, Any]] = []
        self.split_points: List[int] = []
        self.selected_measure = 0
        self.selected_split: Optional[int] = None
        self.dragging_split: Optional[int] = None
        self.measure_columns = 1
        self.canvas_width = 0
        self.measure_var = tk.StringVar()
        self.status_var = tk.StringVar(value="載入切割 JSON 開始編輯。")
        self.player_status_var = tk.StringVar(value="載入 JSON 後可播放指定小節。")
        self.player = MidiPlayer()

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<Control-s>", lambda _event: self.save())
        self.root.after(100, lambda: self.open_json(json_path) if json_path else self.open_dialog())

    def _setup_dark_theme(self) -> None:
        self.root.configure(background=COLORS["window"])
        self.root.option_add("*TCombobox*Listbox.background", COLORS["panel_alt"])
        self.root.option_add("*TCombobox*Listbox.foreground", COLORS["text"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", COLORS["selected_cell"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", COLORS["text"])
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        families = set(tkfont.families(self.root))
        preferred_fonts = (
            "Microsoft JhengHei UI", "Microsoft JhengHei", "Microsoft YaHei UI",
            "Microsoft YaHei", "Noto Sans CJK TC", "Noto Sans CJK SC", "PMingLiU", "MingLiU",
        )
        self.ui_font_family = next(
            (family for family in preferred_fonts if family in families), "Segoe UI"
        )
        for font_name in (
            "TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont",
            "TkCaptionFont", "TkSmallCaptionFont", "TkIconFont", "TkTooltipFont",
        ):
            try:
                tkfont.nametofont(font_name).configure(family=self.ui_font_family)
            except tk.TclError:
                pass
        style.configure("TFrame", background=COLORS["window"])
        style.configure("TLabelframe", background=COLORS["panel"], foreground=COLORS["text"],
                        bordercolor=COLORS["canvas_border"], lightcolor=COLORS["canvas_border"],
                        darkcolor=COLORS["canvas_border"])
        style.configure("TLabelframe.Label", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure("TLabel", background=COLORS["window"], foreground=COLORS["text"])
        style.configure("Panel.TLabel", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure("Muted.TLabel", background=COLORS["window"], foreground=COLORS["muted"])
        style.configure("PanelMuted.TLabel", background=COLORS["panel"], foreground=COLORS["muted"])
        style.configure("TButton", background=COLORS["panel_alt"], foreground=COLORS["text"],
                        bordercolor=COLORS["canvas_border"], focuscolor=COLORS["accent"], padding=(8, 5))
        style.map("TButton",
                  background=[("disabled", COLORS["panel"]), ("pressed", COLORS["selected_cell"]),
                              ("active", "#353c49")],
                  foreground=[("disabled", "#737b89"), ("!disabled", COLORS["text"])])
        style.configure("TCombobox", fieldbackground=COLORS["panel_alt"], background=COLORS["panel_alt"],
                        foreground=COLORS["text"], arrowcolor=COLORS["text"], bordercolor=COLORS["canvas_border"])
        style.map("TCombobox", fieldbackground=[("readonly", COLORS["panel_alt"])],
                  foreground=[("readonly", COLORS["text"])])
        style.configure("Horizontal.TScrollbar", background=COLORS["panel_alt"], troughcolor=COLORS["window"],
                        bordercolor=COLORS["window"], arrowcolor=COLORS["muted"])
        style.configure("Vertical.TScrollbar", background=COLORS["panel_alt"], troughcolor=COLORS["window"],
                        bordercolor=COLORS["window"], arrowcolor=COLORS["muted"])

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self.root, padding=(10, 8))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="載入 JSON…", command=self.open_dialog).pack(side="left")
        ttk.Button(toolbar, text="儲存", command=self.save).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="另存新檔…", command=self.save_as).pack(side="left", padx=(6, 14))
        ttk.Button(toolbar, text="新增切割點（選取小節末）", command=self.add_split).pack(side="left")
        ttk.Button(toolbar, text="刪除選取切割點", command=self.remove_split).pack(side="left", padx=(6, 0))
        ttk.Label(toolbar, text="拖曳切割點可移動；滾輪上下捲動；Ctrl+滾輪縮放。",
                  style="Muted.TLabel").pack(side="right")

        view = ttk.LabelFrame(self.root, text="歌詞、小節位置與切割點", padding=(6, 5))
        view.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.canvas = tk.Canvas(view, height=CANVAS_HEIGHT, background=COLORS["canvas"],
                                highlightthickness=1, highlightbackground=COLORS["canvas_border"])
        vbar = ttk.Scrollbar(view, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vbar.grid(row=0, column=1, sticky="ns")
        view.rowconfigure(0, weight=1)
        view.columnconfigure(0, weight=1)
        self.canvas.bind("<Button-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.canvas.bind("<Control-MouseWheel>", self._zoom_timeline)
        self.canvas.bind("<MouseWheel>", self._scroll_timeline)
        self.canvas.bind("<Configure>", self._canvas_configure)

        player_frame = ttk.LabelFrame(self.root, text="MIDI 小節播放器", padding=(10, 8))
        player_frame.pack(fill="x", padx=10, pady=(0, 8))
        ttk.Label(player_frame, text="播放小節：", style="Panel.TLabel").pack(side="left")
        self.measure_combo = ttk.Combobox(
            player_frame, textvariable=self.measure_var, state="readonly", width=45,
        )
        self.measure_combo.pack(side="left", padx=(0, 8))
        self.measure_combo.bind("<<ComboboxSelected>>", self._combo_measure_selected)
        self.play_button = ttk.Button(player_frame, text="▶ 從選取小節播放", command=self.play_measure)
        self.play_button.pack(side="left")
        self.stop_button = ttk.Button(player_frame, text="■ 停止", command=self.stop_playback, state="disabled")
        self.stop_button.pack(side="left", padx=(6, 12))
        ttk.Button(player_frame, text="選擇 MIDI…", command=self.choose_midi).pack(side="left")
        ttk.Label(player_frame, textvariable=self.player_status_var, style="PanelMuted.TLabel").pack(side="left", padx=12)

        status = ttk.Label(self.root, textvariable=self.status_var, anchor="w", padding=(12, 4),
                           style="Muted.TLabel")
        status.pack(fill="x", side="bottom")

    def open_dialog(self) -> None:
        path = filedialog.askopenfilename(
            title="選擇 MusicXML 轉換產生的切割 JSON",
            filetypes=[("JSON", "*.json"), ("所有檔案", "*.*")],
        )
        if path:
            self.open_json(path)

    def open_json(self, path: Optional[str]) -> None:
        if not path:
            return
        try:
            json_path = Path(path).resolve()
            with json_path.open("r", encoding="utf-8-sig") as stream:
                payload = json.load(stream)
            if not isinstance(payload, dict):
                raise ValueError("切割 JSON 頂層必須是物件。")

            # Converter output normally uses the same stem for JSON and MIDI.
            # Prefer that adjacent MIDI even if the JSON contains a stale path.
            sibling_midi = next(
                (candidate for candidate in (json_path.with_suffix(".mid"), json_path.with_suffix(".midi"))
                 if candidate.is_file()),
                None,
            )
            midi_value = payload.get("midi")
            linked_midi = (json_path.parent / midi_value).resolve() if midi_value else None
            midi_path = sibling_midi.resolve() if sibling_midi else linked_midi
            measures = payload.get("measures")
            inferred = False
            if not isinstance(measures, list) or not measures:
                if not midi_path or not midi_path.exists():
                    raise ValueError("這份舊 JSON 沒有 measures 資料，且找不到對應 MIDI，無法推算小節格線。")
                inferred_measures, time_signature = _measure_times(_load_midi(midi_path))
                if not inferred_measures:
                    raise ValueError("MIDI 沒有可用的小節資料。")
                measures = inferred_measures
                payload["time_signature"] = list(time_signature)
                inferred = True
            normalized = self._normalize_measures(measures)
            split_points = self._initial_split_points(payload, normalized)

            self.player.stop()
            self.json_path = json_path
            self.payload = payload
            self.measures = normalized
            self.split_points = split_points
            self.selected_measure = 0
            self.selected_split = None
            if midi_path and midi_path.exists():
                self.midi_path = midi_path
                self.player.load(str(midi_path))
                self.player_status_var.set(f"MIDI：{midi_path.name}")
            else:
                self.midi_path = None
                self.player.midi = None
                self.player_status_var.set("尚未載入對應 MIDI。")
            self._refresh_measure_combo()
            self._redraw()
            self.root.title(f"MusicXML 切割 JSON 編輯器 — {json_path.name}")
            suffix = "（由 MIDI 推算小節資料）" if inferred else ""
            self.status_var.set(
                f"{json_path.name}：{len(self.measures)} 個播放小節，{len(self.split_points)} 個切割點{suffix}。"
            )
        except Exception as exc:
            messagebox.showerror("載入失敗", str(exc), parent=self.root)

    @staticmethod
    def _normalize_measures(measures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for position, original in enumerate(measures, start=1):
            item = dict(original)
            item["playback_index"] = int(item.get("playback_index", position))
            if "start_s" not in item:
                item["start_s"] = float(item.get("start_ms", 0)) / 1000
            if "end_s" not in item:
                item["end_s"] = float(item.get("end_ms", 0)) / 1000
            item["start_s"] = float(item["start_s"])
            item["end_s"] = float(item["end_s"])
            item.setdefault("start_ms", round(item["start_s"] * 1000))
            item.setdefault("end_ms", round(item["end_s"] * 1000))
            item.setdefault("lyrics", "")
            item.setdefault("measure", item["playback_index"])
            item.setdefault("lyrics_verse", 1)
            normalized.append(item)
        normalized.sort(key=lambda item: item["playback_index"])
        # The editor uses contiguous playback positions as boundary identities.
        for position, item in enumerate(normalized, start=1):
            item["playback_index"] = position
        return normalized

    @staticmethod
    def _initial_split_points(payload: Dict[str, Any], measures: List[Dict[str, Any]]) -> List[int]:
        count = len(measures)
        raw = payload.get("split_points")
        points: List[int] = []
        if isinstance(raw, list):
            for point in raw:
                if isinstance(point, dict):
                    point = point.get("after_playback_index", point.get("after_measure"))
                try:
                    value = int(point)
                except (TypeError, ValueError):
                    continue
                if 1 <= value < count and value not in points:
                    points.append(value)
        elif isinstance(payload.get("segments"), list):
            for segment in payload["segments"][:-1]:
                end_ms = segment.get("end_ms")
                if end_ms is None:
                    continue
                nearest = min(
                    range(1, count),
                    key=lambda index: abs(measures[index - 1]["end_ms"] - float(end_ms)),
                    default=0,
                )
                if nearest and nearest not in points:
                    points.append(nearest)
        return sorted(points)

    def _refresh_measure_combo(self) -> None:
        values = []
        for measure in self.measures:
            measure_no = measure.get("measure", measure["playback_index"])
            values.append(
                f"播放第 {measure['playback_index']} 次｜樂譜第 {measure_no} 小節｜"
                f"{measure['start_s']:.2f}–{measure['end_s']:.2f}s"
            )
        self.measure_combo.configure(values=values)
        if values:
            self.selected_measure = min(self.selected_measure, len(values) - 1)
            self.measure_combo.current(self.selected_measure)

    def _columns_for_width(self, viewport_width: Optional[int] = None) -> int:
        width = viewport_width or self.canvas.winfo_width()
        return max(1, (max(1, width) - 2 * LEFT) // self.measure_width)

    def _canvas_configure(self, event) -> None:
        if event.width != self.canvas_width:
            self.canvas_width = event.width
            if self.measures:
                self._redraw()

    def _redraw(self) -> None:
        self.canvas.delete("all")
        viewport_width = max(1, self.canvas.winfo_width())
        self.measure_columns = self._columns_for_width(viewport_width)
        if not self.measures:
            self.canvas.configure(scrollregion=(0, 0, viewport_width, CANVAS_HEIGHT))
            return

        row_count = (len(self.measures) + self.measure_columns - 1) // self.measure_columns
        content_height = max(self.canvas.winfo_height(), row_count * ROW_HEIGHT)
        self.canvas.configure(scrollregion=(0, 0, viewport_width, content_height))

        positions = []
        for position, measure in enumerate(self.measures):
            row, column = divmod(position, self.measure_columns)
            row_y = row * ROW_HEIGHT
            x0 = LEFT + column * self.measure_width
            x1 = x0 + self.measure_width
            positions.append((row, column, x0, row_y))
            self.canvas.create_text(
                LEFT, row_y + 8, text=f"播放時間軸 · 第 {row + 1} 行", anchor="nw",
                fill=COLORS["muted"], font=(self.ui_font_family, 9),
            )
            fill = COLORS["cell_a"] if position % 2 == 0 else COLORS["cell_b"]
            if position == self.selected_measure:
                fill = COLORS["selected_cell"]
            self.canvas.create_rectangle(x0, row_y + BAR_TOP, x1, row_y + BAR_BOTTOM,
                                         fill=fill, outline=COLORS["grid"], width=1)
            self.canvas.create_text(
                x0 + self.measure_width / 2, row_y + 38,
                text=f"第 {measure.get('measure', position + 1)} 小節 · 播放 {position + 1}",
                anchor="center", fill=COLORS["accent"], font=(self.ui_font_family, 10, "bold"),
            )
            lyrics = str(measure.get("lyrics", "")).strip() or "（無歌詞）"
            self.canvas.create_text(
                x0 + self.measure_width / 2, row_y + 105, text=lyrics,
                anchor="center", justify="center", width=self.measure_width - 16,
                fill=COLORS["text"], font=(self.ui_font_family, 11),
            )
            self.canvas.create_text(
                x0 + self.measure_width / 2, row_y + 180,
                text=f"{float(measure['start_s']):.2f}s – {float(measure['end_s']):.2f}s",
                anchor="center", fill=COLORS["muted"], font=(self.ui_font_family, 9),
            )

        first_row_y = positions[0][3]
        self.canvas.create_line(LEFT, first_row_y + BAR_TOP, LEFT, first_row_y + BAR_BOTTOM,
                                fill=COLORS["accent"], width=2)
        last_row, last_column, _last_x, last_row_y = positions[-1]
        end_x = LEFT + (last_column + 1) * self.measure_width
        self.canvas.create_line(end_x, last_row_y + BAR_TOP, end_x, last_row_y + BAR_BOTTOM,
                                fill=COLORS["accent"], width=2)

        previous_end_s = float(self.measures[0]["start_s"])
        for ordinal, point in enumerate(sorted(self.split_points), start=1):
            point_end_s = float(self.measures[point - 1]["end_s"])
            duration_s = max(0.0, point_end_s - previous_end_s)
            previous_end_s = point_end_s
            row, column, _x0, row_y = positions[point - 1]
            x = LEFT + (column + 1) * self.measure_width
            selected = point == self.selected_split
            color = COLORS["cut_selected"] if selected else COLORS["cut"]
            self.canvas.create_line(x, row_y + BAR_TOP, x, row_y + BAR_BOTTOM, fill=color, width=3)
            self.canvas.create_polygon(
                x - 8, row_y + BAR_TOP, x + 8, row_y + BAR_TOP, x, row_y + BAR_TOP + 13,
                fill=color, outline=COLORS["text"], width=1,
            )
            label_y = row_y + BAR_BOTTOM + 16 + ((ordinal - 1) % 2) * 34
            self.canvas.create_text(
                x, label_y, text=f"切割點 {ordinal}\n本段 {duration_s:.2f} 秒",
                anchor="n", justify="center", fill=color,
                font=(self.ui_font_family, 9, "bold" if selected else "normal"),
            )

        self.canvas.create_text(LEFT, first_row_y + BAR_BOTTOM + 78, text="起點",
                                anchor="nw", fill=COLORS["accent"])
        final_duration_s = max(0.0, float(self.measures[-1]["end_s"]) - previous_end_s)
        self.canvas.create_text(
            end_x, last_row_y + BAR_BOTTOM + 78,
            text=f"結尾段\n本段 {final_duration_s:.2f} 秒",
            anchor="ne", justify="right", fill=COLORS["accent"],
            font=(self.ui_font_family, 9, "bold"),
        )

    def _canvas_press(self, event) -> None:
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        for point in self.split_points:
            row, column = divmod(point - 1, self.measure_columns)
            boundary_x = LEFT + (column + 1) * self.measure_width
            row_y = row * ROW_HEIGHT
            if (abs(x - boundary_x) <= 12
                    and row_y + BAR_TOP <= y <= row_y + BAR_BOTTOM + 64):
                self.selected_split = point
                self.dragging_split = point
                self._redraw()
                return

        row = max(0, int(y // ROW_HEIGHT))
        column = int((x - LEFT) // self.measure_width)
        index = row * self.measure_columns + column
        if 0 <= column < self.measure_columns and 0 <= index < len(self.measures):
            self.selected_measure = index
            self.measure_combo.current(index)
            self.selected_split = None
            self._redraw()

    def _canvas_drag(self, event) -> None:
        if self.dragging_split is None:
            return
        viewport_height = self.canvas.winfo_height()
        if event.y < 18:
            self.canvas.yview_scroll(-1, "units")
        elif event.y > viewport_height - 18:
            self.canvas.yview_scroll(1, "units")
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        row = max(0, int(y // ROW_HEIGHT))
        column = round((x - LEFT) / self.measure_width)
        column = max(0, min(self.measure_columns, column))
        target = row * self.measure_columns + column
        target = max(1, min(len(self.measures) - 1, target))
        others = [point for point in self.split_points if point != self.dragging_split]
        if target in others:
            return
        self.split_points = sorted(others + [target])
        self.dragging_split = target
        self.selected_split = target
        self._redraw()

    def _zoom_timeline(self, event):
        if not self.measures:
            return "break"
        old_width = self.measure_width
        old_columns = self.measure_columns
        pointer_y = self.canvas.canvasy(event.y)
        pointer_x = self.canvas.canvasx(event.x)
        old_row = max(0, int(pointer_y // ROW_HEIGHT))
        old_column = max(0, int((pointer_x - LEFT) // old_width))
        anchor_index = min(len(self.measures) - 1, old_row * old_columns + old_column)
        local_row_y = pointer_y % ROW_HEIGHT
        factor = 1.18 if event.delta > 0 else (1 / 1.18)
        new_width = max(100, min(360, round(old_width * factor)))
        if new_width == old_width:
            return "break"

        self.measure_width = new_width
        self._redraw()
        self.canvas.update_idletasks()
        new_row = anchor_index // self.measure_columns
        anchor_y = new_row * ROW_HEIGHT + local_row_y
        content_height = max(self.canvas.winfo_height(),
                             ((len(self.measures) + self.measure_columns - 1) // self.measure_columns)
                             * ROW_HEIGHT)
        desired_y = max(0, min(content_height - self.canvas.winfo_height(), anchor_y - event.y))
        self.canvas.yview_moveto(desired_y / max(1, content_height))
        self.status_var.set(f"時間軸縮放：每小節 {new_width}px（Ctrl+滾輪可調整）")
        return "break"

    def _scroll_timeline(self, event):
        # Ctrl+wheel is reserved for zooming; plain wheel scrolls like a web page.
        if event.state & 0x0004:
            return "break"
        notches = int(event.delta / 120)
        if notches == 0 and event.delta:
            notches = 1 if event.delta > 0 else -1
        self.canvas.yview_scroll(-3 * notches, "units")
        return "break"

    def _canvas_release(self, _event) -> None:
        self.dragging_split = None

    def _combo_measure_selected(self, _event) -> None:
        if self.measure_combo.current() >= 0:
            self.selected_measure = self.measure_combo.current()
            self._redraw()

    def add_split(self) -> None:
        point = self.selected_measure + 1
        if point < 1 or point >= len(self.measures):
            self.status_var.set("只能在兩個小節之間新增切割點。")
            return
        if point not in self.split_points:
            self.split_points.append(point)
            self.split_points.sort()
        self.selected_split = point
        self._redraw()
        self.status_var.set(f"已選取第 {point} 小節末的切割點；儲存後寫入 JSON。")

    def remove_split(self) -> None:
        if self.selected_split is None:
            self.status_var.set("請先點選紅色切割線，再刪除。")
            return
        self.split_points = [point for point in self.split_points if point != self.selected_split]
        self.status_var.set(f"已刪除第 {self.selected_split} 小節末的切割點；儲存後寫入 JSON。")
        self.selected_split = None
        self._redraw()

    def choose_midi(self) -> None:
        initial_dir = str(self.json_path.parent) if self.json_path else None
        path = filedialog.askopenfilename(
            title="選擇對應 MIDI 檔",
            initialdir=initial_dir,
            filetypes=[("MIDI", "*.mid *.midi"), ("所有檔案", "*.*")],
        )
        if path:
            try:
                self.player.load(path)
                self.midi_path = Path(path).resolve()
                self.player_status_var.set(f"MIDI：{self.midi_path.name}")
            except Exception as exc:
                messagebox.showerror("MIDI 載入失敗", str(exc), parent=self.root)

    def play_measure(self) -> None:
        if not self.measures:
            return
        try:
            index = self.measure_combo.current()
            if index < 0:
                index = self.selected_measure
            self.player.play_from(self.measures, index)
            self.play_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.player_status_var.set(f"播放中：第 {index + 1} 小節起")
            self._poll_playback()
        except Exception as exc:
            messagebox.showerror("無法播放 MIDI", str(exc), parent=self.root)

    def _poll_playback(self) -> None:
        current_seconds = self.player.current_song_seconds()
        if current_seconds is not None:
            for index, measure in enumerate(self.measures):
                if float(measure["start_s"]) <= current_seconds < float(measure["end_s"]):
                    if index != self.selected_measure:
                        self.selected_measure = index
                        self.measure_combo.current(index)
                        self._redraw()
                    measure_no = measure.get("measure", index + 1)
                    self.player_status_var.set(
                        f"播放中：第 {measure_no} 小節（播放第 {index + 1} 次）"
                    )
                    break
        if self.player.error:
            error = self.player.error
            self.player.error = None
            self._set_playback_stopped()
            messagebox.showerror("MIDI 播放錯誤", error, parent=self.root)
        elif self.player.thread and self.player.thread.is_alive():
            self.root.after(100, self._poll_playback)
        else:
            self._set_playback_stopped()

    def _set_playback_stopped(self) -> None:
        if not self.root.winfo_exists():
            return
        self.player.stop()
        self.play_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self.midi_path:
            self.player_status_var.set(f"MIDI：{self.midi_path.name}")

    def stop_playback(self) -> None:
        self.player.stop()
        self._set_playback_stopped()

    def _payload_for_save(self) -> Dict[str, Any]:
        payload = dict(self.payload)
        payload["schema_version"] = 2
        payload["measures"] = self.measures
        payload["split_points"] = sorted(self.split_points)
        if self.midi_path:
            destination_dir = self.json_path.parent if self.json_path else self.midi_path.parent
            try:
                payload["midi"] = os.path.relpath(self.midi_path, destination_dir)
            except ValueError:
                payload["midi"] = str(self.midi_path)

        boundaries = sorted(self.split_points) + [len(self.measures)]
        original_segments = payload.get("segments", [])
        segments = []
        first_measure_index = 0
        for segment_index, last_measure_index in enumerate(boundaries):
            if last_measure_index <= first_measure_index:
                continue
            first = self.measures[first_measure_index]
            last = self.measures[last_measure_index - 1]
            segment = dict(original_segments[segment_index]) if segment_index < len(original_segments) else {}
            segment.update({
                "seg": len(segments) + 1,
                "start_s": round(float(first["start_s"]), 3),
                "end_s": round(float(last["end_s"]), 3),
                "start_ms": int(first.get("start_ms", round(float(first["start_s"]) * 1000))),
                "end_ms": int(last.get("end_ms", round(float(last["end_s"]) * 1000))),
                "lyrics_verse": first.get("lyrics_verse", segment.get("lyrics_verse", 1)),
                "start_playback_measure": first_measure_index + 1,
                "end_playback_measure": last_measure_index,
            })
            segments.append(segment)
            first_measure_index = last_measure_index
        payload["segments"] = segments
        return payload

    def save(self) -> None:
        if not self.json_path:
            self.save_as()
            return
        self._write_json(self.json_path)

    def save_as(self) -> None:
        path = filedialog.asksaveasfilename(
            title="另存切割 JSON",
            initialdir=str(self.json_path.parent) if self.json_path else None,
            initialfile=self.json_path.name if self.json_path else "song_SoulX.json",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")],
        )
        if path:
            self._write_json(Path(path).resolve())

    def _write_json(self, path: Path) -> None:
        try:
            payload = self._payload_for_save()
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
            self.payload = payload
            self.json_path = path
            self.root.title(f"MusicXML 切割 JSON 編輯器 — {path.name}")
            self.status_var.set(f"已儲存：{path}（{len(self.split_points)} 個切割點）")
        except Exception as exc:
            messagebox.showerror("儲存失敗", str(exc), parent=self.root)

    def close(self) -> None:
        self.player.close()
        self.root.destroy()


def main() -> None:
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    path = sys.argv[1] if len(sys.argv) > 1 else None
    SplitJsonEditor(root, path)
    root.mainloop()


if __name__ == "__main__":
    main()
