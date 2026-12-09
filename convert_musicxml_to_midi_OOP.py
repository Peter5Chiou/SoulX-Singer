#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MusicXML to MIDI & Repeat Analysis Converter (OOP Architecture)"""

from __future__ import annotations
import math
import os
import sys
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Any

import music21
from mido import MidiFile, MidiTrack, MetaMessage, Message
import tkinter as tk
from tkinter import ttk, messagebox, filedialog


# 調號名稱對照表: {基準拍號(含升降記號數, fifths/sharps) + 大小調} -> MIDI key_signature 字串
# 與 mido 的 _key_signature_decode 對照表一致 ('Em', 'C', 'Am', 'G' 等)
_KEY_BY_SHARPS = {
    'major': {
         0: 'C',  1: 'G',  2: 'D',  3: 'A',  4: 'E',  5: 'B',  6: 'F#',  7: 'C#',
        -1: 'F', -2: 'Bb', -3: 'Eb', -4: 'Ab', -5: 'Db', -6: 'Gb', -7: 'Cb',
    },
    'minor': {
         0: 'Am',  1: 'Em',  2: 'Bm',  3: 'F#m',  4: 'C#m',  5: 'G#m',  6: 'D#m',  7: 'A#m',
        -1: 'Dm', -2: 'Gm', -3: 'Cm', -4: 'Fm', -5: 'Bbm', -6: 'Ebm', -7: 'Abm',
    },
}


# ==============================================================================
# 1. 領域模型 (Domain Models / Data Transfer Objects)
# ==============================================================================

@dataclass
class LyricProcessor:
    """負責處理歌詞文字清洗與對齊之公用工具"""

    @staticmethod
    def clean(text: Optional[str]) -> str:
        """只保留文字（字母/漢字），移除數字、標點符號與空白。"""
        return ''.join(ch for ch in (text or '') if ch.isalpha())

    @classmethod
    def map_by_verse(cls, lyrics: List[music21.note.Lyric]) -> Dict[int, str]:
        """將 music21 的 Lyric 物件清單轉為 {段落編號: 歌詞}，避免延伸音節覆蓋真實文字。

        MusicXML 有時用 <syllabic>begin/middle/end</syllabic> 取代連字號。
        這裡把 begin/middle 的音節補上結尾 '-'，讓下游 G2P 能還原完整單字。
        """
        mapping: Dict[int, str] = {}
        for lyr in lyrics:
            num = lyr.number
            txt = cls.clean(lyr.text)
            if txt and getattr(lyr, 'syllabic', None) in ('begin', 'middle'):
                txt += '-'
            if num not in mapping or (txt and not mapping[num]):
                mapping[num] = txt
        return mapping

    @classmethod
    def lyrics_conflict(cls, prev, el) -> bool:
        """判斷兩個以 tie 相連的音符是否帶有不同歌詞。

        同音高且相連的音符若歌詞不同（例如 "gin" 與 "ia"），代表它們是
        不同音節而非同一個音的延音，不應合併，否則後面的音節會被丟掉。
        """
        prev_map = cls.map_by_verse(prev.lyrics) if prev.lyrics else {}
        el_map = cls.map_by_verse(el.lyrics) if el.lyrics else {}
        for num, txt in el_map.items():
            prev_txt = prev_map.get(num)
            if txt and prev_txt and txt.rstrip('-') != prev_txt.rstrip('-'):
                return True
        return False


@dataclass
class NoteEvent:
    """樂譜中最原始的音符/休止符事件（尚未展開反覆）"""
    pitch: Optional[int]                 # MIDI 音高 (0-127)，若為 None 代表休止符
    quarter_length: float                # 時值（四分音符為單位）
    lyrics: Dict[int, str] = field(default_factory=dict)  # {verse_number: text}
    measure_number: Optional[int] = None
    # 延音合併後仍保留各個小節內的時值與歌詞，供編輯器精確還原小節邊界。
    measure_fragments: List[Tuple[Optional[int], float, Dict[int, str]]] = field(default_factory=list)

    @property
    def is_rest(self) -> bool:
        return self.pitch is None


@dataclass
class ExpandedNote:
    """按照演奏順序展開後的單一音符事件"""
    pitch: Optional[int]
    quarter_length: float
    lyric_text: str
    measure_number: Optional[int]
    verse_number: int
    is_refrain: bool
    measure_fragments: List[Tuple[Optional[int], float, Dict[int, str]]] = field(default_factory=list)

    @property
    def is_rest(self) -> bool:
        return self.pitch is None


@dataclass
class RepeatMarker:
    """反覆記號或跳躍標籤資訊"""
    measure: int
    direction: str
    end_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'measure': self.measure,
            'direction': self.direction,
            'end_s': round(self.end_s, 3)
        }


@dataclass
class Ending:
    """MusicXML 的房子反覆範圍（支援單一編號如 1 或多重編號如 1,2,3）"""
    numbers: List[int]
    start_measure: int
    end_measure: int

    @property
    def number(self) -> int:
        return self.numbers[0] if self.numbers else 1


def parse_endings(xml_path: str) -> List[Ending]:
    """從 MusicXML 原始檔解析 <ending> 的起訖小節。

    music21 會忽略 <ending> 元素，因此這裡直接讀 XML。支援有/無 namespace
    的 MusicXML，並支援逗號分隔的多重房子編號（例如 number="1,2,3"）。
    """
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError):
        return []

    ns = ''
    if root.tag.startswith('{'):
        ns = root.tag.split('}')[0] + '}'

    ranges: Dict[Tuple[int, ...], Dict[str, int]] = {}
    for measure in root.iter(f'{ns}measure'):
        try:
            m_num = int(measure.get('number'))
        except (TypeError, ValueError):
            continue
        for ending in measure.iter(f'{ns}ending'):
            raw_num = ending.get('number', '1')
            nums = tuple(int(x.strip()) for x in raw_num.split(',') if x.strip().isdigit())
            if not nums:
                nums = (1,)
            typ = ending.get('type', '')
            if typ == 'start':
                ranges.setdefault(nums, {})['start'] = m_num
            elif typ in ('stop', 'discontinue'):
                ranges.setdefault(nums, {})['end'] = m_num

    endings: List[Ending] = []
    for nums, rng in sorted(ranges.items(), key=lambda item: item[0][0]):
        if 'start' in rng and 'end' in rng:
            endings.append(Ending(list(nums), rng['start'], rng['end']))
    return endings


@dataclass
class NavigationInfo:
    """樂曲導航結構 (如 D.S. al Fine / D.C. al Fine)"""
    nav_type: str
    segno_m: int
    fine_m: int
    jump_m: int


@dataclass
class Segment:
    """JSON 輸出的分段資訊"""
    seg: int
    start_s: float
    end_s: float
    start_ms: int
    end_ms: int
    lyrics_verse: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            'seg': self.seg,
            'start_s': round(self.start_s, 3),
            'end_s': round(self.end_s, 3),
            'start_ms': self.start_ms,
            'end_ms': self.end_ms,
            'lyrics_verse': self.lyrics_verse,
        }


@dataclass
class ScoreMetadata:
    """樂譜整體資訊（速度、拍號與弱起拍）"""
    bpm: int = 120
    time_signature_num: int = 4
    time_signature_den: int = 4
    pickup_beats: float = 0.0  # 弱起小節拍數 (quarterLength)，非弱起樂曲為 0.0
    last_bar_beats: float = 0.0  # 最後一小節實際拍數，若為滿小節則為 0.0
    
    @property
    def second_per_beat(self) -> float:
        return 60.0 / self.bpm


# ==============================================================================
# 2. 樂譜解析層 (Parser Layer)
# ==============================================================================

class MusicXmlParser:
    """負責透過 music21 解析 MusicXML，提取拍號、速度與連續音符（合併 Tie）"""

    def __init__(self, xml_path: str):
        self.xml_path = xml_path
        self._score = music21.converter.parse(xml_path)

    def get_parts(self) -> Dict[str, music21.stream.Part]:
        """取得所有聲部，格式為 {聲部名稱: Part 物件}"""
        parts_dict: Dict[str, music21.stream.Part] = {}
        for p in self._score.parts:
            name = p.partName if p.partName else f"Track - {p.id}"
            parts_dict[name] = p
        return parts_dict

    def extract_metadata(self, part: music21.stream.Part) -> ScoreMetadata:
          """解析指定聲部的 BPM、主拍號、弱起拍與結尾小節時值"""
          bpm = 120
          try:
            tempo_marks = (
                self._score.recurse().getElementsByClass(
                    music21.tempo.MetronomeMark
                )
            )
            if tempo_marks:
              mark = tempo_marks[0]
              if hasattr(mark, 'getQuarterBPM'):
                bpm = int(round(mark.getQuarterBPM()))
              elif hasattr(mark, '_number') and mark._number is not None:
                bpm = int(mark._number)
              elif hasattr(mark, 'bpm'):
                bpm = int(mark.bpm)
          except Exception as e:
            print(f'[Warn] BPM 解析失敗，使用預設值 120: {e}')

          num, den = 4, 4
          try:
            ts_list = list(
                part.recurse().getElementsByClass(music21.meter.TimeSignature)
            )
            if ts_list:
              num = ts_list[0].numerator
              den = ts_list[0].denominator
          except Exception as e:
            print(f'[Warn] 拍號讀取失敗，使用預設值 4/4: {e}')

          pickup_beats = 0.0
          last_bar_beats = 0.0
          measures = list(part.getElementsByClass(music21.stream.Measure))
          bar_dur = float(num * (4.0 / den))  # 滿小節拍數（quarterLength）

          if measures:
            # 1. 檢測第一小節（弱起）
            first_m = measures[0]
            first_dur = sum(
                float(el.duration.quarterLength)
                for el in first_m.notesAndRests
                if el.duration.quarterLength > 0
            )
            if 0 < first_dur < bar_dur:
              pickup_beats = first_dur

            # 2. 檢測最後一小節（結尾不完整小節）
            last_m = measures[-1]
            last_dur = sum(
                float(el.duration.quarterLength)
                for el in last_m.notesAndRests
                if el.duration.quarterLength > 0
            )
            if 0 < last_dur < bar_dur:
              last_bar_beats = last_dur  # 例如 3/4 拍只有 2 拍，last_bar_beats = 2.0

          return ScoreMetadata(
              bpm=bpm,
              time_signature_num=num,
              time_signature_den=den,
              pickup_beats=pickup_beats,
              last_bar_beats=last_bar_beats,
          )

    def extract_key_signature(self, part: music21.stream.Part) -> Optional[str]:
        """解析指定聲部第一個調號，回傳 MIDI 可用的調號名稱 (如 'Em', 'C')。

        若樂譜明確標示 <mode>（如 minor），會轉為對應的小調名稱；否則以同升降記號的
        大調處理。找不到調號或無法對應時回傳 None。
        """
        try:
            for ks in part.recurse().getElementsByClass(music21.key.KeySignature):
                sharps = getattr(ks, 'sharps', None)
                if sharps is None:
                    continue
                mode = str(getattr(ks, 'mode', None) or 'major').lower()
                mode = 'minor' if mode in ('minor', 'aeolian') else 'major'
                key_name = _KEY_BY_SHARPS[mode].get(int(sharps))
                if key_name is not None:
                    return key_name
        except Exception as e:
            print(f'[Warn] 調號解析失敗: {e}')
        return None

    def parse_note_events(self, part: music21.stream.Part) -> List[NoteEvent]:
        """提取連續音符與休止符，保留 MuseScore 式弱起（直接從真實音符開始），並合併延音 (Tie)"""
        notes_list: List[NoteEvent] = []

        all_elements = part.flatten().notesAndRests
        valid_elements = [
            e for e in all_elements
            if isinstance(e, (music21.note.Note, music21.note.Rest)) and e.duration.quarterLength > 0
        ]
        valid_elements.sort(key=lambda e: e.offset)

        if not valid_elements:
            return []

        cur_pitch: Optional[int] = None
        cur_dur: float = 0.0
        cur_lyrics_raw: List[music21.note.Lyric] = []
        cur_m_num = getattr(valid_elements[0], 'measureNumber', None)
        cur_fragments = []

        def flush():
            nonlocal cur_pitch, cur_dur, cur_lyrics_raw, cur_m_num, cur_fragments
            if cur_dur > 0:
                notes_list.append(
                    NoteEvent(
                        pitch=cur_pitch,
                        quarter_length=cur_dur,
                        lyrics=LyricProcessor.map_by_verse(cur_lyrics_raw),
                        measure_number=cur_m_num,
                        measure_fragments=cur_fragments,
                    )
                )
            cur_pitch, cur_dur, cur_lyrics_raw = None, 0.0, []
            cur_fragments = []

        for i, el in enumerate(valid_elements):
            m_num = getattr(el, 'measureNumber', None)
            is_tie = False

            if i > 0:
                prev = valid_elements[i - 1]
                if isinstance(el, music21.note.Note) and isinstance(prev, music21.note.Note):
                    same_pitch = (el.pitch == prev.pitch)
                    contiguous = (abs(float(el.offset) - float(prev.offset + prev.duration.quarterLength)) < 1e-4)

                    if same_pitch and contiguous:
                        el_tie = getattr(el.tie, 'type', None)
                        prev_tie = getattr(prev.tie, 'type', None)
                        if (el_tie in ('stop', 'continue') or prev_tie in ('start', 'continue'))                                 and not LyricProcessor.lyrics_conflict(prev, el):
                            is_tie = True

            if isinstance(el, music21.note.Rest):
                flush()
                notes_list.append(
                    NoteEvent(
                        pitch=None,
                        quarter_length=float(el.duration.quarterLength),
                        lyrics={},
                        measure_number=m_num,
                        measure_fragments=[(m_num, float(el.duration.quarterLength), {})],
                    )
                )
            elif is_tie:
                cur_dur += float(el.duration.quarterLength)
                cur_fragments.append((m_num, float(el.duration.quarterLength), LyricProcessor.map_by_verse(el.lyrics)))
                if el.lyrics:
                    cur_lyrics_raw.extend(el.lyrics)
            else:
                flush()
                cur_pitch = el.pitch.midi
                cur_dur = float(el.duration.quarterLength)
                cur_lyrics_raw = list(el.lyrics) if el.lyrics else []
                cur_m_num = m_num
                cur_fragments = [(m_num, cur_dur, LyricProcessor.map_by_verse(cur_lyrics_raw))]

        flush()
        return notes_list


# ==============================================================================
# 3. 樂曲反覆與導航分析層 (Repeat & Navigation Analysis)
# ==============================================================================

class RepeatAnalyzer:
    """分析小節線與記號（反覆記號、Segno、Fine、D.S. al Fine、D.C. al Fine）"""

    def __init__(self, part: music21.stream.Part, second_per_beat: float):
        self.part = part
        self.second_per_beat = second_per_beat

    def analyze(self) -> Tuple[List[RepeatMarker], bool, Optional[NavigationInfo]]:
        markers: List[RepeatMarker] = []
        complex_found = False

        ds_m, dc_m, fine_m, segno_m = None, None, None, 1

        # A bare "Coda" text label is only a section marker.  It becomes a
        # navigation structure only when there is an actual "To Coda" jump.
        has_to_coda = any(
            'to coda' in str(getattr(el, 'text', '') or getattr(el, 'content', '')).lower()
            for m in self.part.getElementsByClass(music21.stream.Measure)
            for el in m.recurse()
        )

        for m in self.part.getElementsByClass(music21.stream.Measure):
            m_num = int(m.number)
            m_offset_s = round(float(m.offset) * self.second_per_beat, 3)

            # 檢測表達式記號 (Expressions)
            for el in m.recurse():
                text_val = str(getattr(el, 'text', '') or getattr(el, 'name', '') or getattr(el, 'content', '')).strip().lower()

                if isinstance(el, music21.repeat.DalSegnoAlFine) or any(k in text_val for k in ('dal segno al fine', 'd.s. al fine', 'd.s.al fine')):
                    ds_m = m_num
                    markers.append(RepeatMarker(m_num, 'd.s. al fine', m_offset_s))
                elif isinstance(el, music21.repeat.DaCapoAlFine) or any(k in text_val for k in ('da capo al fine', 'd.c. al fine', 'd.c.al fine')):
                    dc_m = m_num
                    markers.append(RepeatMarker(m_num, 'd.c. al fine', m_offset_s))
                elif isinstance(el, music21.repeat.Fine) or text_val == 'fine':
                    fine_m = m_num
                    markers.append(RepeatMarker(m_num, 'fine', m_offset_s))
                elif isinstance(el, music21.repeat.Segno) or text_val == 'segno':
                    segno_m = m_num
                    markers.append(RepeatMarker(m_num, 'segno', m_offset_s))
                elif isinstance(el, music21.repeat.Coda):
                    if has_to_coda:
                        complex_found = True
                elif isinstance(el, music21.repeat.RepeatExpression):
                    complex_found = True

            # 檢測反覆小節線 (Barlines)
            for bl in (getattr(m, 'leftBarline', None), getattr(m, 'rightBarline', None)):
                if bl is None:
                    continue
                reps = []
                if isinstance(bl, music21.bar.Repeat):
                    reps.append(bl)
                elif hasattr(bl, 'repeat') and getattr(bl, 'repeat'):
                    rep = getattr(bl, 'repeat')
                    reps.extend(rep if isinstance(rep, (list, tuple)) else [rep])

                for r in reps:
                    d = getattr(r, 'direction', None)
                    d = {'start': 'forward', 'end': 'backward', 'start-end': 'forward-backward'}.get(d, d)
                    dirs = ['forward', 'backward'] if d == 'forward-backward' else ([d] if isinstance(d, str) else [])
                    for direction in dirs:
                        markers.append(RepeatMarker(m_num, direction, m_offset_s))

        nav_info = None
        if ds_m is not None and fine_m is not None:
            nav_info = NavigationInfo(nav_type='ds_al_fine', segno_m=segno_m, fine_m=fine_m, jump_m=ds_m)
        elif dc_m is not None and fine_m is not None:
            nav_info = NavigationInfo(nav_type='dc_al_fine', segno_m=1, fine_m=fine_m, jump_m=dc_m)

        return markers, complex_found, nav_info


# ==============================================================================
# 4. 演出順序展開層 (Playback Sequence Expander)
# ==============================================================================

class PlaybackExpander:
    """將音符依主副歌、反覆跳躍標籤展開為線性播放順序"""

    def __init__(self, notes: List[NoteEvent], second_per_beat: float):
        self.notes = notes
        self.second_per_beat = second_per_beat

    def _get_active_verses(self) -> List[int]:
        """計算總共存在且有歌詞的段落號碼 (Verse Numbers)"""
        max_verse = 1
        for n in self.notes:
            for v_num in n.lyrics.keys():
                if isinstance(v_num, int) and v_num > max_verse:
                    max_verse = v_num

        active_verses = [
            v for v in range(1, max_verse + 1)
            if any(n.lyrics.get(v, "") for n in self.notes)
        ]
        return active_verses or [1]

    def expand(self, markers: List[RepeatMarker], complex_found: bool,
               nav_info: Optional[NavigationInfo],
               endings: Optional[List[Ending]] = None) -> Tuple[List[Segment], List[ExpandedNote]]:
        verse_order = self._get_active_verses()
        segments: List[Segment] = []
        expanded_notes: List[ExpandedNote] = []

        if nav_info and nav_info.nav_type in ('ds_al_fine', 'dc_al_fine'):
            # --- 情況 A: D.S. 或 D.C. al Fine 導航結構 ---
            segno_m = nav_info.segno_m
            fine_m = nav_info.fine_m
            jump_m = nav_info.jump_m

            refrain_notes = [n for n in self.notes if n.measure_number and segno_m <= n.measure_number <= fine_m]
            verse_body_notes = [n for n in self.notes if n.measure_number and fine_m < n.measure_number <= jump_m]
            outro_notes = [n for n in self.notes if n.measure_number and n.measure_number > jump_m]

            current_time_s = 0.0
            for idx, v in enumerate(verse_order):
                seg_start_s = current_time_s

                # Intro Refrain (第一段開頭若有副歌先唱一次)
                if idx == 0 and refrain_notes:
                    for n in refrain_notes:
                        expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(1, ""), n.measure_number, 1, True, n.measure_fragments))
                        current_time_s += n.quarter_length * self.second_per_beat

                # 主歌
                for n in verse_body_notes:
                    expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(v, ""), n.measure_number, v, False, n.measure_fragments))
                    current_time_s += n.quarter_length * self.second_per_beat

                # 回副歌唱至 Fine
                for n in refrain_notes:
                    expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(1, ""), n.measure_number, 1, True, n.measure_fragments))
                    current_time_s += n.quarter_length * self.second_per_beat

                # 最後一段後的 Outro
                if idx == len(verse_order) - 1 and outro_notes:
                    for n in outro_notes:
                        expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(v, ""), n.measure_number, v, False, n.measure_fragments))
                        current_time_s += n.quarter_length * self.second_per_beat

                seg_end_s = current_time_s
                segments.append(Segment(
                    seg=idx + 1,
                    start_s=seg_start_s,
                    end_s=seg_end_s,
                    start_ms=int(round(seg_start_s * 1000)),
                    end_ms=int(round(seg_end_s * 1000)),
                    lyrics_verse=v
                ))

        elif (not complex_found) and any(mk.direction == 'forward' for mk in markers)                 and any(mk.direction == 'backward' for mk in markers)                 and any(1 in e.numbers for e in (endings or [])):
            # --- 情況 D: 標準反覆 + 單一或多重 endings (如 [1,2,3 ... :|| [4) ---
            forward_measures = [mk.measure for mk in markers if mk.direction == 'forward']
            backward_measures = [mk.measure for mk in markers if mk.direction == 'backward']
            fwd_m = min(forward_measures)
            bwd_m = max(backward_measures)
            max_m = max((n.measure_number for n in self.notes if n.measure_number is not None), default=bwd_m)

            # 找出總共需要執行幾輪（例如 endings 有 [1,2,3] 和 [4]，總輪數就是 4）
            all_ending_nums = [num for e in endings for num in e.numbers]
            total_passes = max(all_ending_nums) if all_ending_nums else 2

            # 主體共用的小節範圍（從反覆起點到第一個 ending 開始之前）
            first_ending_start = min(e.start_measure for e in endings)
            last_ending_end = max(e.end_measure for e in endings)

            def notes_in(start_m: int, end_m: int) -> List[NoteEvent]:
                if start_m > end_m:
                    return []
                return [n for n in self.notes if n.measure_number is not None and start_m <= n.measure_number <= end_m]

            current_time_s = 0.0

            def append_notes(note_list: List[NoteEvent], verse: int):
                nonlocal current_time_s
                for n in note_list:
                    text = n.lyrics.get(verse, "")
                    if not text and verse != 1:
                        text = n.lyrics.get(1, "")
                    expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, text, n.measure_number, verse, False, n.measure_fragments))
                    current_time_s += n.quarter_length * self.second_per_beat

            for pass_num in range(1, total_passes + 1):
                st = current_time_s
                # 若該輪有對應的歌詞段（例如第 1~4 輪對應第 1~4 段歌詞），就套用該段；否則退回第 1 段
                current_verse = pass_num if pass_num in verse_order else 1

                # 1. 僅第 1 輪播放前奏 (Intro)
                if pass_num == 1 and fwd_m > 1:
                    append_notes(notes_in(1, fwd_m - 1), current_verse)

                # 2. 播放反覆區段的主體旋律
                append_notes(notes_in(fwd_m, first_ending_start - 1), current_verse)

                # 3. 尋找屬於這一輪 (pass_num) 的房子
                matching_ending = next((e for e in endings if pass_num in e.numbers), None)
                if matching_ending is not None:
                    append_notes(notes_in(matching_ending.start_measure, matching_ending.end_measure), current_verse)
                elif pass_num == total_passes:
                    # 若最後一輪沒有明確寫出最後一間房子（例如只有 [1,2,3 沒有 [4），直接接 bwd_m 之後的小節
                    append_notes(notes_in(bwd_m + 1, max_m), current_verse)

                # 4. 最後一輪結束後，接上所有房子之後的尾奏 (Outro)
                if pass_num == total_passes and last_ending_end < max_m:
                    append_notes(notes_in(last_ending_end + 1, max_m), current_verse)

                segments.append(Segment(
                    seg=pass_num,
                    start_s=st,
                    end_s=current_time_s,
                    start_ms=int(round(st * 1000)),
                    end_ms=int(round(current_time_s * 1000)),
                    lyrics_verse=current_verse
                ))

        elif complex_found or not any(mk.direction == 'backward' for mk in markers):
            # --- 情況 B: 複雜未支援結構 或 無反覆小節線 ---
            # 每個段落各跑一遍完整音符序列，並在每一遍的結束點建立切割邊界，
            # 供 webui 的 repeat-JSON 分段合成使用（切點對齊段落結束，而非等距 60 秒）。
            current_time_s = 0.0
            for idx, v in enumerate(verse_order):
                st = current_time_s

                for n in self.notes:
                    expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(v, ""), n.measure_number, v, False, n.measure_fragments))
                    current_time_s += n.quarter_length * self.second_per_beat

                en = current_time_s
                segments.append(Segment(
                    seg=idx + 1, start_s=st, end_s=en,
                    start_ms=int(round(st * 1000)), end_ms=int(round(en * 1000)),
                    lyrics_verse=v
                ))

        else:
            # --- 情況 C: 標準反覆小節線 (:||) ---
            backward_measures = [mk.measure for mk in markers if mk.direction == 'backward']
            repeat_end_m = max(backward_measures) if backward_measures else None
            current_time_s = 0.0

            for idx, v in enumerate(verse_order):
                is_last_verse = (idx == len(verse_order) - 1)
                st = current_time_s

                for n in self.notes:
                    if (not is_last_verse) and (repeat_end_m is not None) and (n.measure_number is not None) and (n.measure_number > repeat_end_m):
                        continue
                    expanded_notes.append(ExpandedNote(n.pitch, n.quarter_length, n.lyrics.get(v, ""), n.measure_number, v, False, n.measure_fragments))
                    current_time_s += n.quarter_length * self.second_per_beat

                en = current_time_s
                segments.append(Segment(
                    seg=idx + 1, start_s=st, end_s=en,
                    start_ms=int(round(st * 1000)), end_ms=int(round(en * 1000)),
                    lyrics_verse=v
                ))

        return segments, expanded_notes


# ==============================================================================
# 5. 輸出層 (Exporters)
# ==============================================================================

class MidiExporter:
    TICKS_PER_BEAT = 480

    @classmethod
    def _calc_time_sig(cls, beats_qlen: float, default_den: int) -> Tuple[int, int]:
        """依據四分音符時值換算拍號之分子與分母"""
        # 優先嘗試原曲的分母
        num = round(beats_qlen * (default_den / 4.0))
        if num >= 1 and abs(num / (default_den / 4.0) - beats_qlen) < 1e-3:
            return int(num), default_den
        # 嘗試分母為 4
        num = round(beats_qlen)
        if num >= 1 and abs(num - beats_qlen) < 1e-3:
            return int(num), 4
        # 嘗試分母為 8
        num = round(beats_qlen * 2)
        if num >= 1 and abs(num / 2.0 - beats_qlen) < 1e-3:
            return int(num), 8
        # 降級分母為 16
        num = round(beats_qlen * 4)
        return max(1, int(num)), 16

    @classmethod
    def export(cls, notes: List[ExpandedNote], metadata: ScoreMetadata, output_path: str,
               key_signature: str = None):
        mid = MidiFile(charset='utf-8')
        track = MidiTrack()
        mid.tracks.append(track)

        events: List[Tuple[int, int, Any]] = []

        # 1. 速度設定 (BPM)
        midi_tempo = int(60000000 / metadata.bpm)
        events.append((0, 0, MetaMessage('set_tempo', tempo=midi_tempo)))

        # 1b. 調號設定 (若來源樂譜有標示調號)
        if key_signature:
            events.append((0, 0, MetaMessage('key_signature', key=key_signature)))

        # 2. 拍號設定
        has_pickup = metadata.pickup_beats > 0
        pickup_ticks = int(round(metadata.pickup_beats * cls.TICKS_PER_BEAT)) if has_pickup else 0

        # 計算全曲總 ticks 與最後一小節開始的時間點 (ticks)
        total_ticks = sum(int(round(n.quarter_length * cls.TICKS_PER_BEAT)) for n in notes)
        has_short_last_bar = metadata.last_bar_beats > 0
        if has_short_last_bar:
            last_bar_start_ticks = total_ticks - int(round(metadata.last_bar_beats * cls.TICKS_PER_BEAT))
        else:
            last_bar_start_ticks = -1

        # 寫入開頭拍號 (弱起小節拍號 如 1/4，或主拍號 如 3/4)
        if has_pickup:
            p_num, p_den = cls._calc_time_sig(metadata.pickup_beats, metadata.time_signature_den)
            events.append((0, 0, MetaMessage('time_signature', numerator=p_num, denominator=p_den)))
            # 弱起結束後切回主拍號 (例如第 1 拍結束時切為 3/4)
            events.append((
                pickup_ticks,
                0,
                MetaMessage(
                    'time_signature',
                    numerator=metadata.time_signature_num,
                    denominator=metadata.time_signature_den,
                ),
            ))
        else:
            events.append((
                0,
                0,
                MetaMessage(
                    'time_signature',
                    numerator=metadata.time_signature_num,
                    denominator=metadata.time_signature_den,
                ),
            ))

        # 結尾不完整小節切換為結尾拍號 (例如 2/4)
        if has_short_last_bar and last_bar_start_ticks > 0:
            last_num, last_den = cls._calc_time_sig(metadata.last_bar_beats, metadata.time_signature_den)
            events.append((
                last_bar_start_ticks,
                0,
                MetaMessage('time_signature', numerator=last_num, denominator=last_den),
            ))

        # 3. 收集所有音符與歌詞事件
        current_ticks = 0
        for n in notes:
            duration_ticks = int(round(n.quarter_length * cls.TICKS_PER_BEAT))
            if not n.is_rest:
                if n.lyric_text:
                    events.append((current_ticks, 2, MetaMessage('lyrics', text=n.lyric_text)))
                events.append((current_ticks, 3, Message('note_on', note=n.pitch, velocity=64)))
                events.append((current_ticks + duration_ticks, 1, Message('note_off', note=n.pitch, velocity=64)))
            current_ticks += duration_ticks

        # 4. 結尾軌道標記，確保音軌總長度完整保留 (包含結尾若有休止符)
        events.append((total_ticks, 99, MetaMessage('end_of_track')))

        # 5. 排序事件並轉為 MIDI 相對 delta-time
        # 優先順序: (tick 小到大, 優先級: 0=Meta/TS/Tempo, 1=note_off, 2=lyrics, 3=note_on, 99=end_of_track)
        events.sort(key=lambda x: (x[0], x[1]))

        last_tick = 0
        for tick, _, msg in events:
            delta = tick - last_tick
            msg.time = delta
            track.append(msg)
            last_tick = tick

        mid.save(output_path)
        
class JsonReportExporter:
    """輸出包含 Repeat Markers 與 Segments 分段資訊的 JSON 檔"""

    @staticmethod
    def build_measures(notes: List[ExpandedNote], metadata: ScoreMetadata,
                       include_lyrics: bool = True) -> List[Dict[str, Any]]:
        """按展開後 MIDI 的 tick 時軸輸出小節；跨小節延音不會吞掉小節線。"""
        measures = []
        tick = 0
        # 與 MidiExporter 相同的整數速度，避免長曲累積時間誤差。
        seconds_per_tick = int(60000000 / metadata.bpm) / 1000000 / MidiExporter.TICKS_PER_BEAT
        for note in notes:
            fragments = note.measure_fragments or [(note.measure_number, note.quarter_length,
                                                     {note.verse_number: note.lyric_text})]
            note_ticks = int(round(note.quarter_length * MidiExporter.TICKS_PER_BEAT))
            used_ticks = 0
            beats = 0.0
            for j, (number, duration, lyrics) in enumerate(fragments):
                beats += duration
                # 分配延音內部 ticks，總和必須等於 MIDI 寫出的合併音符長度。
                boundary = note_ticks if j == len(fragments) - 1 else int(round(beats * MidiExporter.TICKS_PER_BEAT))
                duration_ticks = boundary - used_ticks
                used_ticks = boundary
                if duration_ticks <= 0:
                    continue
                identity = (number, note.verse_number, note.is_refrain)
                if not measures or identity != (measures[-1]['measure'], measures[-1]['lyrics_verse'], measures[-1]['is_refrain']):
                    measures.append({'playback_index': len(measures) + 1, 'measure': number,
                                     'lyrics_verse': note.verse_number, 'is_refrain': note.is_refrain,
                                     'start_tick': tick, 'end_tick': tick})
                    if include_lyrics:
                        measures[-1]['lyrics'] = ''
                tick += duration_ticks
                measures[-1]['end_tick'] = tick
                if include_lyrics and not note.is_rest:
                    # 與 MIDI 輸出端一致：該段沒有歌詞時退回第 1 段，
                    # 避免 JSON 與 MIDI 的歌詞不一致（例如單段歌詞的反覆段）。
                    text = lyrics.get(note.verse_number, '')
                    if not text and note.verse_number != 1:
                        text = lyrics.get(1, '')
                    measures[-1]['lyrics'] += text
        for measure in measures:
            for edge in ('start', 'end'):
                seconds = measure[edge + '_tick'] * seconds_per_tick
                measure[edge + '_s'] = round(seconds, 6)
                measure[edge + '_ms'] = round(seconds * 1000)
        return measures

    @staticmethod
    def export(source_xml: str, midi_path: str, metadata: ScoreMetadata,
               markers: List[RepeatMarker], complex_found: bool,
               segments: List[Segment], output_path: str,
               notes: Optional[List[ExpandedNote]] = None, include_lyrics: bool = True):
        payload = {
            "source": os.path.basename(source_xml),
            "midi": os.path.basename(midi_path),
            "bpm": metadata.bpm,
            "ticks_per_beat": MidiExporter.TICKS_PER_BEAT,
            "second_per_beat": round(metadata.second_per_beat, 3),
            "repeat_markers": [m.to_dict() for m in markers],
            "complex_repeat_present": complex_found,
            "segments": [s.to_dict() for s in segments],
        }
        if notes is not None:
            payload['schema_version'] = 2
            payload['time_signature'] = [metadata.time_signature_num, metadata.time_signature_den]
            payload['measures'] = JsonReportExporter.build_measures(notes, metadata, include_lyrics)
            # Store editable split positions as playback-measure boundaries. A
            # value of 5 means a cut immediately after playback measure 5.
            measure_ends = [(m['end_ms'], m['playback_index']) for m in payload['measures'][:-1]]
            split_points = []
            for segment in segments[:-1]:
                if not measure_ends:
                    continue
                _, playback_index = min(measure_ends, key=lambda item: abs(item[0] - segment.end_ms))
                if playback_index not in split_points:
                    split_points.append(playback_index)
            payload['split_points'] = sorted(split_points)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


# ==============================================================================
# 6. 外觀服務核心 (Facade Service)
# ==============================================================================

class MusicXmlToMidiService:
    """協調整合解析、分析、展開與輸出的主要服務入口"""

    def __init__(self, xml_path: str):
        self.xml_path = xml_path
        self.parser = MusicXmlParser(xml_path)

    def get_track_names(self) -> List[str]:
        return list(self.parser.get_parts().keys())

    def convert(self, part_name: Optional[str] = None, show_popup: bool = True,
                include_lyrics: bool = True):
        try:
            parts = self.parser.get_parts()
            if not parts:
                raise ValueError("樂譜中找不到任何有效聲部！")

            # 若未指定聲部名稱，預設選取第一個
            selected_part = parts[part_name] if part_name else next(iter(parts.values()))

            # 1. 提取詮釋資料與音符
            metadata = self.parser.extract_metadata(selected_part)
            notes = self.parser.parse_note_events(selected_part)
            key_signature = self.parser.extract_key_signature(selected_part)
            if key_signature:
                print(f"調號: {key_signature}")

            # 2. 結構導航與反覆分析
            analyzer = RepeatAnalyzer(selected_part, metadata.second_per_beat)
            markers, complex_found, nav_info = analyzer.analyze()
            endings = parse_endings(self.xml_path)

            if complex_found:
                print("偵測到未支援之複雜反覆結構 (例如 Coda 標記等)，依段落各播一遍，每段結束點建立切割邊界。")
            elif nav_info:
                print(f"偵測到導航結構 ({nav_info.nav_type})，已自動展開為標準演出順序。")
            elif endings:
                print(f"偵測到反覆 endings: {[(e.numbers, e.start_measure, e.end_measure) for e in endings]}，已展開反覆順序。")

            # 3. 展開順序
            expander = PlaybackExpander(notes, metadata.second_per_beat)
            segments, expanded_notes = expander.expand(markers, complex_found, nav_info, endings)

            # 4. 輸出檔案
            base_path, _ = os.path.splitext(self.xml_path)
            midi_path = f"{base_path}_SoulX.mid"
            json_path = f"{base_path}_SoulX.json"

            MidiExporter.export(expanded_notes, metadata, midi_path, key_signature=key_signature)
            JsonReportExporter.export(self.xml_path, midi_path, metadata, markers, complex_found,
                                      segments, json_path, expanded_notes, include_lyrics)

            print(f"🎉 轉換成功！MIDI: {midi_path} JSON: {json_path}")

            if show_popup:
                root_msg = tk.Tk()
                root_msg.withdraw()
                messagebox.showinfo("成功",f"🎉 MIDI 轉換完成！已儲存至：{midi_path} Repeat 對應檔：{json_path}" )
                root_msg.destroy()

        except Exception as e:
            print(f"轉換失敗: {e}")
            if show_popup:
                root_err = tk.Tk()
                root_err.withdraw()
                messagebox.showerror("轉換失敗", f"發生錯誤：{str(e)}")
                root_err.destroy()


# ==============================================================================
# 7. UI 與 CLI 介面層
# ==============================================================================

class ConverterAppUI:
    """Tkinter 聲部選取 UI 介面"""

    def __init__(self, service: MusicXmlToMidiService):
        self.service = service
        self.root = tk.Tk()
        self._setup_window()

    def _setup_window(self):
        self.root.title("SoulX-Singer MIDI 轉換器")
        self.root.geometry("400x180")
        self.root.resizable(False, False)
        self.root.attributes('-topmost', True)

        # 視窗置中
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() - self.root.winfo_reqwidth()) // 2
        y = (self.root.winfo_screenheight() - self.root.winfo_reqheight()) // 2
        self.root.geometry(f"+{x}+{y}")

        track_names = self.service.get_track_names()

        label = ttk.Label(
            self.root,
            text=f"已載入: {os.path.basename(self.service.xml_path)} 請選擇【主旋律歌詞軌】:", font=("Arial", 10))
        label.pack(pady=15)

        self.combo = ttk.Combobox(self.root, values=track_names, state="readonly", width=35)
        self.combo.pack(pady=5)
        if track_names:
            self.combo.current(0)

        btn_confirm = ttk.Button(self.root, text="開始轉換", command=self._on_confirm)
        btn_confirm.pack(pady=15)

    def _on_confirm(self):
        selected_part_name = self.combo.get()
        self.root.destroy()
        self.service.convert(selected_part_name, show_popup=True)

    def run(self):
        self.root.mainloop()


# ==============================================================================
# 程式進入點
# ==============================================================================

def main():
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        # CLI 模式
        file_path = sys.argv[1]
        service = MusicXmlToMidiService(file_path)
        service.convert(part_name=None, show_popup=False)
    else:
        # GUI 檔案選擇器模式
        root_init = tk.Tk()
        root_init.withdraw()

        file_path = filedialog.askopenfilename(
            title="請選取從 MuseScore 導出的 MusicXML 檔案",
            filetypes=[("MusicXML 檔案", "*.musicxml *.xml"), ("所有檔案", "*.*")]
        )
        root_init.destroy()

        if file_path:
            service = MusicXmlToMidiService(file_path)
            app = ConverterAppUI(service)
            app.run()
        else:
            print("未選擇任何檔案，程式結束。")


if __name__ == "__main__":
    main()
