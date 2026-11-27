import re

import ToJyutping
from g2pM import G2pM
from g2p_en import G2p as G2pE
from opencc import OpenCC

_EN_WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]*)*$")
_ZH_WORD_RE = re.compile(r"[\u4e00-\u9fff]")

EN_FLAG = "en_"
YUE_FLAG = "yue_"
ZH_FLAG = "zh_"

g2p_zh = G2pM()
g2p_en = G2pE()

# g2pM's Mandarin dictionary only covers Simplified Chinese, so Traditional
# lyrics must be converted before g2p.
_opencc_t2s = OpenCC("t2s")

# ARPAbet vowel nuclei (stress digits are stripped before lookup).
_VOWEL_PHONEMES = {
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
}

# Valid English syllable onsets (ARPAbet). Used to split a word's phoneme
# sequence back into syllables with the maximal-onset principle.
_VALID_ONSETS = {
    # single consonants
    "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N",
    "P", "R", "S", "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
    # two-consonant clusters
    "PL", "PR", "BL", "BR", "TR", "DR", "KL", "KR", "GL", "GR",
    "FL", "FR", "THR", "SL", "SM", "SN", "SP", "ST", "SK", "SW",
    "TW", "DW", "KW", "GW", "SHR", "SF", "THW",
    "HY", "MY", "FY", "VY", "THY", "SY", "ZY", "LY", "NY",
    "TY", "DY", "KY", "GY", "PY", "BY", "HHY", "HHW",
    # three-consonant clusters
    "SPL", "SPR", "STR", "SKR", "SKW", "SKL", "SPY", "STY", "SKY",
}


def is_chinese_char(word: str) -> bool:
    if len(word) != 1:
        return False
    return bool(_ZH_WORD_RE.fullmatch(word))


def is_english_word(word: str) -> bool:
    if not word:
        return False
    return bool(_EN_WORD_RE.fullmatch(word))


def g2p_cantonese(sent):
    return ToJyutping.get_jyutping_list(sent)       # with tone


def g2p_mandarin(sent):
    return g2p_zh(sent, tone=True, char_split=False)


def g2p_english(word):
    # CMUdict has entries such as "don't"; keep the original spelling when
    # it is known.  For out-of-vocabulary contractions like "blowin'", drop
    # the apostrophe so the neural G2P does not emit it as a phoneme.
    if word.lower() in g2p_en.cmu:
        return g2p_en(word)
    return g2p_en(word.replace("'", ""))


def _is_vowel(phoneme: str) -> bool:
    return phoneme.rstrip("012") in _VOWEL_PHONEMES


def _max_onset_length(cluster):
    """Return how many trailing consonants of ``cluster`` form a valid onset."""
    for length in range(len(cluster), 0, -1):
        if "".join(cluster[-length:]) in _VALID_ONSETS:
            return length
    return 0


def _syllabify(phonemes):
    """Split an ARPAbet phoneme list into syllables (maximal onset)."""
    nuclei = [i for i, p in enumerate(phonemes) if _is_vowel(p)]
    if not nuclei:
        return [list(phonemes)]

    boundaries = []
    for left, right in zip(nuclei, nuclei[1:]):
        cluster = phonemes[left + 1:right]
        onset_len = _max_onset_length(cluster)
        boundaries.append(right - onset_len)

    syllables = []
    start = 0
    for boundary in boundaries:
        syllables.append(list(phonemes[start:boundary]))
        start = boundary
    syllables.append(list(phonemes[start:]))
    return syllables


def _word_pronunciations(word):
    """Return all CMUdict pronunciations for ``word`` (lowercase)."""
    entries = g2p_en.cmu.get(word.lower())
    if not entries:
        return []
    return [list(entry) for entry in entries]


def _merge_group(group, result):
    """Try to merge a fixed group of tokens into one word."""
    candidate = "".join(text for _, text in group).lower()

    # 1) Prefer a CMUdict pronunciation.
    for phones in _word_pronunciations(candidate):
        syllables = _syllabify(phones)
        if len(syllables) == len(group):
            for (idx, _), syllable in zip(group, syllables):
                result[idx] = EN_FLAG + "-".join(syllable)
            return True

    # 2) Out-of-vocabulary word (e.g. a proper noun such as "Shenandoah"):
    #    run the neural G2P on the whole word.  Do this when at least one
    #    fragment is not a standalone word, or when the word has three or
    #    more fragments (proper nouns such as "Shen-an-do-ah" often have
    #    fragments that happen to be dictionary entries).  Two-fragment
    #    compounds such as "Blue" + "ridge" stay as two words.
    if len(group) >= 3 or any(not g2p_en.cmu.get(text.lower()) for _, text in group):
        phones = g2p_english(candidate)
        syllables = _syllabify(phones)
        if len(syllables) == len(group):
            for (idx, _), syllable in zip(group, syllables):
                result[idx] = EN_FLAG + "-".join(syllable)
            return True

    return False


def _reconstruct_english_runs(cleaned_words, hyphenated=None):
    """Merge adjacent English tokens that are fragments of one word.

    ``cleaned_words`` is a list where each item is either ``None`` (for
    ``<SP>``), a cleaned token, or an empty string.  ``hyphenated`` marks
    tokens that ended with ``-`` (MusicXML ``<syllabic>begin/middle``).

    When explicit hyphen markers are present they are authoritative: tokens
    are grouped exactly as the score says.  Otherwise the function falls
    back to a dictionary heuristic that merges the longest CMUdict word
    whose syllable count matches the number of fragments.

    Returns a dict mapping token index -> phoneme string (``en_...``) for
    tokens that were merged.  Tokens that are not part of a merge are absent
    from the dict and keep the old per-token behaviour.
    """
    result = {}
    n = len(cleaned_words)
    use_hyphens = hyphenated is not None and any(hyphenated)
    i = 0
    while i < n:
        if not is_english_word(cleaned_words[i] or ""):
            i += 1
            continue

        # Collect the maximal run of consecutive English tokens.
        run = []
        j = i
        while j < n and is_english_word(cleaned_words[j] or ""):
            run.append((j, cleaned_words[j]))
            j += 1

        if use_hyphens:
            # Trust the score's syllable boundaries.
            group = []
            for item in run:
                group.append(item)
                if not hyphenated[item[0]]:
                    if len(group) > 1:
                        _merge_group(group, result)
                    group = []
            if len(group) > 1:
                _merge_group(group, result)
        else:
            # No explicit markers: greedily merge the longest dictionary
            # word whose syllable count matches the fragments.
            k = 0
            while k < len(run):
                merged = False
                for end in range(len(run) - 1, k, -1):
                    group = run[k:end + 1]
                    # A single-letter token ("a", "I") is almost always a
                    # word of its own; merging it would turn "a round" into
                    # "around".
                    if len(group[0][1]) == 1:
                        continue
                    if _merge_group(group, result):
                        k = end + 1
                        merged = True
                        break
                if not merged:
                    k += 1

        i = j

    return result


def g2p_transform(words, lang):
    zh_words = []
    transformed_words = [0] * len(words)

    cleaned_words = []
    hyphenated = []
    for w in words:
        if w == "<SP>":
            cleaned_words.append(None)
            hyphenated.append(False)
            continue
        text = w.strip()
        # A trailing '-' marks a syllable that continues on the next note
        # (MusicXML <syllabic>begin/middle</syllabic>).
        is_hyphen = len(text) > 1 and text.endswith("-")
        cleaned_words.append(re.sub(r"[^A-Za-z\u4e00-\u9fff']+", "", text))
        hyphenated.append(is_hyphen)

    reconstructed = _reconstruct_english_runs(cleaned_words, hyphenated)

    for idx, w in enumerate(words):
        if w == "<SP>":
            transformed_words[idx] = w
            continue

        w = cleaned_words[idx]

        if is_chinese_char(w):
            zh_words.append([idx, w])
        else:
            if is_english_word(w):
                if idx in reconstructed:
                    w = reconstructed[idx]
                else:
                    w = EN_FLAG + "-".join(g2p_english(w.lower()))
            else:
                w = "<SP>"
        transformed_words[idx] = w

    sent = "".join([k[1] for k in zh_words])

    # zh (zh and yue) transformer to g2p
    if len(sent) > 0:
        if lang == "Cantonese":
            g2pm_rst = g2p_cantonese(sent)       # with tone
            g2pm_rst = [YUE_FLAG + k[1] for k in g2pm_rst]
        else:
            g2pm_rst = g2p_mandarin(_opencc_t2s.convert(sent))
            g2pm_rst = [ZH_FLAG + k for k in g2pm_rst]
        for p, w in zip([k[0] for k in zh_words], g2pm_rst):
            transformed_words[p] = w

    return transformed_words
