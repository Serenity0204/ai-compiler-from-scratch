"""Speaks the sentences of a video with Kokoro (Apache 2.0) and finds out when each word is spoken.

Usage: python tts.py <folder with lines.json> <folder with the models> [voice number]

Writes <hash>.wav for every sentence and timing.json. The speech is transcribed again by SenseVoice:
this gives the time of every character and shows which sentences were misread (report.txt).
"""
import concurrent.futures as cf
import difflib
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, MODELS = sys.argv[1], sys.argv[2]
VOICE = int(sys.argv[3]) if len(sys.argv) > 3 else 58
SPEED = float(os.environ.get("SPEED", "1.0"))
KOKORO = os.path.join(MODELS, "kokoro", "kokoro-multi-lang-v1_1")
ASR = os.path.join(MODELS, "asr", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17")
DIGITS = "零一二三四五六七八九"

# What is written on the left, what is spoken on the right.
SPOKEN = [
    (r"-(\d)", r"负\1"), (r"(\d+(?:\.\d+)?)%", r"百分之\1"), (r"int8", "int 八"),
    (r"\b(conv|relu|pool)(\d)\b", lambda m: f"{m.group(1)} {DIGITS[int(m.group(2))]}"),
    (r"第 (\d+) 章", lambda m: "第" + chinese(int(m.group(1))) + "章"),
    (r"fuse_ops", "fuse ops"), (r"clamp_min", "clamp min"), (r"can_follow", "can follow"), (r"has_single_use", "has single use"),
    (r"split_group", "split group"), (r"group_inputs", "group inputs"), (r"ch07_fusion", "第七章的 demo"),
    (r"\bN(CHW|HWC)\b", lambda m: "N " + " ".join(m.group(1))), (r"C\+\+", "C 加加"), (r"PyTorch", "pytorch"),
    (r"「|」", ""),
    # 行 meaning "row" is háng, but on its own the model reads xíng; 航 has the right sound. Words such as 一行 are in lexicon.txt.
    (r"(?<=\d)( ?)行", r"\1航"), (r"(?<=的)行(?=[，。])|(?<=千)行|行(?=数|优先)", "航"),
]


def chinese(n):
    if n < 10:
        return DIGITS[n]
    return ("" if n < 20 else DIGITS[n // 10]) + "十" + (DIGITS[n % 10] if n % 10 else "")


def spoken(line):
    for pattern, new in SPOKEN:
        line = re.sub(pattern, new, line)
    return line


def own_words():
    """Readings of our own words: lexicon.txt for all chapters, lexicon.d/<chapter>.txt for one."""
    chapter = os.path.basename(os.path.normpath(OUT))
    files = (os.path.join(HERE, "lexicon.txt"), os.path.join(HERE, "lexicon.d", chapter + ".txt"))
    return [f for f in files if os.path.exists(f)]


def make_tts():
    k = lambda name: os.path.join(KOKORO, name)
    lexicons = ",".join(own_words() + [k("lexicon-us-en.txt"), k("lexicon-zh.txt")])
    model = sherpa_onnx.OfflineTtsKokoroModelConfig(model=k("model.onnx"), voices=k("voices.bin"), tokens=k("tokens.txt"),
                                                    data_dir=k("espeak-ng-data"), lexicon=lexicons)
    config = sherpa_onnx.OfflineTtsModelConfig(kokoro=model, num_threads=1)
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=config, rule_fsts=k("number-zh.fst"), max_num_sentences=1))


def path_of(line):
    # Only the entries this sentence uses, so that a new word does not change the other sentences.
    used = []
    for path in own_words():
        with open(path, encoding="utf-8") as f:
            used += [row for row in f if row.split(" ", 1)[0] in spoken(line).lower()]
    key = f"{VOICE}|{SPEED}|{spoken(line)}|{used}"
    return os.path.join(OUT, hashlib.sha1(key.encode()).hexdigest()[:16] + ".wav")


def known_words():
    words = set()
    for path in own_words() + [os.path.join(KOKORO, "lexicon-us-en.txt")]:
        words |= {row.split(" ", 1)[0] for row in open(path, encoding="utf-8")}
    return words


def trim(x, rate):
    """Removes the silence at both ends. The script decides how long the pauses are."""
    loud = np.flatnonzero(np.abs(x) > 0.01)
    return x[max(0, loud[0] - int(0.05 * rate)):loud[-1] + int(0.12 * rate)]


def speak(jobs):
    tts = make_tts()
    for line in jobs:
        audio = tts.generate(spoken(line), sid=VOICE, speed=SPEED)
        sf.write(path_of(line), trim(np.array(audio.samples, dtype=np.float32), audio.sample_rate), audio.sample_rate)


def listen(numbered):
    asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=os.path.join(ASR, "model.int8.onnx"), tokens=os.path.join(ASR, "tokens.txt"), num_threads=1, use_itn=True, language="zh")
    result = []
    for i, line in numbered:
        x, rate = sf.read(path_of(line), dtype="float32")
        stream = asr.create_stream()
        stream.accept_waveform(rate, x)
        asr.decode_stream(stream)
        heard, times = "", []
        for token, t in zip(stream.result.tokens, stream.result.timestamps):
            token = token.replace("▁", " ").lower()
            heard += token
            times += [t] * len(token)
        duration = len(x) / rate
        # Characters that were recognized get their time, the others lie evenly in between.
        points = [(0, 0.0)]
        # Punctuation is left out: it differs and would split the long matches that keep repeated words apart.
        w = [i for i, c in enumerate(line) if c.isalnum()]
        h = [i for i, c in enumerate(heard) if c.isalnum()]
        blocks = difflib.SequenceMatcher(None, [line[i].lower() for i in w], [heard[i] for i in h], autojunk=False).get_matching_blocks()
        for a, b, n in blocks:
            points += [(w[a + k], times[h[b + k]]) for k in range(n) if times[h[b + k]] > points[-1][1]]
        points.append((len(line), duration))
        chars = np.interp(range(len(line) + 1), [p[0] for p in points], [p[1] for p in points])
        result.append((i, {"duration": round(duration, 3), "chars": [round(float(c), 3) for c in chars]}, heard.strip()))
    return result


def main():
    with open(os.path.join(OUT, "lines.json"), encoding="utf-8") as f:
        lines = json.load(f)["lines"]

    # The model silently skips words it does not know, so refuse them here.
    words = known_words()
    unknown = {w for line in lines for w in re.findall(r"[A-Za-z]+", spoken(line)) if w.lower() not in words}
    if unknown:
        sys.exit(f"add to lexicon.txt: {sorted(unknown)}")

    todo = sorted({line for line in lines if not os.path.exists(path_of(line))}, key=len, reverse=True)
    print(f"{len(lines)} sentences, {len(todo)} new, {sum(map(len, lines))} characters")
    with cf.ProcessPoolExecutor(4) as pool:
        list(pool.map(speak, [todo[i::4] for i in range(4)]))
        parts = list(pool.map(listen, [list(enumerate(lines))[i::4] for i in range(4)]))

    results = sorted((r for part in parts for r in part), key=lambda r: r[0])
    with open(os.path.join(OUT, "timing.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): dict(t, file=os.path.basename(path_of(lines[i]))) for i, t, _ in results}, f)

    clean = lambda s: re.sub(r"[^\w]", "", s.lower())
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
        for i, t, heard in results:
            same = difflib.SequenceMatcher(None, clean(lines[i]), clean(heard), autojunk=False).ratio()
            f.write(f"{same:.2f} {i} ({t['duration']:.1f}s)\n   written {lines[i]}\n   heard   {heard}\n")
    print("speech: %.0f s" % sum(t["duration"] for _, t, _ in results))


if __name__ == "__main__":
    main()
