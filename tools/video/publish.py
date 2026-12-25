"""Collects finished videos for the website.

Usage: python tools/video/publish.py <folder with chNN/chNN.mp4> <checkout of the branch "videos">
Writes videos.json (length and sections) and copies the videos with a poster image.
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
done, target = sys.argv[1:3]
videos = {}
for ch in sorted(d for d in os.listdir(done) if d.startswith("ch")):
    source = os.path.join(done, ch, ch + ".mp4")
    copy = os.path.join(target, ch + ".mp4")
    if not os.path.exists(source):
        continue
    length = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", source],
                            capture_output=True, text=True, check=True).stdout
    with open(os.path.join(done, ch, "sections.json"), encoding="utf-8") as f:
        sections = [{"title": s["title"], "start": round(s["start"], 1)} for s in json.load(f)]
    videos[ch] = {"duration": round(float(length)), "sections": sections}
    if not os.path.exists(copy) or os.path.getsize(copy) != os.path.getsize(source):
        shutil.copy(source, copy)
        # The title is complete after two seconds.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "2", "-i", source, "-frames:v", "1",
                        "-vf", "scale=1280:-2", "-q:v", "4", os.path.join(target, ch + ".jpg")], check=True)
with open(os.path.join(HERE, "videos.json"), "w", encoding="utf-8") as f:
    json.dump(videos, f, ensure_ascii=False, indent=1)
print(f"{len(videos)} videos, {sum(v['duration'] for v in videos.values()) / 60:.0f} minutes, "
      f"{sum(os.path.getsize(os.path.join(target, v + '.mp4')) for v in videos) / 1e6:.0f} MB")
