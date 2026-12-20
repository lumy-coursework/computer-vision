"""Penilaian subyektif: buat form HTML untuk responden dan hitung suaranya.

python survey.py   membuat results/survey.html dan menghitung data/survey_responses.txt bila ada

Form menampilkan hasil semua metode dalam urutan acak tanpa nama. Setelah selesai,
responden mendapat kode (misalnya VK040-0120120120). Tempel satu kode per baris
di data/survey_responses.txt. Digit ke-n adalah metode pilihan pada foto ke-n.
"""
import base64
import json
import re
from pathlib import Path

import cv2

from analyze import METHOD_NAMES
from dataset import OUT, TABLES, list_photos, write_csv

RATIO = 25
RESPONSES = Path("data/survey_responses.txt")
FORM = OUT / "survey.html"

TEMPLATE = """<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Penilaian foto</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1100px;margin:0 auto;padding:16px;color:#0b0b0b;background:#fcfcfb}
#choices{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
button{font:inherit;padding:8px;border:2px solid #c3c2b7;border-radius:8px;background:#fff;cursor:pointer}
button:hover,button:focus-visible{border-color:#2a78d6}
img{width:100%;display:block;margin-bottom:8px}
#code{font-size:1.4rem;font-weight:600;user-select:all;overflow-wrap:anywhere}
</style></head><body>
<h1>Penilaian foto</h1>
<div id="app"><p id="progress"></p><p>Pilih gambar yang menurut Anda <b>paling realistis</b>.</p><div id="choices"></div></div>
<script>
const questions = __QUESTIONS__;
const answers = [];
function shuffle(a){for(let i=a.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
const order = shuffle(questions.map((_, i) => i));
function show(n){
  if(n === order.length){
    document.getElementById("app").innerHTML = "<p>Selesai, terima kasih. Salin kode ini dan kirim ke peneliti:</p><p id='code'></p>";
    document.getElementById("code").textContent = "VK040-" + answers.join("");
    return;
  }
  document.getElementById("progress").textContent = "Foto " + (n + 1) + " dari " + order.length;
  const box = document.getElementById("choices");
  box.replaceChildren();
  shuffle(questions[order[n]].map((_, i) => i)).forEach((method, position) => {
    const button = document.createElement("button"), image = new Image();
    image.src = "data:image/jpeg;base64," + questions[order[n]][method];
    image.alt = "Pilihan " + "ABC"[position];
    button.append(image, "Pilih " + "ABC"[position]);
    button.onclick = () => { answers[order[n]] = method; show(n + 1); scrollTo(0, 0); };
    box.append(button);
  });
}
show(0);
</script></body></html>
"""


def encode(path):
    image = cv2.resize(cv2.imread(str(path)), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()


def build_form(photos):
    questions = [[encode(OUT / f"{photo.stem}_{RATIO}_{name}.png") for name in METHOD_NAMES] for photo in photos]
    FORM.write_text(TEMPLATE.replace("__QUESTIONS__", json.dumps(questions)), encoding="utf-8")
    print(f"Form responden: {FORM}")


def count_votes(photos):
    codes = [line.strip() for line in RESPONSES.read_text(encoding="utf-8").splitlines() if line.strip()]
    pattern = re.compile(rf"VK040-([0-{len(METHOD_NAMES) - 1}]{{{len(photos)}}})")
    votes = []
    for number, code in enumerate(codes, 1):
        match = pattern.fullmatch(code)
        if not match:
            raise ValueError(f"{RESPONSES} baris ke-{number} tidak valid: {code}")
        votes.append([int(digit) for digit in match[1]])
    if not votes:
        return
    rows = [{"photo": photo.name, **{name: sum(v[i] == m for v in votes) for m, name in enumerate(METHOD_NAMES)}}
            for i, photo in enumerate(photos)]
    rows.append({"photo": "total", **{name: sum(r[name] for r in rows) for name in METHOD_NAMES}})
    write_csv(TABLES / "survey.csv", rows)
    print(f"Suara {len(votes)} responden:", {name: rows[-1][name] for name in METHOD_NAMES})


def main():
    photos = list_photos()
    build_form(photos)
    if RESPONSES.exists():
        count_votes(photos)


if __name__ == "__main__":
    main()
