"""Penilaian subyektif: siapkan bahan form responden dan hitung suaranya.

python survey.py   membuat results/survey.html dan results/survey_images/, lalu menghitung
                   data/survey_responses.txt atau data/survey_responses.csv bila ada

Google Form: tiap foto punya folder results/survey_images/fotoXX/ berisi A.jpg, B.jpg, C.jpg.
Form memakai gambar yang sama, dengan satu soal per foto berjudul "Foto 1" dan seterusnya. Huruf ke metode diacak per foto dan dicatat di
data/survey_key.csv. Unduh jawaban sebagai CSV ke data/survey_responses.csv.


Form menampilkan hasil semua metode dalam urutan acak tanpa nama. Setelah selesai,
responden mendapat kode (misalnya VK040-0120120120). Tempel satu kode per baris
di data/survey_responses.txt. Digit ke-n adalah metode pilihan pada foto ke-n.
"""
import base64
import csv
import json
import random
import re
from pathlib import Path

import cv2

from analyze import METHOD_NAMES
from dataset import OUT, TABLES, list_photos, write_csv
from methods import SEED

RATIO = 25
RESPONSES = Path("data/survey_responses.txt")
FORM_RESPONSES = Path("data/survey_responses.csv")
KEY = Path("data/survey_key.csv")
FORM = OUT / "survey.html"
IMAGES = OUT / "survey_images"
LABELS = "ABC"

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


def build_form_images(photos):
    """Gambar anonim untuk Google Form. Kunci huruf ke metode dibuat sekali, lalu tidak berubah."""
    if not KEY.exists():
        rng = random.Random(SEED)
        rows = []
        for photo in photos:
            methods = list(METHOD_NAMES)
            rng.shuffle(methods)
            rows += [{"photo": photo.stem, "label": label, "method": method} for label, method in zip(LABELS, methods)]
        write_csv(KEY, rows)
    with open(KEY, newline="", encoding="utf-8") as file:
        key = list(csv.DictReader(file))
    for row in key:
        folder = IMAGES / row["photo"]
        folder.mkdir(parents=True, exist_ok=True)
        image = cv2.imread(str(OUT / f"{row['photo']}_{RATIO}_{row['method']}.png"))
        image = cv2.resize(image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(folder / f"{row['label']}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Gambar Google Form: {IMAGES}/")
    return {(row["photo"], row["label"]): row["method"] for row in key}


def read_form_votes(photos, key):
    """Jawaban Google Form (CSV dari tab Responses) menjadi daftar indeks metode per responden."""
    with open(FORM_RESPONSES, newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    votes = []
    for number, row in enumerate(rows, 1):
        vote = []
        for index, photo in enumerate(photos, 1):
            column = next((c for c in row if re.fullmatch(rf"Foto {index}\b.*", c.strip())), None)
            answer = (row.get(column) or "").strip().upper() if column else ""
            if answer not in LABELS:
                raise ValueError(f"{FORM_RESPONSES} responden ke-{number}: jawaban Foto {index} tidak valid ({answer!r})")
            vote.append(METHOD_NAMES.index(key[photo.stem, answer]))
        votes.append(vote)
    return votes


def read_code_votes(photos):
    codes = [line.strip() for line in RESPONSES.read_text(encoding="utf-8").splitlines() if line.strip()]
    pattern = re.compile(rf"VK040-([0-{len(METHOD_NAMES) - 1}]{{{len(photos)}}})")
    votes = []
    for number, code in enumerate(codes, 1):
        match = pattern.fullmatch(code)
        if not match:
            raise ValueError(f"{RESPONSES} baris ke-{number} tidak valid: {code}")
        votes.append([int(digit) for digit in match[1]])
    return votes


def count_votes(photos, votes):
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
    key = build_form_images(photos)
    votes = []
    if RESPONSES.exists():
        votes += read_code_votes(photos)
    if FORM_RESPONSES.exists():
        votes += read_form_votes(photos, key)
    count_votes(photos, votes)


if __name__ == "__main__":
    main()
