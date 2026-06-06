"""Workflow çıktısından 4 konuşmacı scriptini 'video scrripts' klasörüne yazar
+ birleşik bir sunum rehberi üretir."""
import json, os, sys, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "video scrripts")
os.makedirs(OUTDIR, exist_ok=True)
WF_OUT = sys.argv[1]

raw = open(WF_OUT, encoding="utf-8").read()
obj = json.loads(raw)
items = obj["result"] if isinstance(obj, dict) and "result" in obj else obj
items = sorted(items, key=lambda s: s["speaker"])

_TR = str.maketrans("çÇğĞıİöÖşŞüÜ ", "cCgGiIoOsSuU_")


def slug(t):
    t = t.translate(_TR)
    t = re.sub(r"[^A-Za-z0-9_]+", "_", t).strip("_").lower()
    return t[:40]

written = []
for it in items:
    n = it["speaker"]
    fn = f"konusmaci_{n}_{slug(it['title'])}.md"
    path = os.path.join(OUTDIR, fn)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(it["script"].strip() + "\n")
    written.append(fn)
    print("yazıldı:", fn, f"({len(it['script'].split())} kelime)")

# birleşik rehber
guide = ["# Video Sunum — Konuşma Scriptleri (4 Kişi)\n",
         "Proje: **Doğruluğun Ötesinde: Kredi Temerrüt Tahmini için ML Modellerinin Pratik Değerlendirmesi**\n",
         "## Konuşmacı sırası ve süreler\n",
         "| Sıra | Konuşmacı | Bölüm | ~Süre |",
         "|---|---|---|---|",
         "| 1 | [İsim 1] | Problem, Veri Seti ve Keşifsel Analiz | ~5-6 dk |",
         "| 2 | [İsim 2] | Özellik Mühendisliği, Yöntem ve Değerlendirme | ~5 dk |",
         "| 3 | [İsim 3] | Sonuçlar: Performans ve Maliyet-Eşik | ~5-6 dk |",
         "| 4 | [İsim 4] | Kalibrasyon, Yorumlanabilirlik, TabNet, Sonuç | ~6 dk |",
         "\n**Toplam:** ~20-23 dakika. Slayt görselleri `figures/` klasöründe, tablolar `results/tables/` ve makalede (`paper/paper.pdf`).\n",
         "Her konuşmacının ayrı dosyası: " + ", ".join(f"`{w}`" for w in written) + "\n",
         "---\n"]
for it in items:
    guide.append(it["script"].strip())
    guide.append("\n---\n")
with open(os.path.join(OUTDIR, "00_TUM_SUNUM.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(guide) + "\n")
print("yazıldı: 00_TUM_SUNUM.md")
print("toplam dosya:", len(written) + 1, "->", OUTDIR)
