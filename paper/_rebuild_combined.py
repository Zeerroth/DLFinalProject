"""'video scrripts' icindeki duzenlenmis konusmaci_*.md dosyalarindan
00_TUM_SUNUM.md'yi (gorev dagilimi + sira tablosu basligiyla) yeniden uretir."""
import os, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "video scrripts")

files = sorted(glob.glob(os.path.join(D, "konusmaci_*.md")))

header = """# Video Sunum — Konuşma Scriptleri (4 Kişi)

Proje: **Doğruluğun Ötesinde: Kredi Temerrüt Tahmini için ML Modellerinin Pratik Değerlendirmesi**

## Görev dağılımı (kişi bazlı, projeyle ilişkili)

| Kişi | Projedeki görevi | Kod / not defteri | Sunum bölümü |
|---|---|---|---|
| **[İsim 1]** | Veri toplama & temizleme, EDA ve görselleştirme | `src/data.py`, `src/plotting.py`, `notebooks/01` | Problem, Veri, EDA |
| **[İsim 2]** | Özellik mühendisliği, sızıntısız ön işleme, eğitim altyapısı | `src/features.py`, `src/preprocessing.py`, `src/experiment.py` | Özellik Müh., Yöntem, Değerlendirme |
| **[İsim 3]** | Model eğitimi (RF/XGBoost/MLP), metrikler, maliyet-eşik analizi | `src/models.py`, `src/metrics.py`, `src/thresholding.py`, `notebooks/02–04` | Performans + Maliyet-Eşik |
| **[İsim 4]** | Kalibrasyon, yorumlanabilirlik & SHAP, TabNet, derleme & rapor | `notebooks/05–08`, makale | Kalibrasyon, Yorum, TabNet, Sonuç |

> Dağılım dengeli: her kişi ~3 modül/not defteri ve sunumda ~bir bölüm sahipleniyor. Bu tablo raporda da (`paper/paper.pdf`, "Author Contributions") yer alıyor.

## Konuşmacı sırası, süre ve canlı demo

| Sıra | Konuşmacı | Bölüm | ~Süre | Canlı demo |
|---|---|---|---|---|
| 1 | [İsim 1] | Problem, Veri, EDA | ~5-6 dk | veri + PAY_0 temerrüt oranı |
| 2 | [İsim 2] | Özellik Müh., Yöntem | ~5-6 dk | 22 mühendislik özelliğini canlı üret |
| 3 | [İsim 3] | Performans + Maliyet | ~5-6 dk | `02_baselines.py` canlı eğitim |
| 4 | [İsim 4] | Kalibrasyon, Yorum, TabNet, Sonuç | ~6 dk | nihai özet + figür/PDF |

**Toplam:** ~22-24 dakika. Slaytlar `figures/`, tablolar `results/tables/` ve raporda (`paper/paper.pdf`).
Canlı demo komutlarının kopru-yapıştır kılavuzu ve güvenlik notları: **`05_CANLI_DEMO.md`** (tüm komutlar test edildi ✅).

---
"""

parts = [header]
for f in files:
    parts.append(open(f, encoding="utf-8").read().strip())
    parts.append("\n---\n")

out = "\n\n".join(parts) + "\n"
with open(os.path.join(D, "00_TUM_SUNUM.md"), "w", encoding="utf-8") as fh:
    fh.write(out)
print("00_TUM_SUNUM.md yeniden uretildi:", len(out), "karakter,", len(files), "konusmaci")
