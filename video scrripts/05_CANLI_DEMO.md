# Canlı Kod Demosu — Dağıtım ve Komut Kılavuzu (TEST EDİLDİ ✅)

Canlı kod gösterimleri ve çalıştırmaları **4 konuşmacıya dağıtıldı**. Her
konuşmacı kendi bölümüyle ilgili kodu ekranda gösterir ve ilgili komutu canlı
çalıştırır. Komutların **tamamı bu makinede denenip çalıştığı doğrulandı**.
Aşağısı hızlı başvuru / kopru-yapıştır kılavuzudur; konuşma metinleri her
konuşmacının kendi dosyasında (`konusmaci_1..4_*.md`) "💻 Kod gösterimi + canlı
demo" başlığı altında zaten yerleştirildi.

---

## 0) HAZIRLIK (kamera AÇILMADAN önce, bir kez)

```powershell
$env:Path = "C:\ProgramData\Anaconda3;C:\ProgramData\Anaconda3\Scripts;C:\ProgramData\Anaconda3\Library\bin;" + $env:Path
Set-Location "C:\Users\ekrem\Desktop\Ders\deeplearning\proje"
```

> Alternatif: "Anaconda Prompt" aç (`python` zaten hazır) ve `cd` ile klasöre geç.
> Terminal yazı tipini büyült. Demodan önce komutları bir kez prova et.

---

## Dağıtım tablosu

| Konuşmacı | Ekranda gösterilen kod | Canlı çalıştırılan komut | Süre |
|---|---|---|---|
| **[İsim 1]** | `src/data.py` (yükleme/temizleme/bölme) | veri + PAY_0'a göre temerrüt oranı | anlık |
| **[İsim 2]** | `src/features.py` (mühendislik özellikleri) | 22 özelliği canlı üret | ~1 sn |
| **[İsim 3]** | `src/models.py`, `src/thresholding.py` | `scripts\02_baselines.py` (canlı eğitim) | ~6 sn |
| **[İsim 4]** | `src/metrics.py`, `notebooks/05` | nihai özet + figür/PDF aç | anlık |

---

## Komutlar (konuşmacı bazlı)

### [İsim 1] — Veri & EDA
```powershell
python -c "import sys; sys.path.insert(0,'.'); import pandas as pd; from src import config as C; df=pd.read_parquet(C.PROCESSED_PARQUET); print('Satir:', len(df), '| Temerrut orani:', round(df[C.TARGET].mean(),4)); print(df.groupby('PAY_0')[C.TARGET].mean().round(3).head(6).to_string())"
```
Beklenen: `Satir: 29965 | Temerrut orani: 0.2213` + PAY_0 → 0.128 / 0.340 / 0.691 / 0.758

### [İsim 2] — Özellik mühendisliği
```powershell
python -c "import sys; sys.path.insert(0,'.'); from src import data, features; df=features.add_engineered_features(data.get_clean_frame()); eng=[c for c in df.columns if c.startswith('eng_')]; print('Eklenen muhendislik ozelligi sayisi:', len(eng)); print(df[['eng_pay_max','eng_n_delayed','eng_repeated_delay']].head().to_string())"
```
Beklenen: `Eklenen muhendislik ozelligi sayisi: 22` + örnek satırlar

### [İsim 3] — Canlı model eğitimi
```powershell
python scripts\02_baselines.py
```
Beklenen: Majority %77.8 doğruluk / 0 recall (doğruluk tuzağı), Logistic Regression PR-AUC 0.5027

### [İsim 4] — Nihai sonuçlar + görseller
```powershell
type results\results_summary.md
Invoke-Item figures\fig08_calibration.png
Invoke-Item paper\paper.pdf
```
Beklenen: mercek kazananları (accuracy→MLP, PR-AUC/maliyet/kalibre Brier→XGBoost)

---

## ⚠️ Canlı ÇALIŞTIRMADAN KAÇIN (çok uzun sürer)
- `python run_all.py` (~5 dk), `scripts\03_core_models.py` (~2.5 dk), `scripts\07_tabnet_extension.py` (~3.5 dk).
- Bunlardan "tüm pipeline tek komutla baştan üretiliyor" diye **bahsedin ama çalıştırmayın**.

**Durum:** Tüm dağıtılmış komutlar denendi ✅ (K1/K2/K4 anlık, K3 ≈6 sn).
