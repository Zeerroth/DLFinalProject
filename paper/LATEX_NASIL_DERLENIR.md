# Raporun LaTeX sürümü — nasıl derlenir

Rapor LaTeX kaynağı olarak da üretildi: **`paper/paper.tex`** (pandoc 3.9 ile
`paper.md`'den; başlık, özet, otomatik numaralı bölümler, tablolar `booktabs`/
`longtable`, figürler `\includegraphics`, kaynakça dahil). Yapısal olarak
doğrulandı: tüm ortamlar dengeli, 14 figür, 17 bölüm.

## En kolay yol — Overleaf (önerilir)

1. **`paper/paper_latex.zip`** dosyasını Overleaf'te **New Project → Upload Project** ile yükle.
   (Zip; `paper.tex` ve gerekli tüm figürleri `figures/` klasöründe içerir.)
2. Overleaf'te **Menu → Compiler → XeLaTeX** seç (Türkçe harfler `İ ı ğ ö` ve
   tüm semboller sorunsuz derlensin diye). **Recompile**'a bas.

> Not: `pdfLaTeX` de büyük ihtimalle derler (matematiksel semboller `−·–`
> güvenli forma çevrildi; pandoc şablonu `T1`+`utf8` ile Türkçe harfleri
> destekler). Yine de en garantili motor **XeLaTeX**'tir.

## Yerel derleme (MiKTeX / TeX Live kuruluysa)

Bu makinede LaTeX derleyici kurulu **değil**, o yüzden `.tex` burada derlenmedi.
Kurarsan (`winget install MiKTeX.MiKTeX` veya TeX Live), proje kökünden:

```powershell
# paper.tex paper/ icinde; figurler ../figures/ ve figures/ icin graphicspath ayarli
cd "C:\Users\ekrem\Desktop\Ders\deeplearning\proje\paper"
xelatex paper.tex
xelatex paper.tex   # kaynakca/referanslar icin iki kez
```

Çıktı: `paper/paper.pdf` (LaTeX ile). İlk derlemede MiKTeX eksik paketleri
otomatik indirir.

## Kaynağı yeniden üretmek

`paper.md` değişirse:

```powershell
& C:\ProgramData\Anaconda3\python.exe paper\_to_latex.py        # paper.tex
& C:\ProgramData\Anaconda3\python.exe paper\_make_latex_zip.py  # paper_latex.zip
```

## Dosyalar
- `paper/paper.tex` — LaTeX kaynağı
- `paper/paper_latex.zip` — paper.tex + figures/ (Overleaf'e tek tıkla yükle)
- `paper/paper.pdf` — (Chrome ile üretilen mevcut PDF; LaTeX'ten bağımsız)
