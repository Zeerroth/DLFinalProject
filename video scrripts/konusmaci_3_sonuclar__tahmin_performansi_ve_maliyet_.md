# Konuşmacı 3 — Sonuçlar: Tahmin Performansı ve Maliyet-Eşik Analizi (~5-6 dk)

[Tahmini süre: ~5-6 dakika / ~9 slayt]

Çok teşekkürler [İsim 2]. Veri setimizi, özellik mühendisliğimizi ve değerlendirme tasarımımızı dinledikten sonra, artık işin en heyecanlı kısmına, yani somut sonuçlara geçiyoruz. Ben size önce modellerimizin standart tahmin performansını, ardından da bizim için asıl kritik olan maliyet ve eşik analizini anlatacağım. Projede model eğitimi ve maliyet-eşik analizi benim görevimdi; o yüzden baseline modellerimizi birazdan canlı olarak da eğiteceğiz.

## Doğruluk tuzağı

[SLAYT: Tablo 5 — Standart model karşılaştırması]

İlk olarak şu "doğruluk tuzağı" dediğimiz olguyu çok net görmek istiyorum. Hatırlayın, veri setimizde temerrüt oranı yüzde 22.13. Yani aslında müşterilerin yaklaşık beşte biri bir sonraki ay temerrüde düşüyor. Şimdi düşünün: hiçbir şey öğrenmeyen, herkese "bu kişi temerrüde düşmez" diyen bir çoğunluk baseline'ı (majority baseline) kuralım. Bu modelin doğruluğu (accuracy) yüzde 77.87 çıkıyor. Kulağa etkileyici geliyor değil mi? Ama recall, yani duyarlılık, tam olarak sıfır. Yani bu model tek bir temerrüdü bile yakalamıyor. İşte bu, doğruluğun neden tek başına yanıltıcı olduğunun en çıplak kanıtı. Yüzde 78 doğruluk, sıfır temerrüt yakalama demek olabiliyor.

[SLAYT: Figür 4 — ROC eğrileri, Figür 5 — PR eğrileri]

Şimdi öğrenen modellerimize bakalım. Bizim için birincil ölçütler PR-AUC ve ROC-AUC, çünkü bunlar dengesiz veride sınıfları ne kadar iyi ayırt ettiğimizi gösteriyor. En iyi ayırt edici modelimiz, mühendislik özellikleriyle birlikte XGBoost tabanlı Gradient Boosting oldu. PR-AUC değeri 0.5597, ROC-AUC değeri ise 0.7770. Yani hem azınlık sınıfını yakalama, hem de genel sıralama kalitesinde en önde bu model. Random Forest ise ROC-AUC açısından neredeyse onunla başa baş: temel özelliklerde 0.7722. ROC ve PR eğrilerimizde de aynı sırayı görüyorsunuz; Gradient Boosting ve Random Forest eğrileri çoğu çalışma noktasında diğerlerinin üstünde duruyor.

Peki ya MLP, yani sinir ağımız? İşte burada hikaye ilginçleşiyor. MLP, tüm modeller arasında en yüksek doğruluğa sahip: 0.8133. Ama dikkat edin, eğitilen modeller içinde en düşük recall de onda: sadece 0.3831. Yani MLP, yüksek doğruluğu azınlık sınıfını az tahmin ederek kazanıyor. Pratikte bunun anlamı şu: temerrütlerin yaklaşık beşte üçünü kaçırıyor. Sahadaki bir kredi kararı için bu çok ciddi bir kör nokta. TabNet ise sıralamada en geride kaldı; onun detaylarını birazdan [İsim 4] anlatacak.

## 💻 Kod gösterimi + canlı demo ([İsim 3])

[EKRAN: `src/models.py` — model kayıt defteri ve `src/thresholding.py` — maliyet-optimal eşik seçimi]

**[İsim 3]:** "Modelleri kuran kod `models.py`, maliyet-optimal eşiği seçen kod ise `thresholding.py` içinde. Lafı uzatmayalım, baseline modellerimizi canlı eğitelim:"

```powershell
python scripts\02_baselines.py
```

Beklenen çıktı (ilk satırlar, ~6 saniye):
```
loaded: (29965, 47) | boosting backend: XGBoost
  Majority baseline            Base    PR-AUC(test)=0.2213 ROC-AUC(test)=0.5000 recall@.5=0.000 (0.02s)
  Logistic Regression          Base    PR-AUC(test)=0.5027 ROC-AUC(test)=0.7179 recall@.5=0.626 (0.36s)
  Logistic Regression          Base+Engineered  PR-AUC(test)=0.5128 ROC-AUC(test)=0.7554 ...
```

**[İsim 3]:** "Bakın, çoğunluk modeli yüzde 77.8 doğruluk alıyor ama recall'ı sıfır — yani 'doğruluk tuzağı' burada canlı canlı karşımızda. Logistic Regression ise temerrütlerin yüzde 62'sini yakalıyor."

## Temel ve mühendislik özellikleri karşılaştırması

[SLAYT: Tablo 4 — Temel ve mühendislik özelliklerinin karşılaştırması]

Şimdi kısa ama öğretici bir kıyaslama. Eklediğimiz 22 mühendislik özelliği PR-AUC'a ne kattı? En büyük kazanç Logistic Regression'da: artı 0.0100. XGBoost'ta artı 0.0094 ile çok yakın. Random Forest'ta sadece artı 0.0031. MLP'de ise hafif bir düşüş, eksi 0.0027. Buradan çıkardığımız yorum şu: açık alan bilgisi içeren özellikler en çok lineer modele yarıyor. Çünkü Logistic Regression bu davranışsal yapıyı kendi içinde temsil edemiyor, biz hazır verince büyük fayda görüyor. Ağaç tabanlı modeller ise bu yapıyı zaten ham PAY sütunlarından, yani ödeme gecikme sütunlarından kendiliğinden çıkarıyor. O yüzden onlara katkı sınırlı kalıyor.

## Maliyet-eşik analizi

[SLAYT: Tablo 6 — 5:1 oranında eşik seçimi]

Şimdi projemizin kalbine geliyoruz: maliyet-eşik analizi. Standart metrikler her şeyi varsayılan 0.5 eşiğinde ölçüyor. Ama 0.5 eşiği, kaçırılan bir temerrütle (false negative) yanlış bir alarmı (false positive) eşit maliyetli sayar. Kredilendirmede bu neredeyse hiç doğru değil. Kaçırılan temerrüt, kaybedilen bakiye demek; yanlış alarm ise sadece kaçırılmış bir fırsat. Bu yüzden biz birincil olarak 5'e 1 maliyet oranını kullandık: kaçırılan temerrüt, yanlış alarmdan beş kat pahalı.

Sonuçlar çok net: varsayılan 0.5 eşiği neredeyse hiçbir zaman optimal değil. Ağaç modellerimizde optimal eşikler 0.33 ile 0.38 aralığına düşüyor. MLP'de ise 0.16'ya kadar iniyor. Ve en çarpıcı sonuç MLP'de. Eşik ayarından en çok fayda gören model o: beklenen maliyeti yüzde 21.0 düşüyor. Recall'u ise 0.383'ten 0.724'e fırlıyor. Yani biraz önce temerrütlerin beşte üçünü kaçıran model, eşiği düzeltince çok daha kullanışlı hale geliyor.

[SLAYT: Figür 6 — eşiğe göre beklenen maliyet]

Buna karşılık, sınıf-ağırlıklı Logistic Regression zaten 0.50 eşiğinde optimumunda; ayardan kazancı yüzde sıfır. Çünkü sınıf ağırlıklandırma çalışma noktasını zaten azınlık sınıfına doğru kaydırmış. Ama burada önemli bir ayrım var: MLP'nin yüzdesel iyileşmesi en büyük olsa da, mutlak en düşük beklenen maliyet onda değil. 5'e 1 oranında en düşük mutlak beklenen maliyeti temel XGBoost modeli veriyor: 0.5685. Yani göreceli kazanç ayrı şey, mutlak en iyi karar ayrı şey.

## Maliyet oranı duyarlılığı

[SLAYT: Figür 7 — maliyet oranı duyarlılığı, Tablo 7]

Son olarak, "ya 5'e 1 varsayımımız yanlışsa?" sorusunu test ettik. Maliyet oranını 2'ye 1, 5'e 1 ve 10'a 1 olarak taradık. Genel örüntü şu: oran arttıkça, yani kaçırılan temerrüdü daha ağır cezalandırdıkça, eşikler düşüyor, recall yükseliyor, ama yanlış alarmlar patlıyor. Aşırı uç bir örnek: 10'a 1 oranında Logistic Regression'ın eşiği 0.03'e çöküyor. Bu durumda temerrütlerin yüzde 99.85'ini yakalıyor, ama bunun bedeli 4.646 yanlış alarm. Yani neredeyse herkesi işaretliyor.

Bizim için kritik olan sonuç ise sıralamanın istikrarı. Ağaç modelleri 5'e 1 ve 10'a 1 oranlarında en düşük maliyeti koruyor. Sadece en yumuşak oran olan 2'ye 1'de Random Forest çok küçük bir farkla öne geçiyor: 0.3117'ye karşı 0.3135. Bunun pratik anlamı şu: XGBoost tercihimiz, özellikle kaçırılan temerrüdün ağır cezalandırıldığı yüksek oranlarda sağlam ve güvenilir; yani 5'e 1 seçimimizin bir tesadüfü değil.

Özetle, ağaç tabanlı modellerimiz hem ayırt etme gücünde hem de karar maliyetinde en kullanışlı seçenek olarak öne çıkıyor; doğruluk ise burada bizi aktif olarak yanıltan bir ölçüt. Ama performans ve maliyet hikayenin tamamı değil. Bir modelin verdiği olasılıklar gerçekten güvenilir mi? Kararları hangi sinyallere dayandırıyor? Ve TabNet ile genel değerlendirmede ne görüyoruz? Bunları anlatmak üzere sözü [İsim 4]'e bırakıyorum; olasılık güvenilirliği yani kalibrasyon, yorumlanabilirlik, TabNet ve genel değerlendirmeyi sizinle paylaşacak.
