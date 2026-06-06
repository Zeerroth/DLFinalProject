# Konuşmacı 4 — Kalibrasyon, Yorumlanabilirlik, TabNet, Tartışma ve Sonuç (~5-6 dk)

[Tahmini süre: ~5-6 dakika · yaklaşık 7-8 slayt]

Çok teşekkürler [İsim 3]. Maliyet ve eşik analizini bize çok güzel anlattın. Şimdi ben de son üç merceği toparlayacağım: olasılıkların ne kadar güvenilir olduğunu, modellerin neye dayanarak karar verdiğini, ve son olarak TabNet uzantımızı. Projede kalibrasyon, yorumlanabilirlik, TabNet uzantısı ve nihai derleme ile rapor yazımı benim sorumluluğumdaydı; nihai sonuçları da birazdan canlı göstereceğim. Ardından hepsini birleştirip projemizin sonucunu bağlayacağım.

## Kalibrasyon: iyi bir sıralayıcı, kötü bir olasılık tahmincisi olabilir

[SLAYT: Tablo 8 — kalibrasyon öncesi ve sonrası Brier skorları]

Buraya kadar modelleri hep sıralama ve eşik açısından konuştuk. Ama kredi kararlarında çoğu zaman doğrudan tahmin edilen temerrüt olasılığını kullanırız. Yani "bu müşteri yüzde kaç olasılıkla batar" sorusunun cevabına güvenmemiz gerekir. Bunu ölçmek için Brier skorunu kullandık; düşük olması daha iyi, yani olasılıklar gerçeğe daha yakın demek.

Burada çok ilginç bir ayrışmayla karşılaştık. Ham, yani kalibre edilmemiş olasılıklara baktığımızda en iyi Brier skorunu MLP veriyor: 0.1389. Oysa MLP'nin PR-AUC'u, yani azınlık sınıfını yakalama gücü diğerlerinden düşüktü. Buna karşılık en iyi sınıflandırıcımız olan XGBoost, ham olasılıklarda kötü kalibre: 0.1792. Logistic Regression ise en kötüsü, 0.2055. Yani en iyi sıralayan model, otomatik olarak en güvenilir olasılıkları üreten model değil.

[SLAYT: Figür 8 — kalibrasyon eğrileri; Figür 8b — XGBoost kalibrasyon öncesi/sonrası]

Peki bunu düzeltebilir miyiz? Evet, hem de basit bir adımla. İki yöntem denedik: Platt ölçekleme ve isotonic regresyon. Önemli nokta şu: bu kalibrasyon haritalarını validation, yani doğrulama seti üzerinde eğitip, sonra bir kez test setine uyguladık. Test setine asla fit etmedik. Sonuç çok net. XGBoost 0.1792'den 0.1368'e düştü. Logistic Regression 0.2055'ten 0.1431'e geldi. Random Forest da 0.1630'dan 0.1369'a indi. Zaten iyi kalibre olan MLP ise neredeyse hiç kıpırdamadı, 0.1389'dan 0.1381'e.

Sonuçta kalibrasyondan sonra en iyi Brier skoru artık XGBoost'un. Yani buradaki mesaj şu: sınıflandırma kalitesi ile olasılık güvenilirliği birbirinden ayrı iki özellik. İyi bir sıralayıcı kötü kalibre olabilir, ama basit bir kalibrasyon adımı, modeli yeniden eğitmeden bunu düzeltir. Kredi riskinde olasılıklar eşiklere ve risk kararlarına girdiği için, kalibrasyonu varsaymak yerine kontrol edip düzeltmek gerekiyor.

## Yorumlanabilirlik: modeller mantıklı sinyallere mi dayanıyor?

[SLAYT: Figür 9 — XGBoost özellik önemi; Figür 9a — Logistic Regression katsayıları]

İkinci merceğimiz yorumlanabilirlik. Burada sorduğumuz soru şu: modelimiz akla yatkın kredi-risk sinyallerine mi dayanıyor, yoksa rastgele şeylere mi? Cevap çok tutarlı çıktı. Tüm modellerde son geri ödeme davranışı baskın.

XGBoost'un özellik önemini gruplara ayırdığımızda, önemin yüzde 63.6'sı tek başına geri ödeme durumu değişkenlerinden geliyor. Geri kalanı çok daha küçük: demografik bilgiler yüzde 13.1, ödeme tutarları yüzde 12.3, fatura tutarları yüzde 8.5, kredi limiti ise sadece yüzde 2.5. En önemli tek değişken ise üç modelde de aynı: PAY_0, yani en güncel geri ödeme durumu. Logistic Regression'da bu değişkenin katsayısı +0.60, modeldeki en büyük pozitif ağırlık. Yani son gecikme arttıkça temerrüt olasılığı, yorumlanabilir ve tutarlı bir yönde yükseliyor.

[SLAYT: Figür 10 — XGBoost için SHAP özeti]

Bunun tek bir önem tanımının yan etkisi olmadığını da gösterdik. Permütasyon önemi de PAY_0'ı birinci sıraya koyuyor. SHAP analizi de aynı şeyi doğruluyor. Yani split temelli önem, permütasyon önemi, SHAP ve doğrusal katsayı, hepsi aynı değişkende buluşuyor. Mühendislik özelliklerimiz arasında da en faydalıları gecikme özetleri: eng_pay_max 0.239, eng_n_delayed 0.182, eng_repeated_delay 0.114. Bunların hepsi gecikme davranışının kompakt özetleri. Ve en güzeli, bu sonuçlar EDA bulgularımızla birebir örtüşüyor: modeller mantıklı kredi-risk sinyallerine dayanıyor.

## TabNet uzantısı: bilgilendirici bir negatif sonuç

[SLAYT: Tablo 10 — TabNet ve çekirdek modeller karşılaştırması]

Üçüncü olarak, projemizin uzantısı olan TabNet'e geçelim. TabNet, tablo verisi için özel olarak tasarlanmış, dikkat mekanizmalı modern bir sinir ağı mimarisi. Sorduğumuz soru basitti: acaba böyle özel bir derin öğrenme modeli, artırma ağaçlarını geçebilir mi?

Eğitim ucuzdu: CPU üzerinde 210 saniyede eğitildi ve 96. epokta erken durdu. Ama test sonuçları sıra dışı değildi. Test PR-AUC 0.5239, ROC-AUC ise 0.7634. Bu rakamlar TabNet'i sahanın gerisine yerleştiriyor. PR-AUC'u, XGBoost'un 0.5503 ve 0.5597'sinin de, Random Forest'ın 0.5487'sinin de altında. Bunu bir başarısızlık değil, bilgilendirici bir negatif sonuç olarak çerçeveliyoruz: bu yapılandırılmış kredi verisinde, amaca özel bir sinir mimarisi bile artırma ağaçlarını geçemiyor. Tabii sınırlı bir hiperparametre bütçesiyle çalıştığımızı da unutmuyoruz.

## Tartışma: kazanan, merceğe göre değişiyor

[SLAYT: Mercek bazlı kazananlar tablosu]

Şimdi her şeyi birleştirelim. Projemizin özü şu: "en iyi model" diye tek bir cevap yok; kazanan, hangi mercekten baktığınıza göre değişiyor. Doğruluğa, yani accuracy'ye bakarsanız kazanan MLP. Ama PR-AUC, 5'e 1 oranındaki beklenen maliyet ve kalibre Brier skorunda kazanan XGBoost. Ham, kalibre edilmemiş Brier'de yine MLP öne çıkıyor. Yorumlanabilirlikte ise Logistic Regression en şeffaf model.

Bu da tezimizin tam kalbi. Eğer naif bir şekilde sadece doğruluğa baksaydık MLP'yi seçerdik; ama o model temerrütlerin yalnızca yüzde 38'ini yakalıyor. Eşik ayarı önemli, özellikle MLP için. Kalibrasyon ayrı bir kalite boyutu. Ve genel olarak ağaçlar, bu veride nöral modelleri yeniyor.

Elbette kısıtlarımız da var ve bunları açıkça söylüyoruz. Tek bir veri seti kullandık. Maliyet modelimiz göreli, kuruma özgü gerçek para kayıpları değil. Hiperparametre bütçemiz sınırlıydı. Ve bu çalışma bir adillik ya da regülasyon denetimi değil.

## 💻 Kod gösterimi + canlı demo ([İsim 4])

[EKRAN: `src/metrics.py` — beklenen maliyet fonksiyonu ve `notebooks/05` — kalibrasyon adımı]

**[İsim 4]:** "Beklenen maliyeti ve kalibrasyonu hesaplayan kod `metrics.py` ile 05 numaralı not defterinde. Tüm bu sonuçları tek bir özet dosyasına yazdırıyoruz; canlı görelim:"

```powershell
type results\results_summary.md
```

Beklenen çıktı (öne çıkanlar):
```
- Best PR-AUC: **Gradient Boosting** (0.5597)
- Lowest expected cost @5:1: **Gradient Boosting** (0.5685)
- Largest threshold-tuning benefit: **MLP** (21.0% cost reduction, opt threshold 0.16)
## Lens winners
- Accuracy: **MLP**
- PR-AUC / Expected cost / Brier (recalibrated): **Gradient Boosting**
- Brier (uncalibrated): **MLP**
```

**[İsim 4]:** "Ve son olarak ürettiğimiz görseller ile nihai raporumuzu da açalım."

```powershell
Invoke-Item figures\fig08_calibration.png
Invoke-Item paper\paper.pdf
```

**[İsim 4]:** "Gördüğünüz gibi her mercekte kazanan değişiyor — projemizin özü tam da bu."

## Sonuç

[SLAYT: Sonuç]

Toparlayalım. Bu projede tek bir tezi sınadık: kredi temerrüt tahmini doğruluğun ötesinde değerlendirilmeli. Ve gerçekten de doğruluk tek başına yanıltıcı çıktı. Pratik mercekler sonucu değiştiriyor: model sıralaması, ölçüte göre gerçekten yer değiştiriyor. Karar açısından önemli mercekler bir bütün olarak XGBoost'u öne çıkarırken, doğruluk MLP'yi, yorumlanabilirlik ise Logistic Regression'ı işaret etti. En önemli çıkarımımız şu: model seçimi tek bir metriğe değil, kararın bağlamına bağlıdır.

Bizi dinlediğiniz için çok teşekkür ederiz. Sorularınızı memnuniyetle yanıtlarız.
