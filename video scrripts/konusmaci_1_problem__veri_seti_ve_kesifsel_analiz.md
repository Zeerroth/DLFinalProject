# Konuşmacı 1 — Problem, Veri Seti ve Keşifsel Analiz (~5-6 dk)

[Tahmini süre: yaklaşık 5-6 dakika · 8 slayt]

[SLAYT: Başlık — "Doğruluğun Ötesinde: Kredi Temerrüt Tahmini için Makine Öğrenmesi Modellerinin Pratik Değerlendirmesi"]

Herkese merhaba. Ben [İsim 1]. Bugün [İsim 2], [İsim 3] ve [İsim 4] ile birlikte dönem projemizi sizlere sunacağız. Projemizin başlığı: "Doğruluğun Ötesinde: Kredi Temerrüt Tahmini için Makine Öğrenmesi Modellerinin Pratik Değerlendirmesi". Sunumumuzun bu ilk bölümünde ben problemimizi, kullandığımız veri setini ve keşifsel veri analizimizi anlatacağım. Projede de veri toplama, temizleme ve keşifsel analiz kısmı benim sorumluluğumdaydı; bu yüzden ilgili kodu birazdan canlı da göstereceğim.

## Problem: Kredi temerrüt tahmini bir karar-destek problemidir

Önce şunu netleştirelim: kredi temerrüt tahmini nedir? Temerrüt, bir müşterinin önümüzdeki ay borcunu ödeyememesi demek. Bankalar her gün şu soruyu soruyor: Kime kredi verelim, kimin limitini uzatalım? İşte burada devreye temerrüt tahmini giriyor. Bu aslında teknik anlamda bir ikili sınıflandırma problemi: her müşteri için "temerrüde düşecek" ya da "düşmeyecek" diye tahmin yapıyoruz. Ama bizim için kritik nokta şu: bu sadece bir sınıflandırma problemi değil, bir karar-destek problemidir. Çünkü modelin çıktısı, gerçek parasal sonuçları olan bir kredi kararına dönüşüyor.

## Neden "accuracy" tek başına yetmez? — Doğruluk tuzağı

[SLAYT: Figür 1 — Sınıf dağılımı]

Şimdi projemizin can alıcı noktasına geliyoruz. Çoğu çalışma bu problemi sadece "accuracy", yani doğruluk üzerinden değerlendiriyor. Biz ise bunun yanıltıcı olduğunu göstermek istiyoruz. Neden? Çünkü sınıflarımız dengesiz. Veri setimizde müşterilerin sadece yüzde 22.13'ü temerrüde düşüyor. Yani yaklaşık her beş müşteriden biri. Geri kalan büyük çoğunluk borcunu ödüyor.

Bu dengesizlik şuna yol açıyor: Düşünün ki çok basit bir model kuralım. Bu model herkese körü körüne "temerrüde düşmeyecek" desin. Hiçbir şey öğrenmesin, sadece çoğunluğu söylesin. Biz buna Majority baseline, yani çoğunluk modeli diyoruz. Bu model yüzde 77.87 doğruluk elde ediyor. Kulağa etkileyici geliyor, değil mi? Neredeyse yüzde 78 doğruluk. Ama recall, yani duyarlılık değeri tam olarak sıfır. Recall, gerçek temerrütlerin ne kadarını yakaladığımızı ölçer. Bu modelin recall'ı sıfır demek, hiçbir temerrüdü yakalamıyor demek. Tek bir riskli müşteriyi bile tespit edemiyor.

İşte biz buna "doğruluk tuzağı" diyoruz. Yüzde 78 gibi yüksek görünen bir doğruluk, aslında işe yarayan hiçbir şey yapmayan bir modele ait olabilir. Bir model, tam da en çok önem verdiğimiz azınlık sınıfını, yani temerrütleri, yetersiz tahmin ederek yüksek doğruluk kazanabilir. Bu yüzden doğruluk tek başına bu problemde yanıltıcı bir ölçüttür.

## Asimetrik maliyet: kaçırılan temerrüt çok daha pahalı

Bir ikinci kritik nokta daha var: hatalarımızın maliyeti eşit değil. İki tür hata yapabiliriz. Birincisi, false negative, yani kaçırılan temerrüt. Riskli bir müşteriyi "güvenli" diye işaretliyoruz, sonra o müşteri borcunu ödemiyor. Banka tüm ödenmemiş bakiyeyi kaybediyor. İkincisi, false positive, yani yanlış alarm. Aslında güvenli olan bir müşteriyi "riskli" diye işaretliyoruz. Bunun maliyeti sadece kaçırılan bir kredi fırsatı veya gereksiz bir inceleme.

Görüyorsunuz ki bu iki hata hiç de eşit değil. Kaçırılan bir temerrüdün maliyeti, yanlış bir alarmın maliyetinden çok daha yüksek. Bu yüzden modelimiz bu iki hatayı aynı kefeye koymamalı. Bu asimetrik maliyet, projemizin değerlendirme tasarımının temelini oluşturuyor.

## Araştırma sorumuz

Tüm bunlar bizi şu merkezi araştırma sorusuna götürüyor: "Yapılandırılmış kredi-risk verisi üzerinde, tahmin performansı, göreli hata maliyeti, olasılık kalibrasyonu ve yorumlanabilirlik açısından değerlendirildiğinde, hangi model ailesi en kullanışlı kredi temerrüt tahminini sağlar?" Dikkat ederseniz soruda sadece doğruluk yok. Tam dört farklı kriter var.

## Dört değerlendirme merceği

[SLAYT: Dört değerlendirme merceği]

İşte bu yüzden her modeli dört ayrı mercekten değerlendiriyoruz. Şimdi sadece isimlerini söyleyeyim, detaylarını [İsim 2] anlatacak. Birincisi tahmin performansı. İkincisi maliyet-duyarlı eşik analizi. Üçüncüsü olasılık kalibrasyonu. Ve dördüncüsü yorumlanabilirlik. Bu dört mercek, projemizin "doğruluğun ötesine" geçme iddiasının omurgasını oluşturuyor.

## Veri seti

[SLAYT: Tablo 1 — Veri seti ve bölme özeti]

Şimdi veri setimize geçelim. Çalışmamızda UCI Default of Credit Card Clients veri setini kullandık. Bu, Tayvanlı kredi kartı sahiplerine ait herkese açık bir kıyaslama veri seti. Ham veride 30.000 satır vardı. Biz bunların içinde 35 tane birebir tekrar eden satır tespit edip çıkardık. Geriye 29.965 benzersiz müşteri kaldı. Sevindirici bir nokta: hiç eksik veri yok.

Özelliklerimiz beş anlamlı gruba ayrılıyor. Birinci grup kredi limiti. İkinci grup demografik bilgiler: cinsiyet, eğitim, medeni durum ve yaş. Üçüncü grup, ki en önemlisi, geri ödeme durumu. Bunlar PAY_0 ve PAY_2'den PAY_6'ya kadar olan sütunlar. PAY_0 en güncel ayı, yani Eylül'ü gösteriyor. İlginç bir kaynak özelliği olarak veri setinde PAY_1 yok. Dördüncü grup fatura tutarları, beşinci grup ise ödeme tutarları.

Veriyi yüzde 60, yüzde 20, yüzde 20 oranında, katmanlı, yani stratified biçimde böldük. Bu da 17.979 eğitim, 5.993 doğrulama ve 5.993 test örneği demek. Katmanlı bölme sayesinde yüzde 22.13'lük temerrüt oranı her üç parçada da korunuyor.

## Keşifsel veri analizi

[SLAYT: Figür 2 — PAY_0'a göre temerrüt oranı]

Peki veride ne gördük? En güçlü sinyal, açık ara, güncel geri ödeme durumu. Figür 2'ye bakalım. PAY_0 koduna göre temerrüt oranını çizdik. Müşteri durumu iyiyken oran düşük ve düz: kod 0'da, yani devreden kredide, temerrüt oranı yüzde 12.8. Ama ödeme gecikmeye başlar başlamaz oran fırlıyor. Bir ay gecikmede yüzde 34.0. İki ay gecikmede yüzde 69.1. Üç ay gecikmede yüzde 75.8. Yani bu doğrusal bir ilişki değil, keskin bir eşik etkisi. Müşteri geciktiği anda risk patlıyor. Bu şekil, doğrusal olmayan eşikleri temsil edebilen ağaç tabanlı modelleri açıkça avantajlı kılıyor.

Demografik değişkenlere gelince, bunlar zayıf sinyal taşıyor. Cinsiyete göre fark çok küçük, eğitime göre de öyle. Yani davranış, demografiden çok daha belirleyici.

[SLAYT: Figür 3 — Mühendislik bayrakları]

Bir de türettiğimiz basit risk bayraklarına bakalım, Figür 3'te. any_delay bayrağı, yani "herhangi bir gecikme var mı" bayrağı, iki sınıfı net biçimde ayırıyor: gecikme yoksa temerrüt oranı yüzde 11.7, gecikme varsa yüzde 42.8. repeated_delay, yani tekrarlayan gecikme bayrağı daha da keskin: yüzde 15.0'a karşı yüzde 52.8. Bu kadar basit göstergeler, riski tek bir bayrakla çok temiz ayırıyor.

Son bir gözlem: altı aylık fatura tutarı sütunları birbirine çok benziyor. Aralarındaki ortalama korelasyon 0.886. Yani fazlasıyla tekrarlı. Bu da bizi, altı sütunu tek tek beslemek yerine onları özetlemeye yöneltti.

## 💻 Kod gösterimi + canlı demo ([İsim 1])

[EKRAN: `src/data.py` — veriyi yükleyen, temizleyen ve tabakalı bölen kod]

**[İsim 1]:** "Bu işi yapan kod `data.py` içinde. İsterseniz çıktısını canlı görelim: veriyi yüklüyorum ve PAY_0'a, yani son ödeme gecikmesine göre temerrüt oranını hesaplatıyorum."

```powershell
python -c "import sys; sys.path.insert(0,'.'); import pandas as pd; from src import config as C; df=pd.read_parquet(C.PROCESSED_PARQUET); print('Satir:', len(df), '| Temerrut orani:', round(df[C.TARGET].mean(),4)); print(df.groupby('PAY_0')[C.TARGET].mean().round(3).head(6).to_string())"
```

Beklenen çıktı:
```
Satir: 29965 | Temerrut orani: 0.2213
PAY_0
-2    0.132
-1    0.168
 0    0.128
 1    0.340
 2    0.691
 3    0.758
```

**[İsim 1]:** "Görüyorsunuz: gecikme bir aya çıktığı anda temerrüt oranı yüzde 13'lerden yüzde 34'e fırlıyor — slaytta gördüğümüz o keskin sıçramayı canlı da doğrulamış olduk."

## Devir

Özetle: problemimiz dengesiz, hataların maliyeti asimetrik ve doğruluk tek başına bizi yanıltıyor. Bu yüzden dört mercekli bir değerlendirme tasarladık. Şimdi sözü [İsim 2]'ye bırakıyorum. [İsim 2] bize yöntemimizi ve bu dört mercekli değerlendirme tasarımını detaylarıyla anlatacak. Buyur [İsim 2].
