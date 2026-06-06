# Video Sunum — Konuşma Scriptleri (4 Kişi)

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


---


# Konuşmacı 2 — Özellik Mühendisliği, Yöntem ve Değerlendirme Tasarımı (~5-6 dk)

[Tahmini süre: ~5-6 dakika · ~7 slayt]

Çok teşekkürler [İsim 1]. [İsim 1] bize problemi, veri setini ve neden sadece doğruluğa güvenemeyeceğimizi anlattı. Şimdi sıra bende. Ben de size bu projeyi nasıl kurduğumuzu anlatacağım: önce özellik mühendisliğimizi, sonra yöntemimizi, kullandığımız altı modeli ve en sonunda da değerlendirmeyi neden dört ayrı mercekten yaptığımızı. Projede özellik mühendisliği, sızıntısız ön işleme ve ortak eğitim altyapısı benim üzerimdeydi; o kodları da göstereceğim.

## Özellik mühendisliği

[SLAYT: Tablo 3 — Mühendislik özellik tanımları]

Veri setinde zaten 23 temel değişken vardı: kredi limiti, yaş, cinsiyet, eğitim, medeni durum, geri ödeme durumu, fatura tutarları ve ödeme tutarları. Biz bunların üzerine 22 tane yorumlanabilir, yani anlamı insan tarafından kolayca okunabilen, ek özellik daha ekledik. Buradaki temel felsefemiz şuydu: her özellik şeffaf olacak ve sadece sonuç öncesi bilgiden türetilecek. Yani gelecekteki temerrüt etiketi hakkında hiçbir bilgi sızmayacak. Buna teknik olarak veri sızıntısı, yani data leakage diyoruz; biz bundan özellikle kaçındık.

Eklediğimiz özellikleri beş grupta toplayabiliriz. Birincisi, geri ödeme özetleri. Altı aylık gecikme bilgisini sıkıştırıp özetledik: en kötü gecikme, ortalama gecikme, gecikmeli ay sayısı, en son durum ve bir de basit bir trend, yani durum kötüye mi gidiyor iyiye mi. İkincisi, fatura özetleri; üçüncüsü, ödeme özetleri. Burada önemli bir gözlem vardı: altı aylık fatura sütunları birbirine çok benziyordu, ortalama ikili korelasyonları 0.886 çıktı. Yani her ayı ayrı ayrı taşımak gereksiz tekrar demekti; biz onları birkaç özetle değiştirdik.

Dördüncü grup kullanım oranları, yani fatura bölü limit. Beşinci grup ise davranışsal bayraklar. Bunlar basit evet-hayır işaretleri: herhangi bir gecikme var mı, tekrarlayan gecikme var mı, yüksek kullanım var mı, son dönemde ödeme düşük mü. Bütün oranları güvenli bölme ile, yani sıfıra bölmeyi engelleyerek ve sonuçları belli sınırlar içinde tutarak hesapladık.

Burada altını çizmek istediğim çok önemli bir tasarım kararı var: "temel" ile "temel artı mühendislik" karşılaştırmasını gelişigüzel bir ön işlem adımı olarak görmedik. Bunu planlı bir deney olarak ele aldık. Her modeli bir kez sadece temel özelliklerle, bir kez de mühendislik özellikleriyle, aynı koşullar altında eğittik. Böylece aradaki performans farkı doğrudan eklediğimiz özelliklere bağlanabilir hâle geldi.

## 💻 Kod gösterimi + canlı demo ([İsim 2])

[EKRAN: `src/features.py` — 22 mühendislik özelliğini üreten `add_engineered_features` fonksiyonu]

**[İsim 2]:** "Bu özellikleri üreten kod `features.py` içinde; hepsi sonuç öncesi bilgiden türetiliyor, oranlar güvenli bölme ile hesaplanıyor. Şimdi canlı üretelim:"

```powershell
python -c "import sys; sys.path.insert(0,'.'); from src import data, features; df=features.add_engineered_features(data.get_clean_frame()); eng=[c for c in df.columns if c.startswith('eng_')]; print('Eklenen muhendislik ozelligi sayisi:', len(eng)); print(df[['eng_pay_max','eng_n_delayed','eng_repeated_delay']].head().to_string())"
```

Beklenen çıktı:
```
[clean] dropped 35 duplicate rows
Eklenen muhendislik ozelligi sayisi: 22
   eng_pay_max  eng_n_delayed  eng_repeated_delay
0            2              2                   1
1            2              2                   1
2            0              0                   0
3            0              0                   0
4            0              0                   0
```

**[İsim 2]:** "İşte 22 yeni özellik tek bir fonksiyonla, sızıntısız biçimde üretildi. İlk iki müşteri iki ay gecikmiş ve tekrarlayan gecikme bayrağı 1 olmuş — kod EDA'da gördüğümüz davranışı birebir yakalıyor."

## Yöntem

[SLAYT: Model ailesi listesi ve veri bölünmesi]

Problemimiz ikili sınıflandırma: müşteri gelecek ay temerrüde düşecek mi düşmeyecek mi. Veriyi tek bir tabakalı, yani stratified, 60/20/20 bölünmesiyle ayırdık. Eğitim setinde 17.979, doğrulamada 5.993, testte yine 5.993 müşteri var; her bölümde temerrüt oranı aynı, yüzde 22.13.

Ön işlemenin tamamı sızıntısız. Yani her dönüşümü sadece eğitim verisinde fit ediyoruz, sonra aynısını doğrulama ve test setine uyguluyoruz. Ölçeklemeye duyarlı modeller için, yani Logistic Regression, MLP ve TabNet için StandardScaler kullandık. Ağaç tabanlı modeller için, yani Random Forest ve XGBoost için ham sayısal değerleri ve one-hot kodlanmış kategorileri verdik; çünkü ağaçlar bölme temelli öğrenir, ölçeklemeye ihtiyaç duymaz.

Sınıf dengesizliğini yeniden örnekleme yapmadan çözdük. Onun yerine sınıf ağırlıkları kullandık, XGBoost tarafında bu scale_pos_weight parametresiydi, ve buna eşik ayarını ekledik. Böylece orijinal veri dağılımını bozmadık. Hiperparametreleri küçük gridlerle ve sadece doğrulama setinde seçtik; test setine eğitim sırasında asla dokunmadık. Test setine sadece bir kez, en sonda, nihai raporlama için baktık. Tekrarlanabilirlik için de her yerde 42 sabit tohumunu, yani seed'i kullandık.

Altı model ailemiz var ve her birinin farklı bir rolü var. Majority baseline, yani çoğunluk tahmincisi, referans noktamız. Logistic Regression yorumlanabilir lineer modelimiz. Random Forest torbalama, yani bagging temelli ağaç ailesini temsil ediyor. Gradient Boosting, yani XGBoost, artırma temelli ağaç ailesi; tablo verisinde genelde çok güçlüdür. MLP standart bir ileri beslemeli sinir ağı. TabNet ise bir uzantı olarak ekledik: tabloya özel, dikkat temelli bir sinir ağı. Onunla, modern bir derin öğrenme modelinin ağaçları geçip geçemeyeceğini test ettik.

## Değerlendirme tasarımı

[SLAYT: Dört değerlendirme merceği]

Şimdi projemizin kalbine, dört değerlendirme merceğine geliyorum. Çünkü tek bir sayıyla bir kredi modeli hakkında dürüst bir yargıya varamayacağımıza inanıyoruz.

Birinci mercek standart metrikler: accuracy, precision, recall yani duyarlılık, F1, ROC-AUC ve PR-AUC. Ama dengesizlik yüzünden biz birincil ölçüt olarak accuracy'yi almıyoruz. Öne çıkardığımız PR-AUC ve recall, çünkü bunlar doğrudan azınlık sınıfını, yani temerrütleri yakalama performansını yansıtıyor.

[SLAYT: Maliyet matrisi — cost matrix]

İkinci mercek göreli maliyet modeli. Mantığımız şu: kaçırılan bir temerrüt, yani false negative, lendere ödenmemiş bakiye kadar zarar ettirir. Buna karşılık yanlış alarm, yani false positive, sadece bir fırsatın kaçması demektir. Bu yüzden Beklenen Maliyet'i şöyle tanımladık: false negative sayısı çarpı C_FN, artı false positive sayısı çarpı C_FP, bölü N. Birincil oranımız C_FN'in C_FP'ye 5'e 1 olması. Duyarlılık analizini de 2'ye 1, 5'e 1 ve 10'a 1 oranlarıyla yaptık. Çok kritik bir nokta: maliyeti en aza indiren eşikleri sadece doğrulama setinde seçtik, sonra teste sadece bir kez uyguladık. Böylece sonuçlar test setine fazla uydurularak şişirilmedi.

Üçüncü mercek kalibrasyon. Bir model iyi sıralama yapabilir ama yine de güvenilmez olasılıklar üretebilir. Bunu Brier skoru ve kalibrasyon eğrileriyle ölçtük, sonra Platt ve isotonic yöntemleriyle yeniden kalibre ettik; bu haritaları da yine sadece doğrulama setinde fit ettik. Dördüncü ve son mercek yorumlanabilirlik: lineer katsayılar, ağaç önemi, permütasyon önemi ve SHAP değerleri. Burada sorduğumuz soru şu: modellerimiz makul kredi riski sinyallerine mi dayanıyor?

İşte bu tasarımı kurduktan sonra asıl merak edilen şu: hangi model kazandı, ve maliyet açısından gerçekten ne fark yarattı? Bunu sizinle [İsim 3] paylaşacak. [İsim 3], performans ve maliyet sonuçlarını sana bırakıyorum.


---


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


---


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


---

