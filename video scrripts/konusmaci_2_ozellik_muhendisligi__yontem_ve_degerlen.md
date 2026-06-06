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
