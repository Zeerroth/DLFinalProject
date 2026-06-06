export const meta = {
  name: 'draft-video-scripts',
  description: 'Draft 4 detailed Turkish video-presentation speaking scripts (one per speaker), grounded in verified results',
  phases: [{ title: 'Draft', detail: 'one agent per speaker, grounded in paper/_facts.md + paper/paper.md' }],
}

const FACTS = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/paper/_facts.md'
const PAPER = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/paper/paper.md'

const SHARED = `Bir ders projesinin VİDEO SUNUMU için bir konuşmacının TÜRKÇE konuşma metnini (sözlü anlatım scripti) yazıyorsun.
Proje başlığı: "Doğruluğun Ötesinde: Kredi Temerrüt Tahmini için Makine Öğrenmesi Modellerinin Pratik Değerlendirmesi".

ÖNCE şu dosyaları Read aracıyla oku (gerçek sayıların TEK kaynağı):
- ${FACTS}  (tüm doğrulanmış rakamlar — SADECE bunları kullan, sayı uydurma)
- ${PAPER}  (tam anlatı, derinlik için)

TARZ ve KURALLAR (kesin):
- Dil: doğal, akıcı, SÖZLÜ Türkçe. Sanki kameraya/dinleyiciye konuşuyormuş gibi. Birinci çoğul: "biz", "projemizde", "modelimiz".
- Bu OKUNACAK bir metin: cümleler net ve telaffuz edilebilir olsun. Çok uzun, iç içe cümlelerden kaçın.
- Teknik terimler gerektiğinde İngilizce kalabilir ama Türkçe karşılığıyla açıkla: PR-AUC, recall (duyarlılık), threshold (eşik), calibration (kalibrasyon), false negative (kaçırılan temerrüt) gibi.
- Sayıları SADECE _facts.md'den al; doğru ve birebir kullan (örn. PR-AUC 0.5597, temerrüt oranı %22.13). ASLA uydurma.
- Sunumu zenginleştirmek için ekrana ne geleceğini köşeli parantezle belirt: [SLAYT: Figür 2 — PAY_0'a göre temerrüt oranı] gibi. İlgili figür/tablo numaralarını _facts.md ve paper.md'deki referanslara göre kullan.
- Konuşmacı isimleri yerine [İsim 1], [İsim 2], [İsim 3], [İsim 4] yer tutucularını kullan (ekip sonradan dolduracak).
- Çıktı: SADECE bu konuşmacının metni, ham Markdown. Diğer konuşmacıların bölümünü yazma.
- Yapı: en üstte "# Konuşmacı N — <Başlık> (~X dk)" satırı, sonra varsa kısa "[Tahmini süre / slayt sayısı]" notu, sonra konuşma metni doğal paragraflar/işaretler hâlinde. Gerekirse alt başlıklar kullan.
- Hedef uzunluk: yaklaşık 750-1000 kelime (yaklaşık 5-6 dakikalık konuşma). DETAYLI olsun.
- Geçişler önemli: belirtilen açılış ve kapanış (devretme) cümlelerini MUTLAKA kullan ki 4 konuşmacı birbirine akıcı bağlansın.`

const SPEAKERS = [
  { id: 1, title: 'Problem, Veri Seti ve Keşifsel Analiz', open:
    `Sunumu SEN açıyorsun. İlk cümlelerde ekibi ve proje başlığını tanıt (kısaca, "[İsim 1], [İsim 2], [İsim 3] ve [İsim 4] olarak ... projemizi sunacağız" gibi).`,
    close: `Kapanışta sözü 2. konuşmacıya devret: yöntem ve değerlendirme tasarımını anlatacağını söyleyerek "[İsim 2]" yer tutucusuyla bağla.`,
    scope:
    `Kapsam:
    - Problem: kredi temerrüt tahmini nedir ve neden bir karar-destek problemidir (bankalar kime kredi verecek/uzatacak).
    - Neden "accuracy" tek başına yetmez: sınıf dengesizliği (%22.13 temerrüt), Majority baseline %77.87 doğruluk ama recall 0.000 — yani hiçbir temerrütü yakalamıyor. Bunu "doğruluk tuzağı" olarak anlat.
    - Asimetrik maliyet: kaçırılan temerrüt (false negative) yanlış alarmdan (false positive) çok daha pahalı.
    - Araştırma sorusunu açıkça söyle (paper.md Giriş'teki soru).
    - 4 değerlendirme merceğini SADECE isim olarak tanıt (tahmin performansı, maliyet-duyarlı eşik, kalibrasyon, yorumlanabilirlik) — detayını 2. konuşmacı verecek.
    - Veri seti: UCI Default of Credit Card Clients; 30.000 ham satır → 35 tekrar atılınca 29.965; eksik veri yok; 5 özellik grubu (kredi limiti, demografik, geri ödeme durumu PAY_0/PAY_2..PAY_6, fatura tutarları, ödeme tutarları). 60/20/20 stratified bölme (17.979 / 5.993 / 5.993).
    - EDA bulguları: PAY_0'a göre temerrüt oranı (kod 0'da %12.8; 1 ay gecikmede %34.0; 2 ayda %69.1; 3 ayda %75.8) — gecikme başlayınca keskin sıçrama. Demografik değişkenler zayıf sinyal. Mühendislik bayrakları ayırıyor (any_delay %11.7 vs %42.8; repeated_delay %15.0 vs %52.8). Aylık fatura sütunları çok benzer (korelasyon 0.886).
    - Slayt önerileri: Figür 1 (sınıf dağılımı), Figür 2 (PAY_0'a göre temerrüt), Figür 3 (mühendislik bayrakları), Tablo 1 (bölme özeti).` },
  { id: 2, title: 'Özellik Mühendisliği, Yöntem ve Değerlendirme Tasarımı', open:
    `Açılışta 1. konuşmacıya teşekkür et ve senin yöntem/tasarımı anlatacağını söyle.`,
    close: `Kapanışta sözü 3. konuşmacıya devret: performans ve maliyet sonuçlarını paylaşacağını söyleyerek "[İsim 3]" ile bağla.`,
    scope:
    `Kapsam:
    - Özellik mühendisliği: 23 temel değişkene ek 22 yorumlanabilir özellik. Gruplar: geri ödeme özetleri (en kötü/ortalama gecikme, gecikmeli ay sayısı, son durum, trend), fatura özetleri, ödeme özetleri, kullanım oranları (fatura/limit), ödeme-fatura oranları, davranışsal bayraklar (any_delay, repeated_delay, high_util, low_recent_payment). Hepsi SONUÇ ÖNCESİ bilgiden türetildi (veri sızıntısı yok); oranlar güvenli bölme + sınırlama ile. "base vs base+engineered" planlı bir deney olarak ele alındı.
    - Yöntem: ikili sınıflandırma; stratified 60/20/20; sızıntısız ön işleme — her dönüşüm SADECE eğitim verisinde fit edilip val/test'e uygulanır. Ölçek gerektiren modeller (Logistic Regression, MLP, TabNet) için StandardScaler; ağaç modelleri (Random Forest, XGBoost) için ham sayısal + one-hot kategorik. Sınıf dengesizliği yeniden örnekleme yerine class weight (XGBoost'ta scale_pos_weight) + eşik ayarıyla çözüldü. Küçük hiperparametre gridleri SADECE validation'da seçildi; test'e dokunulmadı. Tekrarlanabilirlik için seed 42.
    - 6 model ailesi ve rolleri: Majority baseline (referans), Logistic Regression (yorumlanabilir lineer), Random Forest (torbalama ağaç), Gradient Boosting / XGBoost (artırma ağaç, tablo verisinde güçlü), MLP (standart sinir ağı), TabNet (uzantı — özel dikkat-temelli tablo sinir ağı).
    - 4 değerlendirme merceğinin DETAYI: (1) standart metrikler — accuracy/precision/recall/F1/ROC-AUC/PR-AUC; dengesizlik yüzünden PR-AUC ve recall öne çıkar, accuracy birincil değil. (2) Göreli maliyet modeli — Beklenen Maliyet = (FN·C_FN + FP·C_FP)/N; birincil oran C_FN:C_FP = 5:1, duyarlılık 2:1/5:1/10:1; eşikler validation'da seçilip test'e BİR KEZ uygulanır. (3) Kalibrasyon — Brier skoru, kalibrasyon eğrileri, Platt ve isotonic. (4) Yorumlanabilirlik — katsayılar, ağaç önemi, permütasyon önemi, SHAP.
    - Slayt önerileri: maliyet matrisi (cost matrix), model ailesi listesi, Tablo 3 (mühendislik özellik tanımları).` },
  { id: 3, title: 'Sonuçlar: Tahmin Performansı ve Maliyet-Eşik Analizi', open:
    `Açılışta 2. konuşmacıya teşekkür et ve artık somut sonuçlara geçtiğini söyle.`,
    close: `Kapanışta sözü 4. konuşmacıya devret: olasılık güvenilirliği (kalibrasyon), yorumlanabilirlik, TabNet ve genel değerlendirmeyi anlatacağını söyleyerek "[İsim 4]" ile bağla.`,
    scope:
    `Kapsam:
    - Standart performans (Tablo 5): Majority baseline %77.87 doğruluk ama 0 recall — doğruluk tuzağını somutlaştır. Öğrenen modeller arasında en iyi ayırt edici XGBoost + mühendislik özellikleri: PR-AUC 0.5597, ROC-AUC 0.7770. Random Forest ROC-AUC'ta neredeyse eşit (0.7722). MLP en yüksek doğruluk 0.8133 AMA eğitilen modeller içinde en düşük recall 0.3831 — azınlık sınıfını az tahmin ederek doğruluk kazanıyor (temerrütlerin ~5'te 3'ünü kaçırıyor). TabNet en geride (detayı 4. konuşmacı verecek). [SLAYT: Figür 4 ROC eğrileri, Figür 5 PR eğrileri].
    - Base vs engineered (Tablo 4): PR-AUC kazancı Logistic Regression +0.0100 (en büyük), XGBoost +0.0094, Random Forest +0.0031, MLP -0.0027. Yorum: açık alan özellikleri en çok LINEER modele yarıyor; ağaçlar bu yapıyı zaten ham PAY_* sütunlarından çıkarıyor.
    - Maliyet-eşik analizi (Tablo 6): varsayılan 0.5 eşiği nadiren optimal. Optimal eşikler ağaçlarda 0.33-0.38, MLP'de 0.16'ya kadar düşüyor. MLP eşik ayarından EN ÇOK faydalanıyor: beklenen maliyet %21.0 düşüyor, recall 0.383'ten 0.724'e çıkıyor. Sınıf-ağırlıklı Logistic Regression zaten 0.50'de optimumda (%0 değişim). En düşük mutlak beklenen maliyet @5:1 = XGBoost base, 0.5685. [SLAYT: Figür 6 — eşiğe göre beklenen maliyet].
    - Maliyet oranı duyarlılığı (Tablo 7): oran 2→5→10 arttıkça eşikler düşer, recall artar, yanlış alarmlar (FP) patlar. 10:1'de Logistic Regression eşiği 0.03'e çöküyor: temerrütlerin %99.85'ini yakalıyor ama 4.646 yanlış alarm üretiyor. Ağaçlar 5:1 ve 10:1'de en düşük maliyette; 2:1'de Random Forest çok az farkla önde (0.3117 vs 0.3135). Yani XGBoost tercihi, kaçırılan temerrütün ağır cezalandırıldığı yüksek oranlarda sağlam. [SLAYT: Figür 7 — maliyet oranı duyarlılığı].` },
  { id: 4, title: 'Kalibrasyon, Yorumlanabilirlik, TabNet, Tartışma ve Sonuç', open:
    `Açılışta 3. konuşmacıya teşekkür et.`,
    close: `Sunumu SEN kapatıyorsun: net bir sonuç paragrafı + dinleyiciye teşekkür ("Bizi dinlediğiniz için teşekkür ederiz" gibi) ile bitir.`,
    scope:
    `Kapsam:
    - Kalibrasyon (Tablo 8): Önemli bir ayrışma var. MLP en iyi KALİBRE EDİLMEMİŞ Brier skoruna sahip (0.1389) ama PR-AUC'u düşük; XGBoost en iyi sınıflandırıcı olmasına rağmen ham olasılıkları kötü kalibre (0.1792); Logistic Regression en kötü ham (0.2055). Platt ve isotonic (validation'da fit edilip test'e uygulanır) XGBoost'u 0.1368'e, Logistic Regression'ı 0.1431'e çekiyor. Kalibrasyon sonrası XGBoost en iyi Brier. Mesaj: sınıflandırma kalitesi ile olasılık güvenilirliği AYRI şeyler; iyi bir sıralayıcı kötü kalibre olabilir ve basit bir kalibrasyon adımı bunu düzeltir. [SLAYT: Figür 8 kalibrasyon eğrileri, Figür 8b XGBoost kalibrasyon öncesi/sonrası].
    - Yorumlanabilirlik (Tablo 9): Tüm modellerde tutarlı tablo — son geri ödeme davranışı baskın. XGBoost öneminin %63.6'sı geri ödeme durumu değişkenlerinden; demografik %13.1, ödeme %12.3, fatura %8.5, kredi limiti %2.5. En önemli tek değişken her modelde PAY_0 (Logistic Regression katsayısı +0.60). En faydalı mühendislik özellikleri: eng_pay_max (0.239), eng_n_delayed (0.182), eng_repeated_delay (0.114). Permütasyon önemi ve SHAP da PAY_0'ı doğruluyor — yani sonuç tek bir önem tanımının yan etkisi değil. Bu, EDA bulgularıyla tutarlı: modeller makul kredi-risk sinyallerine dayanıyor. [SLAYT: Figür 9 XGBoost önem, Figür 9a Logistic Regression katsayıları, Figür 10 SHAP özeti].
    - TabNet uzantısı (Tablo 10): CPU'da 210 saniyede eğitildi, 96. epokta erken durdu. Test PR-AUC 0.5239, ROC-AUC 0.7634 — XGBoost (0.5503/0.5597) ve Random Forest'ın (0.5487) ALTINDA. "Bilgilendirici negatif" olarak çerçevele: özel sinir mimarisi bu yapılandırılmış veride artırma ağaçlarını geçemiyor.
    - Tartışma — mercek bazlı kazananlar: doğruluk → MLP; PR-AUC, beklenen maliyet @5:1 ve kalibre Brier → XGBoost; ham Brier → MLP; yorumlanabilirlik → Logistic Regression. Yani "en iyi model" merceğe göre değişiyor (tezin özü). Eşik ayarı önemli (özellikle MLP), kalibrasyon ayrı bir kalite, ağaçlar nöral modelleri yeniyor.
    - Kısıtlar: tek veri seti; göreli (kuruma özgü olmayan) maliyet; sınırlı hiperparametre bütçesi; bu bir adillik/regülasyon denetimi değil.
    - Sonuç: Kredi temerrüt tahmini accuracy'nin ötesinde değerlendirilmeli; pratik mercekler sonucu değiştiriyor; model seçimi tek bir metriğe değil KARAR BAĞLAMINA bağlı.` },
]

const SCHEMA = {
  type: 'object', additionalProperties: false, required: ['speaker', 'title', 'script'],
  properties: {
    speaker: { type: 'integer' },
    title: { type: 'string' },
    script: { type: 'string', description: 'Ham Markdown konuşma metni, "# Konuşmacı N — ..." başlığıyla başlar' },
  },
}

phase('Draft')
const out = await parallel(SPEAKERS.map(s => () =>
  agent(
    `${SHARED}\n\nSEN ${s.id}. KONUŞMACISIN. Başlık: "${s.title}".\nAÇILIŞ: ${s.open}\nKAPANIŞ: ${s.close}\n\n${s.scope}`,
    { label: `konusmaci-${s.id}`, phase: 'Draft', schema: SCHEMA }
  ).then(r => ({ speaker: s.id, title: s.title, script: r.script }))
))

const ok = out.filter(Boolean).sort((a, b) => a.speaker - b.speaker)
log(`drafted ${ok.length}/4 konuşmacı scriptleri`)
return ok
