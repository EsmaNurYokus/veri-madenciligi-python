# Python ile Veri Madenciliği – Ders Ödevi

Bu proje, **Caner Erden – _Python ile Veri Madenciliği_** kitabının bölüm yapısı referans alınarak hazırlanmış uçtan uca bir veri madenciliği çalışmasıdır. Ana uygulama, kitabın 13. bölümündeki gibi **diyabet hastalığı tahmini**dir (Pima Indians Diabetes veri seti); diğer bölümlerdeki teknikler ayrı adımlarda gösterilir.

## Kitap bölümleri ile eşleşme

| Adım | Betik | Kitap bölümü | İçerik |
|---|---|---|---|
| 1 | `src/s01_kesifsel_analiz.py` | 3 (Ön işleme), 5 (Pandas), 6 (Matplotlib/Seaborn) | Betimsel istatistik, 0 olarak kodlanmış eksik değerler ve medyan ile doldurma, histogram, korelasyon, kutu grafikleri |
| 2 | `src/s02_regresyon.py` | 7 (Scikit-Learn), 8 (Doğrusal regresyon) | Basit/çoklu regresyon, Ridge/Lasso, çapraz doğrulama, gradyan azalma (elle yazılmış + SGD) |
| 3 | `src/s03_siniflandirma.py` | 9 (Lojistik regresyon), 10 (Karar ağaçları), 13 (Diyabet tahmini) | Lojistik regresyon, karar ağacı (gini/entropi), derinlik–aşırı öğrenme, ROC, karışıklık matrisi, özellik önemi |
| 4 | `src/s04_kumeleme.py` | 11 (K-Means) | Elbow, silhouette, K-Means, hiyerarşik kümeleme, dendrogram, PCA görselleştirme (Iris) |
| 5 | `src/s05_birliktelik.py` | 12 (Birliktelik analizi) | Apriori ile sepet analizi (**sentetik** veri) |

## Çalıştırma

```bash
pip install -r requirements.txt
python run_all.py
```

Tüm metin sonuçları ve grafikler `outputs/` klasörüne yazılır (repoda hazır olarak bulunur). Pima verisi `data/pima_diabetes.csv` içindedir (OpenML, "diabetes" v1).

## Başlıca sonuçlar

**Diyabet sınıflandırması** (768 kişi, %25 test, tabakalı bölme):

| Model | Doğruluk | F1 | ROC-AUC | 5-kat CV doğruluk |
|---|---|---|---|---|
| Lojistik Regresyon | 0.729 | 0.574 | **0.824** | 0.773 |
| Karar Ağacı (gini, derinlik 4) | 0.750 | 0.631 | 0.767 | 0.728 |
| Karar Ağacı (entropi, derinlik 4) | 0.708 | 0.525 | 0.766 | 0.725 |
| Rastgele Orman (ek) | 0.745 | 0.602 | 0.809 | 0.762 |

- ROC-AUC ve çapraz doğrulamaya göre en iyi model lojistik regresyondur. Test setinde doğruluk farkları (0.71–0.75) 192 örnekte küçüktür; modeller arasında kesin bir üstünlük iddia edilmemelidir.
- Diyabet olasılığını en çok **glikoz (`plas`)** ve **BMI (`mass`)** artırır.
- Pozitif sınıf için duyarlılık (recall) düşüktür (~0.52): model diyabetlilerin yaklaşık yarısını kaçırır. Tıbbi bir kullanımda eşik değeri düşürülmelidir.
- Karar ağacında derinlik arttıkça eğitim doğruluğu 0.83'ten (derinlik 4) 0.99'a (derinlik 12) çıkarken test doğruluğu 0.75'ten 0.71'e düşer (aşırı öğrenme, `outputs/03_derinlik_asiri_ogrenme.png`).

**Regresyon** (scikit-learn `diabetes` veri seti): basit model (bmi) R²=0.32; çoklu doğrusal model R²≈0.49; Lasso `age`, `s2`, `s4` değişkenlerini sıfırlar. Ridge (alpha=1) bu veride OLS'den biraz düşüktür; alpha ayarlanmamıştır.

**Kümeleme** (Iris): Silhouette k=2'yi önerir (iki tür birbirine yakındır); k=3 için K-Means ARI=0.62, hiyerarşik (ward) ARI=0.62. _versicolor_ ile _virginica_ kısmen karışır.

**Birliktelik kuralları**: Algoritma, verinin içine gömülen sepet gruplarını (süt–yumurta–yoğurt, makarna–salça, kahvaltı ürünleri) geri bulur.

## Grafiklerden örnekler

**Diyabet sınıflandırması:** karışıklık matrisi ve ROC eğrileri

![Karışıklık matrisi ve ROC eğrileri](outputs/03_karisiklik_roc.png)

**Aşırı öğrenme:** ağaç derinleştikçe eğitim doğruluğu artar, test doğruluğu bir noktadan sonra düşer

![Karar ağacı derinliği ve doğruluk](outputs/03_derinlik_asiri_ogrenme.png)

**Kümeleme:** Iris türleri ve K-Means kümeleri

![K-Means kümeleri](outputs/04_kmeans_pca.png)

## Sınırlamalar ve dürüst notlar

- Kitaptaki **Boston konut veri seti** scikit-learn'den etik nedenlerle kaldırıldığı için regresyon bölümünde `diabetes` veri seti kullanıldı.
- Kitapta birliktelik analizi için Orange paketi kullanılıyor; burada aynı Apriori algoritması `mlxtend` ile uygulandı.
- **Sepet verisi sentetiktir** (sabit tohumla üretilir), gerçek bir market verisi değildir; amaç algoritmayı göstermektir.
- Karar ağacında "en iyi derinlik" test setine bakılarak seçildiği için iyimser bir tahmindir; yalnızca gösterim amaçlıdır. Model karşılaştırması için çapraz doğrulama sütununa bakın.
- Pima verisinde `plas`, `pres`, `skin`, `insu`, `mass` sütunlarındaki 0 değerleri eksik veri sayıldı ve medyanla dolduruldu (`insu` ve `skin` için çok sayıda eksik vardır).
- Hiperparametre optimizasyonu yapılmamıştır.
- COVID-19 Türkiye uygulaması (kitap 13. bölümün ikinci kısmı) kapsam dışı bırakıldı; kitaptaki veri dosyasına erişim yok.
