# Pima Diyabet: Dönüşümlerin Lojistik Regresyona Etkisi

Pima Indians Diabetes verisinde, eksik değer doldurma, standardizasyon, hiperparametre ayarı ve Box-Cox dönüşümünün LogisticRegression'ın ROC-AUC skoruna etkisini adım adım kıyaslayan küçük bir çalışma.

## Soru

Aynı model üzerinde her adımda baseline'a **tek bir değişiklik** ekleyerek hangi işlemin AUC'yi ne kadar değiştirdiğini ölçmek.

## Veri

- Pima Indians Diabetes veri seti: 768 satır, 8 özellik, hedef `Outcome` (0 = diyabet yok, 1 = diyabet var, yaklaşık %35 pozitif)
- `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` ve `BMI` sütunlarındaki 0 değerleri fizyolojik olarak imkansızdır, eksik veri olarak ele alındı
- Veri dosyası (`diabetes.csv`) bu repoda yer almıyorsa, Pima Indians Diabetes veri setini indirip notebook ile aynı klasöre koyun

## Yöntem

1. Gizli eksikler (0'lar) NaN yapıldı, satır atmak yerine medyan imputation seçildi (`dropna()` verinin yaklaşık yarısını götürüyordu)
2. `Insulin_missing` ve `SkinThickness_missing` bayrakları eklendi
3. Stratified %80 / %20 train-test split
4. Normallik analizi (Shapiro-Wilk, Q-Q plot, skew): `Insulin`, `DiabetesPedigreeFunction` ve `Age` belirgin sağa çarpık bulundu
5. Modeller `X_train` üzerinde aynı 5 katlı stratified CV ile kıyaslandı: baseline, standardization, hiperparametre ayarı, Box-Cox, Box-Cox + ayar
6. Kazanan model test setinde **bir kez** ölçüldü

Veri sızıntısını önlemek için imputation, ölçekleme ve dönüşümlerin hepsi `Pipeline` içinde, fold bazında fit edildi.

## Sonuçlar

5 katlı CV, `X_train`, metrik ROC-AUC:

| Model | AUC (ortalama) | Std |
|---|---|---|
| Baseline (medyan imputation + LogReg) | 0.8420 | 0.0179 |
| + Standardization | 0.8435 | 0.0161 |
| + Hiperparametre ayarı | 0.8441 | - |
| + Box-Cox (3 sütun) | 0.8481 | 0.0154 |
| + Box-Cox + hiperparametre ayarı | 0.8508 | - |

Ayar içeren satırlardaki skor `GridSearchCV.best_score_` olduğu için hafif iyimserdir.

**Test seti (tek ölçüm), Box-Cox + ayar modeli: AUC = 0.820**

## Yorum

- Dört modelin CV skoru birbirine çok yakın (≈ 0.842-0.851) ve aradaki farklar fold std'sinden (≈ 0.016) küçük. Box-Cox 5 fold'un 4'ünde önde olsa da bu veri boyutunda anlamlı bir iyileşme kanıtlanamadı.
- Standardization AUC'yi değiştirmedi. AUC sıralamaya baktığı için ölçeklemenin etkisiz kalması beklenir.
- Test AUC'si (0.82) CV skorundan (0.85) düşük; test seti küçük (~154 satır) olduğu için tek ölçümün belirsizliği yüksektir.

## Sınırlılıklar

- Küçük veri (768 satır) ve tek train/test split
- `best_score_` iyimserdir; ayar sonucu nested CV ile ölçülmedi
- Sınıf dengesizliği yöntemleri (SMOTE vb.) ve LogReg dışındaki modeller kapsam dışı

## Nasıl çalıştırılır

```bash
pip install pandas numpy scipy seaborn matplotlib "scikit-learn>=1.8" jupyter
jupyter notebook TransformationProject.ipynb
```

`scikit-learn>=1.8` gerekir: hiperparametre aramasında `penalty` yerine `l1_ratio` kullanıldı.
