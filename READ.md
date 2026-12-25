# Kredi Tutarı Tahmini — Regresyon Projesi

## Amaç
Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Final Ödevi kapsamında kredi başvuru özelliklerinden uygun görülen kredi tutarını ("credit_amount") tahmin eden uçtan uca bir regresyon projesi kurmak.

## Veri Seti
Varsayılan olarak "credit_regression.py" içinde üretilen 800 satırlık sentetik kredi veri seti kullanılır (eksik değerler ve aykırı değerler içerir). İsteğe bağlı olarak kendi CSV dosyanla değiştirilebilir.

## Çalıştırma
pip install -r requirements.txt
python credit_regression.py

## Sonuç Yorumu
Doğrusal/düzenlileştirilmiş modeller ("Ridge", "Lasso") ve ağaç tabanlı modeller ("DecisionTreeRegressor", "RandomForestRegressor") karşılaştırılmış; validation ve "GridSearchCV" sonucuna göre Random Forest Regressor öne çıkmıştır. Gelir, kredi skoru ve borç/gelir oranı en etkili değişkenlerdir. Veri setinin sentetik olması ve gerçek kredi bürosu/tahsilat geçmişi içermemesi temel sınırlılıklarıdır.
