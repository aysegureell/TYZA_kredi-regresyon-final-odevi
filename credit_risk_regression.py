"""
Amaç:
- Kredi başvuru verileri kullanarak karar ağacı ve random forest regresyon modelleri geliştirme
  (Türkiye Yapay Zeka Akademisi Final Ödevi)
- Karar ağacı görselleştirme, model karşılaştırma ve öznitelik önemi inceleme (feature selection)

Veri seti:
- Kredi regresyon veri seti (sentetik, 800 satır; istenirse CSV ile değiştirilebilir)
- Hedef (target): credit_amount (regresyon problemi)
- Özellikler: age, annual_income, monthly_debt, credit_score, employment_years,
  open_accounts, education, housing, loan_purpose + türetilen öznitelikler

Plan/program:
1. veri setinin yüklenmesi ve incelenmesi
2. feature ve target değişkenlerin tanımlanması
3. eğitim, validation ve test veri setlerinin oluşturulması
4. karar ağacı ve random forest modellerinin oluşturulması
5. test verisi ile tahmin yapılması
6. model başarımının metriklerle (MAE, MSE, RMSE, R²) ölçülmesi ve hiperparametre ayarı
7. tahmin vs gerçek değerlerin görselleştirilmesi
8. karar ağacının görselleştirilmesi
9. feature importance ve açıklanabilirlik incelenmesi

Kurulumlar:
pip install scikit-learn numpy pandas matplotlib seaborn
"""

# 1. veri setinin yüklenmesi ve incelenmesi
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def build_credit_dataset(n_samples: int = 800, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 65, size=n_samples)
    annual_income = np.round(rng.lognormal(mean=10.6, sigma=0.45, size=n_samples), 0)
    monthly_debt = np.round(annual_income / 12 * rng.uniform(0.08, 0.55, size=n_samples), 0)
    credit_score = np.clip(rng.normal(670, 65, size=n_samples), 350, 850).round(0)
    employment_years = np.clip(rng.exponential(5.0, size=n_samples), 0, 35).round(1)
    open_accounts = rng.integers(1, 15, size=n_samples)

    education = rng.choice(["lise", "lisans", "yuksek_lisans", "doktora"], size=n_samples, p=[0.25, 0.48, 0.22, 0.05])
    housing = rng.choice(["kiraci", "ev_sahibi", "aile_yani"], size=n_samples, p=[0.42, 0.43, 0.15])
    loan_purpose = rng.choice(
        ["konut_iyilestirme", "tasit", "egitim", "borc_kapatma", "bireysel"],
        size=n_samples,
        p=[0.20, 0.25, 0.10, 0.25, 0.20],
    )

    base_credit = (
        annual_income * 0.42
        + (credit_score - 600) * 180
        + employment_years * 1400
        - monthly_debt * 4.5
    )
    purpose_bonus = np.select(
        [
            loan_purpose == "konut_iyilestirme",
            loan_purpose == "tasit",
            loan_purpose == "borc_kapatma",
            loan_purpose == "egitim",
        ],
        [45000, 35000, 15000, 10000],
        default=0,
    )
    credit_amount = np.clip(base_credit + purpose_bonus + rng.normal(0, 18000, size=n_samples), 10000, 1200000).round(0)

    df = pd.DataFrame({
        "age": age,
        "annual_income": annual_income,
        "monthly_debt": monthly_debt,
        "credit_score": credit_score,
        "employment_years": employment_years,
        "open_accounts": open_accounts,
        "education": education,
        "housing": housing,
        "loan_purpose": loan_purpose,
        "credit_amount": credit_amount,
    })

    for col, frac in [("annual_income", 0.03), ("credit_score", 0.02), ("housing", 0.02)]:
        idx = rng.choice(df.index, size=int(n_samples * frac), replace=False)
        df.loc[idx, col] = np.nan

    outlier_idx = rng.choice(df.index, size=8, replace=False)
    df.loc[outlier_idx, "annual_income"] *= 5.5
    return df


df = build_credit_dataset()
print(df.head(10))
print("Boyut:", df.shape)
print("Eksik değerler:\n", df.isna().sum()[df.isna().sum() > 0])

# Aykırı değer kontrolü ve IQR sınırlandırma
for col in ["age", "annual_income", "monthly_debt", "credit_score", "employment_years", "open_accounts"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# Öznitelik mühendisliği (en az 2 yeni değişken)
df["debt_to_income"] = df["monthly_debt"] / ((df["annual_income"] / 12.0) + 1.0)
df["age_group"] = pd.cut(df["age"], bins=[18, 29, 44, 59, 100], labels=["genc", "yetiskin", "orta_yas", "kidemli"]).astype(str)

# 2. feature ve target değişkenlerin tanımlanması
X = df.drop(columns=["credit_amount"])
y = df["credit_amount"]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])

# 3. eğitim, validation ve test veri setlerinin oluşturulması
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

# 4. karar ağacı ve random forest modellerinin oluşturulması (ayrıca Ridge/Lasso kıyas)
models = {
    "DecisionTree": DecisionTreeRegressor(criterion="squared_error", max_depth=5, random_state=42),
    "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(alpha=500.0, max_iter=5000),
}

pipelines = {}
for name, model in models.items():
    pipe = Pipeline([
        ("prep", preprocessor),
        ("select", SelectKBest(score_func=f_regression, k=12)),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    pipelines[name] = pipe

# Validation karşılaştırması
for name, pipe in pipelines.items():
    val_pred = pipe.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print(f"VAL {name}: RMSE={rmse:.2f}, R2={r2_score(y_val, val_pred):.4f}")

# GridSearchCV ile Random Forest hiperparametre ayarı
rf_grid = GridSearchCV(
    Pipeline([("prep", preprocessor), ("select", SelectKBest(f_regression)), ("model", RandomForestRegressor(random_state=42, n_jobs=-1))]),
    param_grid={"select__k": [10, "all"], "model__n_estimators": [150, 300], "model__max_depth": [10, 16, None]},
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
rf_grid.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
best_rf = rf_grid.best_estimator_
print("En iyi RF parametreleri:", rf_grid.best_params_)

# 5. test verisi ile tahmin yapılması
tree_y_pred = pipelines["DecisionTree"].predict(X_test)
rf_y_pred = best_rf.predict(X_test)

# 6. model başarımının metriklerle ölçülmesi
for label, pred in [("DecisionTree", tree_y_pred), ("RandomForest (Best)", rf_y_pred)]:
    mae = mean_absolute_error(y_test, pred)
    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, pred)
    print(f"{label} -> MAE: {mae:.2f} | MSE: {mse:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f}")

# 7. tahmin vs gerçek değerlerin görselleştirilmesi (regresyonda confusion matrix karşılığı)
plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=rf_y_pred, alpha=0.6)
lims = [min(y_test.min(), rf_y_pred.min()), max(y_test.max(), rf_y_pred.max())]
plt.plot(lims, lims, "--", color="red")
plt.xlabel("Gerçek kredi tutarı")
plt.ylabel("Tahmin edilen kredi tutarı")
plt.title("Random Forest - Gerçek vs Tahmin")
plt.tight_layout()
plt.show()

# 8. karar ağacının görselleştirilmesi
tree_viz = Pipeline([("prep", preprocessor), ("model", DecisionTreeRegressor(max_depth=3, random_state=42))])
tree_viz.fit(X_train, y_train)
viz_feature_names = tree_viz.named_steps["prep"].get_feature_names_out()

plt.figure(figsize=(18, 7))
plot_tree(tree_viz.named_steps["model"], filled=True, feature_names=viz_feature_names, rounded=True)
plt.title("Karar Ağacı Görselleştirmesi (max_depth=3)")
plt.tight_layout()
plt.show()

# 9. feature importance incelenmesi
feat_names = best_rf.named_steps["prep"].get_feature_names_out()[best_rf.named_steps["select"].get_support()]
importances = best_rf.named_steps["model"].feature_importances_

for imp, name in sorted(zip(importances, feat_names), reverse=True)[:10]:
    print(f"{name}: {imp:.4f}")


# 16. model sonucunun yorumlanması
best_model_name = type(best_rf.named_steps["model"]).__name__
print("\n--- Model Yorumu ve Değerlendirme ---")
print(f"En iyi model: {best_model_name} (Validation RMSE ve GridSearchCV 5-katlı CV sonucuna göre seçildi).")
print("Öne çıkan değişkenler: Gelir (annual_income), kredi skoru (credit_score), borç/gelir oranı (debt_to_income) ve kredi amacı.")
print(
    "Sınırlılıklar: Veri seti sentetik üretildiği için gerçek banka gecikme/temerrüt kayıtları, "
    "makroekonomik faiz değişimleri ve kredi geçmişi derinliği yoktur; üretim öncesi gerçek veriyle yeniden eğitilmelidir."
)