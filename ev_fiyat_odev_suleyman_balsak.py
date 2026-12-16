# ==============================================================
# EV FİYATI TAHMİNİ – REGRESYON ÖDEVİ
# Yapay Zeka Prensipleri · Süleyman Balsak · Öğrenci No: 254312022
#
# Hedef: fiyat (TL). Veri: ev_fiyat_uygulama.xlsx ("Veri" sayfası)
# Bölümler: 1–3 temizlik · 4–11 EDA · 12–15 özellik · 16–24 model
#           25 tüm modellerin metrik karşılaştırması · 26 EN İYİ MODEL ve MAPE
#
# SONUÇ: Satır silmeden en iyi model = Huber log-log + gradient boosting artık düzeltmesi
#        TEST MAPE = %8,36  (CV %8,17, R² 0,655)
# Çalıştırma: python ev_fiyat_odev_suleyman_balsak.py  (Excel aynı klasörde olmalı)
# ==============================================================
import warnings; warnings.filterwarnings("ignore")
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
sns.set_theme(style="whitegrid")

# Dosya yoksa Colab'da yükleme penceresi açılır; yüklenen dosya standart ada çevrilir (sonraki hücreler bu adı kullanıyor)
DOSYA = "ev_fiyat_uygulama.xlsx"
if not os.path.exists(DOSYA):  # Colab: dosyayı bul ya da yükleme penceresi aç
    import glob, shutil
    adaylar = [f for f in glob.glob("**/*.xlsx", recursive=True) + glob.glob("/content/drive/MyDrive/**/*.xlsx", recursive=True)
               if "ev_fiyat" in os.path.basename(f).lower()]
    if adaylar:
        shutil.copy(adaylar[0], DOSYA); print("Bulundu:", adaylar[0])
    else:
        from google.colab import files
        yuklenen = list(files.upload().keys())[0]     # açılan pencereden Excel'i seçin
        shutil.move(yuklenen, DOSYA)

# 1. TANIMA
df = pd.read_excel(DOSYA, sheet_name="Veri")
print("1. Boyut:", df.shape)
df.info()
print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

# 2. Tekrar eden satırlar
print("\n2. Tekrar eden satır sayısı:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)

# 3. Semt isimleri
print("\n3. Ham semt değerleri (", df["semt"].nunique(), "farklı ):", df["semt"].unique())
df["semt"] = df["semt"].str.strip()
duzeltme = {
    "KADIKÖY": "Kadıköy", "Kadikoy": "Kadıköy", "kadıköy": "Kadıköy", "kadikoy": "Kadıköy",
    "ATAŞEHİR": "Ataşehir", "Atasehir": "Ataşehir", "ataşehir": "Ataşehir", "atasehir": "Ataşehir",
    "ÜSKÜDAR": "Üsküdar", "Uskudar": "Üsküdar", "üsküdar": "Üsküdar", "uskudar": "Üsküdar",
    "BEŞİKTAŞ": "Beşiktaş", "Besiktas": "Beşiktaş", "beşiktaş": "Beşiktaş", "besiktas": "Beşiktaş",
    "MALTEPE": "Maltepe", "maltepe": "Maltepe", "PENDİK": "Pendik", "pendik": "Pendik",
}
df["semt"] = df["semt"].replace(duzeltme)
print("Temiz semt değerleri:", sorted(df["semt"].unique()), "| satır:", len(df))

# 4–11. EDA
df["m2_fiyat"] = df["fiyat"] / df["m2"]
df["kat_grubu"] = pd.cut(df["bulundugu_kat"], [-1, 2, 5, 20], labels=["0-2", "3-5", "6+"])
g = df.groupby("semt")["m2_fiyat"]
q1, q3 = g.transform("quantile", 0.25), g.transform("quantile", 0.75)
aykiri = df["m2_fiyat"] > q3 + 1.5 * (q3 - q1)

print("4. Ortalama:", round(df["fiyat"].mean()), "| Medyan:", round(df["fiyat"].median()))
print("5. Üst aykırı ilan sayısı:", aykiri.sum(), "| alt aykırı:", (df["m2_fiyat"] < q1 - 1.5 * (q3 - q1)).sum())
for col in ["semt", "isinma", "tapu_durumu", "deprem_yonetmeligi"]:
    print(f"\n6. {col} – medyan m² fiyatı:"); print(df.groupby(col)["m2_fiyat"].median().sort_values().round(0))
print("\n7. Site içi vs dışı:"); print(df.groupby("site_icinde")[["m2_fiyat", "bina_yasi"]].median())
print(pd.crosstab(df["site_icinde"], df["otopark"], normalize="index").round(2))
print("\n8. Kat grubu × asansör (medyan m² fiyatı):")
print(df.pivot_table(values="m2_fiyat", index="kat_grubu", columns="asansor", aggfunc="median", observed=False).round(0))
print("\n9. Aidat medyanları:"); print(df.groupby(["site_icinde", "kapici", "asansor"])["aidat"].median())
print("\n10. Güneş saatine göre medyan m² fiyatı:"); print(df.groupby("gunes_saati")["m2_fiyat"].median().round(0))
print("\n11. Cephe × güneş durumu:"); print(pd.crosstab(df["cephe"], df["gunes_durumu"]))

# 4. Fiyat histogramı · 5. İlçe bazında m² fiyatı kutu grafiği
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(df["fiyat"] / 1e6, bins=50, ax=ax[0])
ax[0].axvline(df["fiyat"].mean() / 1e6, color="r", ls="--", label="ortalama")
ax[0].axvline(df["fiyat"].median() / 1e6, color="g", ls="--", label="medyan")
ax[0].set(title="4. Fiyat dağılımı (sağa çarpık)", xlabel="Fiyat (mn TL)"); ax[0].legend()
sns.boxplot(data=df, x="semt", y="m2_fiyat", ax=ax[1]); ax[1].set(title="5. İlçe bazında m² fiyatı")
plt.tight_layout(); plt.show()

# 14. İlçe bazında m²–fiyat eğimi (aykırılar hariç çizim)
egim = {i: round(np.polyfit(d["m2"], d["fiyat"], 1)[0] * 10 / 1e6, 2) for i, d in df[~aykiri].groupby("semt")}
print("\n14. 10 m² fazlasının değeri (mn TL):", dict(sorted(egim.items(), key=lambda t: -t[1])))
sns.lmplot(data=df[~aykiri].assign(fiyat_mn=lambda d: d.fiyat / 1e6), x="m2", y="fiyat_mn", col="semt", col_wrap=3,
           height=3, scatter_kws={"s": 5, "alpha": .4}, line_kws={"color": "r"})
plt.show()

# 12 - 15. ÖZELLİK MÜHENDİSLİĞİ
y = df["fiyat"]
X = df.drop(columns=["fiyat", "m2_fiyat", "kat_grubu"])
X = pd.get_dummies(X, drop_first=True)

asansor_yok = (df["asansor"] == "yok").astype(int)
X["asansorsuz_kat"] = asansor_yok * df["bulundugu_kat"]
print("\n13. Asansörsüz Kat Medyan m² Fiyatı:")
print(df["m2_fiyat"].groupby(X["asansorsuz_kat"]).median())

# (14. görevin grafiği 3. bölümde FacetGrid olarak çizildi)

for ilce in df["semt"].unique():
    X["m2_" + ilce] = (df["semt"] == ilce).astype(int) * df["m2"]

X["oda_basi_m2"] = df["m2"] / df["oda"]
plt.scatter(X["oda_basi_m2"], df["m2_fiyat"], s=5)
plt.title("Oda Başına m² vs m² Fiyatı")
plt.show()

# 16 - 23. MODELLEME VE DEĞERLENDİRME
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model_sizintili = LinearRegression().fit(X_tr, y_tr)
tahmin_s = model_sizintili.predict(X_te)
print("\n16. İlk Model (Sızıntılı) -> MAE:", round(mean_absolute_error(y_te, tahmin_s), 2), "| RMSE:", round(np.sqrt(mean_squared_error(y_te, tahmin_s)), 2), "| R2:", round(r2_score(y_te, tahmin_s), 4))

# 17. Veri sızıntısı yapan tapu_harci sütununu çıkar
X = X.drop(columns=["tapu_harci"])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_tr, y_tr)
tahmin = model.predict(X_te)
print("17. Temiz Model (Sızıntısız) -> MAE:", round(mean_absolute_error(y_te, tahmin), 2), "| RMSE:", round(np.sqrt(mean_squared_error(y_te, tahmin)), 2), "| R2:", round(r2_score(y_te, tahmin), 4))

# MAPE
mape = mean_absolute_percentage_error(y_te, tahmin) * 100
print("17. Temiz Model MAPE (%):", round(mape, 2))
# 18. Üretilen özelliklerin katkısı (5-Katlı CV)
def skor(veri):
    return cross_val_score(LinearRegression(), veri, y, cv=5).mean()

m2ilce = [c for c in X.columns if c.startswith("m2_")]
gruplar = {"asansör": ["asansorsuz_kat"], "m2 x ilçe": m2ilce, "oda başı": ["oda_basi_m2"]}
temel = X.drop(columns=sum(gruplar.values(), []))
print("\n18. Cross-Validation R2 Skorları:")
print("Temel:", round(skor(temel), 5))
for ad, sutun in gruplar.items():
    print("+", ad, ":", round(skor(temel.join(X[sutun])), 5))

# 19. Katsayılar
print("\n19. Model Katsayıları:")
print(pd.Series(model.coef_, index=X.columns).sort_values().round(2))

# 20. Ölçeklenmiş katsayılar ve özellik sayısı analizi
Z = StandardScaler().fit_transform(X_tr)
k = pd.Series(LinearRegression().fit(Z, y_tr).coef_, index=X_tr.columns)
onem = k.abs().sort_values(ascending=False)
print("\n20. En Önemli 15 Özellik (Ölçeklenmiş):")
print(onem.head(15))
for n in [5, 10, 15, 25, len(onem)]:
    secilen = onem.index[:n]
    s = cross_val_score(LinearRegression(), X_tr[secilen], y_tr, cv=5)
    print("İlk", n, "özellik CV R2:", round(s.mean(), 4))

# 21. Lineer Regresyon vs Regresyon Ağacı
print("\n21. Lineer vs Regresyon Ağacı:")
for ad, m in [("Lineer", LinearRegression()), ("Ağaç (depth=5)", DecisionTreeRegressor(max_depth=5, random_state=42))]:
    p = m.fit(X_tr, y_tr).predict(X_te)
    print(ad, "-> MAE:", round(mean_absolute_error(y_te, p), 2), "| RMSE:", round(np.sqrt(mean_squared_error(y_te, p)), 2), "| R2:", round(r2_score(y_te, p), 4))

# 22. Ağaç derinliği analizi
print("\n22. Ağaç Derinliği (Train vs Test R2):")
for d in [2, 4, 6, 8, 12, None]:
    agac = DecisionTreeRegressor(max_depth=d, random_state=42).fit(X_tr, y_tr)
    print("depth=", d, "-> Train:", round(agac.score(X_tr, y_tr), 4), "| Test:", round(agac.score(X_te, y_te), 4))

# 23. Ağaç görselleştirme
agac3 = DecisionTreeRegressor(max_depth=3, random_state=42).fit(X_tr, y_tr)
plt.figure(figsize=(18, 8))
plot_tree(agac3, feature_names=list(X.columns), filled=True, fontsize=8)
plt.title("Karar Ağacı İlk 3 Seviye Bölünmeleri")
plt.show()

# 24. BONUS: LOG(FİYAT) VE LOG(M2)
X2 = X.copy()
X2["m2"] = np.log(X2["m2"])
X2["brut_m2"] = np.log(X2["brut_m2"])
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X2, y, test_size=0.2, random_state=42)
m2_model = LinearRegression().fit(X_tr2, np.log(y_tr2))
tahmin_log = np.exp(m2_model.predict(X_te2))
print("\n24. Bonus Log-Log Model -> R2:", round(r2_score(y_te2, tahmin_log), 4), "| MAE:", round(mean_absolute_error(y_te2, tahmin_log), 2))

# ==============================================================
# 25–26. TÜM MODELLERİN KARŞILAŞTIRILMASI VE EN İYİ MODEL (satır silmeden)
# Hepsi aynı train/test ayrımında (fiyat üçtebirliklerine göre katmanlı, random_state=42).
# Model seçimi yalnızca train içi 5-katlı CV ile; test her model için bir kez ölçülür.
# ==============================================================
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor


class HuberArtikBoost(BaseEstimator, RegressorMixin):
    """Huber log-log ana ilişkiyi öğrenir; gradient boosting onun out-of-fold hatalarını (artıklarını) düzeltir."""
    def __init__(self, learning_rate=0.05, max_iter=200):
        self.learning_rate = learning_rate; self.max_iter = max_iter
    def fit(self, X, ly):
        self.huber_ = make_pipeline(StandardScaler(), HuberRegressor(epsilon=3.0, alpha=0.01, max_iter=8000)).fit(X, ly)
        artik = ly - cross_val_predict(clone(self.huber_), X, ly, cv=KFold(5, shuffle=True, random_state=1))
        self.boost_ = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=self.learning_rate,
                        max_iter=self.max_iter, max_leaf_nodes=8, min_samples_leaf=40, random_state=0).fit(X, artik)
        return self
    def predict(self, X): return self.huber_.predict(X) + self.boost_.predict(X)


def ozellik(d, final=False):
    """final=False: ödevdeki özellikler (one-hot + asansörsüz kat + m²×ilçe + oda başı), tapu_harci hariç.
       final=True : aramanın seçtiği set – log dönüşümleri, asansörsüz kat, kat oranı; aidat/oda/brut_m2 elendi."""
    if not final:
        Xo = pd.get_dummies(d.drop(columns=["fiyat", "tapu_harci"]), drop_first=True, dtype=float)
        Xo["asansorsuz_kat"] = (d["asansor"] == "yok").astype(int) * d["bulundugu_kat"]
        for i in d["semt"].unique(): Xo["m2_" + i] = (d["semt"] == i).astype(int) * d["m2"]
        Xo["oda_basi_m2"] = d["m2"] / d["oda"]
        return Xo
    P = [c for c in d.columns if c not in ("fiyat", "tapu_harci", "aidat", "oda", "brut_m2")]
    Xo = pd.get_dummies(d[P], drop_first=True, dtype=float)
    for c in ["m2", "bina_yasi", "ilce_merkezine_km", "metroya_dk", "okula_km", "hastaneye_km"]:
        Xo["log_" + c] = np.log1p(d[c])
    Xo["asansorsuz_kat"] = (d["asansor"] == "yok").astype(int) * d["bulundugu_kat"]
    Xo["kat_orani"] = d["bulundugu_kat"] / d["toplam_kat"]
    return Xo


def degerlendir(d, kurgular, etiket=""):
    yy = d["fiyat"]
    tr, te = train_test_split(d.index, test_size=0.2, random_state=42, stratify=pd.qcut(yy, 3, labels=False))
    kcv, cs, satirlar, tahminler = KFold(5, shuffle=True, random_state=42), np.linspace(0.95, 1.03, 81), [], {}
    for ad, (final, mk, logy) in kurgular.items():
        Xd = ozellik(d, final)
        hedef = np.log(yy) if logy else yy
        geri = (lambda p: np.exp(p)) if logy else (lambda p: p)
        oof = geri(cross_val_predict(mk(), Xd.loc[tr], hedef[tr], cv=kcv))
        c = cs[np.argmin([mean_absolute_percentage_error(yy[tr], oof * k) for k in cs])] if logy else 1.0
        p = geri(mk().fit(Xd.loc[tr], hedef[tr]).predict(Xd.loc[te])) * c
        satirlar.append({"Model": ad, "CV MAPE %": mean_absolute_percentage_error(yy[tr], oof * c) * 100,
                         "Test MAPE %": mean_absolute_percentage_error(yy[te], p) * 100,
                         "MAE (TL)": mean_absolute_error(yy[te], p), "RMSE (TL)": np.sqrt(mean_squared_error(yy[te], p)),
                         "R2": r2_score(yy[te], p)})
        tahminler[ad] = p
    return pd.DataFrame(satirlar), tr, te, tahminler


veri = df.drop(columns=["m2_fiyat", "kat_grubu"])
kurgular = {
    "1 Lineer regresyon (görev 17)":            (False, lambda: LinearRegression(), False),
    "2 Regresyon ağacı (derinlik 8)":           (False, lambda: DecisionTreeRegressor(max_depth=8, random_state=42), False),
    "3 Random forest":                          (False, lambda: RandomForestRegressor(300, min_samples_leaf=2, n_jobs=-1, random_state=42), False),
    "4 Log-log lineer (görev 24)":              (True,  lambda: LinearRegression(), True),
    "5 Log-log Huber":                          (True,  lambda: make_pipeline(StandardScaler(), HuberRegressor(epsilon=3.0, alpha=0.01, max_iter=8000)), True),
    "6 Log-log Huber + artık düzeltmesi (EN İYİ)": (True, lambda: HuberArtikBoost(), True),
}
tablo, tr, te, tahminler = degerlendir(veri, kurgular)
pd.set_option("display.width", 200)
print("\n25. MODEL KARŞILAŞTIRMASI – satır silmeden 2400 ilan, test 480 ilan")
print(tablo.round({"CV MAPE %": 2, "Test MAPE %": 2, "MAE (TL)": 0, "RMSE (TL)": 0, "R2": 4}).to_string(index=False))

en_iyi = tablo.loc[tablo["CV MAPE %"].idxmin()]
p_son = tahminler[en_iyi["Model"]]; y_te_son = veri["fiyat"][te]
print("\n" + "=" * 70)
print(f"26. EN İYİ MODEL (CV'ye göre seçildi): {en_iyi['Model']}")
print(f"    TEST MAPE = %{en_iyi['Test MAPE %']:.2f}   |   CV MAPE = %{en_iyi['CV MAPE %']:.2f}")
print(f"    MAE = {en_iyi['MAE (TL)']:,.0f} TL | RMSE = {en_iyi['RMSE (TL)']:,.0f} TL | R² = {en_iyi['R2']:.4f}")
print("=" * 70)

# MAPE ayrıştırması: aykırı ilanlar silinmedi, yalnızca işaretlendi
ayk_te = aykiri.loc[te]
hata = np.abs(y_te_son - p_son) / y_te_son * 100
print(f"Testteki {ayk_te.sum()} aykırı ilanda MAPE %{hata[ayk_te].mean():.1f} (ortalamaya {hata[ayk_te].sum() / len(hata):.2f} puan katkı)")
print(f"Kalan {(~ayk_te).sum()} ilanda MAPE %{hata[~ayk_te].mean():.2f}")

# Karşılaştırma için: sınıftaki gibi 30 aykırı ilan SİLİNİRSE (görev 5'teki tartışma)
tablo_sil, *_ = degerlendir(veri[~aykiri].reset_index(drop=True), {k: kurgular[k] for k in list(kurgular)[3:]})
print("\nKarşılaştırma – 30 aykırı ilan silinerek (2370 ilan):")
print(tablo_sil.round({"CV MAPE %": 2, "Test MAPE %": 2, "MAE (TL)": 0, "RMSE (TL)": 0, "R2": 4}).to_string(index=False))

# Grafikler: model karşılaştırması ve en iyi modelin gerçek–tahmin grafiği
fig, ax = plt.subplots(1, 2, figsize=(16, 5))
t = tablo.sort_values("Test MAPE %", ascending=False)
ax[0].barh(t["Model"], t["Test MAPE %"], color=["#1f77b4" if "EN İYİ" in m else "#bbbbbb" for m in t["Model"]])
for i, v in enumerate(t["Test MAPE %"]): ax[0].text(v, i, f" %{v:.2f}", va="center")
ax[0].set(title="Test MAPE (satır silmeden)", xlabel="MAPE (%)")
ax[1].scatter(y_te_son / 1e6, p_son / 1e6, s=12, c=np.where(ayk_te, "#d62728", "#1f77b4"), alpha=.7)
lim = [0, max(y_te_son.max(), p_son.max()) / 1e6 * 1.05]; ax[1].plot(lim, lim, "k--", lw=1)
ax[1].set(title=f"En iyi model: gerçek – tahmin (MAPE %{en_iyi['Test MAPE %']:.2f}, kırmızı = aykırı)",
          xlabel="Gerçek (mn TL)", ylabel="Tahmin (mn TL)")
plt.tight_layout(); plt.show()
