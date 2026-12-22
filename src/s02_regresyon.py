"""Bolum 7, 8: Dogrusal regresyon (basit + coklu), gradyan azalma, regularizasyon.

Kitaptaki Boston veri seti scikit-learn'den kaldirildigi icin ayni amacla
scikit-learn'in 'diabetes' (hastalik ilerlemesi) regresyon veri seti kullanildi.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, Lasso, SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler

from common import OUT, RANDOM_STATE, save_text


def main():
    data = load_diabetes(as_frame=True)
    X, y = data.data, data.target
    lines = ["== Dogrusal regresyon (diabetes ilerleme skoru) =="]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

    # --- Basit dogrusal regresyon (tek ozellik: bmi)
    simple = LinearRegression().fit(X_tr[["bmi"]], y_tr)
    pred = simple.predict(X_te[["bmi"]])
    lines += [f"\nBasit regresyon (bmi): R2={r2_score(y_te, pred):.3f} "
              f"RMSE={np.sqrt(mean_squared_error(y_te, pred)):.2f}",
              f"  katsayi={simple.coef_[0]:.2f}  sabit={simple.intercept_:.2f}"]
    plt.figure(figsize=(6, 4))
    plt.scatter(X_te["bmi"], y_te, alpha=0.6, label="gercek")
    xs = np.linspace(X_te["bmi"].min(), X_te["bmi"].max(), 50).reshape(-1, 1)
    plt.plot(xs, simple.predict(pd.DataFrame(xs, columns=["bmi"])),
             color="red", label="regresyon dogrusu")
    plt.xlabel("bmi (standartlastirilmis)")
    plt.ylabel("hastalik ilerlemesi")
    plt.legend()
    plt.title("Basit dogrusal regresyon")
    plt.tight_layout()
    plt.savefig(OUT / "02_basit_regresyon.png", dpi=120)
    plt.close()

    # --- Coklu regresyon + regularizasyon karsilastirmasi
    models = {
        "Dogrusal (OLS)": LinearRegression(),
        "Ridge (L2)": Ridge(alpha=1.0),
        "Lasso (L1)": Lasso(alpha=0.1),
    }
    lines.append("\nCoklu regresyon ve regularizasyon (test seti + 5 katli capraz dogrulama):")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        cv = cross_val_score(model, X, y, cv=5, scoring="r2")
        lines.append(f"  {name:16s} R2={r2_score(y_te, pred):.3f} "
                     f"RMSE={np.sqrt(mean_squared_error(y_te, pred)):.2f} "
                     f"CV-R2={cv.mean():.3f} (+/-{cv.std():.3f})")
    lasso = models["Lasso (L1)"]
    lines.append("  Lasso'nun sifirladigi ozellikler: "
                 + ", ".join(c for c, w in zip(X.columns, lasso.coef_) if w == 0))

    # --- Gradyan azalma (MinMax olcekleme ile, kitaptaki gibi)
    scaler = MinMaxScaler().fit(X_tr)
    sgd = SGDRegressor(max_iter=5000, tol=1e-6, learning_rate="constant", eta0=0.01,
                       random_state=RANDOM_STATE)
    sgd.fit(scaler.transform(X_tr), y_tr)
    pred = sgd.predict(scaler.transform(X_te))
    lines.append(f"\nGradyan azalma (SGDRegressor): R2={r2_score(y_te, pred):.3f}")

    # Maliyet fonksiyonunun iterasyonla dusmesini elle yazilmis gradyan azalma ile goster
    Xs = np.c_[np.ones(len(X_tr)), scaler.transform(X_tr)]
    w = np.zeros(Xs.shape[1])
    costs = []
    for _ in range(3000):
        err = Xs @ w - y_tr.values
        costs.append((err ** 2).mean() / 2)
        w -= 0.1 * (Xs.T @ err) / len(Xs)
    plt.figure(figsize=(6, 4))
    plt.plot(costs)
    plt.yscale("log")
    plt.xlabel("iterasyon")
    plt.ylabel("maliyet (log)")
    plt.title("Gradyan azalma: maliyetin dusmesi")
    plt.tight_layout()
    plt.savefig(OUT / "02_gradyan_azalma.png", dpi=120)
    plt.close()
    lines.append(f"Elle yazilan gradyan azalma: baslangic maliyet={costs[0]:.1f}, son maliyet={costs[-1]:.1f}")

    save_text("02_regresyon.txt", "\n".join(lines))


if __name__ == "__main__":
    main()
