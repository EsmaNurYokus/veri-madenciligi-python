"""Bolum 9, 10, 13: Lojistik regresyon ve karar agaclari ile diyabet siniflandirmasi.

Modeller karsilastirilir, karar agaci icin entropi/gini ve derinlik etkisi incelenir.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import OUT, RANDOM_STATE, load_pima, save_text


def main():
    df = load_pima()
    X, y = df.drop(columns="class"), df["class"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    models = {
        "Lojistik Regresyon": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Karar Agaci (gini, derinlik=4)": DecisionTreeClassifier(
            criterion="gini", max_depth=4, random_state=RANDOM_STATE),
        "Karar Agaci (entropi, derinlik=4)": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=RANDOM_STATE),
        "Rastgele Orman (ek karsilastirma)": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE),
    }

    lines = ["== Diyabet siniflandirmasi (Pima) ==",
             f"Egitim: {len(X_tr)}  Test: {len(X_te)}  (tabakali bolme)", ""]
    fitted = {}
    rows = []
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        proba = model.predict_proba(X_te)[:, 1]
        cvs = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        rows.append({"Model": name,
                     "Dogruluk": accuracy_score(y_te, pred),
                     "F1": f1_score(y_te, pred),
                     "ROC-AUC": roc_auc_score(y_te, proba),
                     "CV dogruluk": cvs.mean()})
        fitted[name] = model
    table = pd.DataFrame(rows).set_index("Model").round(3)
    lines += [table.to_string(), ""]

    best_name = table["ROC-AUC"].idxmax()
    lines += [f"ROC-AUC'ye gore en iyi model: {best_name}", "",
              f"Siniflandirma raporu ({best_name}):",
              classification_report(y_te, fitted[best_name].predict(X_te),
                                    target_names=["saglikli", "diyabet"])]

    # --- Lojistik regresyon katsayilari (odds orani)
    lr = fitted["Lojistik Regresyon"][-1]
    coefs = pd.Series(lr.coef_[0], index=X.columns).sort_values(ascending=False)
    lines += ["Lojistik regresyon katsayilari (standartlastirilmis ozellikler):",
              coefs.round(3).to_string(), "",
              "-> 'plas' (glikoz) ve 'mass' (BMI) diyabet olasiligini en cok artiran degiskenlerdir."]

    # --- Derinlik etkisi (asiri ogrenme)
    depths = range(1, 13)
    train_acc, test_acc = [], []
    for d in depths:
        t = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE).fit(X_tr, y_tr)
        train_acc.append(t.score(X_tr, y_tr))
        test_acc.append(t.score(X_te, y_te))
    best_depth = list(depths)[int(np.argmax(test_acc))]
    lines += ["", f"Karar agaci derinlik taramasi: test dogrulugu en yuksek derinlik = {best_depth} "
                  f"({max(test_acc):.3f})"]
    plt.figure(figsize=(6, 4))
    plt.plot(depths, train_acc, marker="o", label="eğitim")
    plt.plot(depths, test_acc, marker="o", label="test")
    plt.xlabel("ağaç derinliği (max_depth)")
    plt.ylabel("doğruluk")
    plt.title("Karar ağacı: derinlik ve aşırı öğrenme")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "03_derinlik_asiri_ogrenme.png", dpi=120)
    plt.close()

    # --- Karar agaci gorseli
    tree = fitted["Karar Agaci (entropi, derinlik=4)"]
    plt.figure(figsize=(22, 10))
    plot_tree(tree, feature_names=list(X.columns), class_names=["saglikli", "diyabet"],
              filled=True, rounded=True, fontsize=8)
    plt.title("Karar agaci (entropi, derinlik=4)")
    plt.savefig(OUT / "03_karar_agaci.png", dpi=110)
    plt.close()

    # --- Karisiklik matrisi ve ROC
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_estimator(fitted[best_name], X_te, y_te, ax=axes[0],
                                          display_labels=["sağlıklı", "diyabet"], cmap="Blues")
    axes[0].set(title=f"Karışıklık matrisi\n{best_name}", xlabel="Tahmin", ylabel="Gerçek")
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_te, y_te, ax=axes[1], name=name)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set(title="ROC eğrileri", xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı")
    axes[1].legend([f"{ad.split(' (ek')[0].replace('Agaci', 'Ağacı')}: AUC = {table.loc[ad, 'ROC-AUC']:.2f}" for ad in fitted],
                   fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT / "03_karisiklik_roc.png", dpi=120)
    plt.close()

    # --- Ozellik onemi (karar agaci + rastgele orman)
    imp = pd.DataFrame({
        "Karar Agaci": tree.feature_importances_,
        "Rastgele Orman": fitted["Rastgele Orman (ek karsilastirma)"].feature_importances_,
    }, index=X.columns).sort_values("Rastgele Orman")
    imp.plot.barh(figsize=(7, 4.5))
    plt.title("Ozellik onemleri")
    plt.tight_layout()
    plt.savefig(OUT / "03_ozellik_onemi.png", dpi=120)
    plt.close()

    save_text("03_siniflandirma.txt", "\n".join(lines))


if __name__ == "__main__":
    main()
