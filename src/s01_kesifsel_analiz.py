"""Bolum 3, 5, 6: Veri on isleme, Pandas ile inceleme, Matplotlib/Seaborn gorsellestirme."""
import matplotlib.pyplot as plt
import seaborn as sns

from common import OUT, load_pima, save_text


def main():
    raw = load_pima(clean=False)
    df = load_pima(clean=True)

    # --- Eksik (0 olarak kodlanmis) deger raporu
    from common import ZERO_AS_MISSING
    zero_counts = (raw[ZERO_AS_MISSING] == 0).sum()
    report = ["== Veri seti: Pima Indians Diabetes ==",
              f"Satir x sutun: {raw.shape}", "",
              "== Betimsel istatistikler (temizlenmis) ==",
              df.describe().round(2).to_string(), "",
              "== 0 olarak kodlanmis (eksik) deger sayilari ==",
              zero_counts.to_string(), "",
              "== Sinif dagilimi (1 = diyabet) ==",
              df["class"].value_counts().to_string()]
    save_text("01_kesifsel_analiz.txt", "\n".join(report))

    # --- Histogramlar
    df.drop(columns="class").hist(bins=20, figsize=(12, 8), color="#4c72b0")
    plt.suptitle("Ozelliklerin dagilimi")
    plt.tight_layout()
    plt.savefig(OUT / "01_histogramlar.png", dpi=120)
    plt.close()

    # --- Korelasyon matrisi (Seaborn heatmap)
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Korelasyon matrisi")
    plt.tight_layout()
    plt.savefig(OUT / "01_korelasyon.png", dpi=120)
    plt.close()

    # --- Sinifa gore kutu grafikleri
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), df.columns.drop("class")):
        sns.boxplot(data=df, x="class", y=col, ax=ax, hue="class", legend=False)
    plt.suptitle("Ozelliklerin diyabet sinifina gore dagilimi")
    plt.tight_layout()
    plt.savefig(OUT / "01_kutu_grafikleri.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
