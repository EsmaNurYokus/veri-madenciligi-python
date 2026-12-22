"""Bolum 12: Birliktelik kurallari - Sepet analizi (Apriori).

DIKKAT: Gercek market verisi olmadigi icin islemler (sepetler) bu betikte, bilinen
urun birliktelikleri gomulerek SENTETIK olarak uretilir (sabit tohum ile tekrarlanabilir).
Amac, algoritmanin gomulu kurallari geri bulup bulamadigini gostermektir.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from common import OUT, RANDOM_STATE, save_text

URUNLER = ["ekmek", "sut", "yumurta", "peynir", "zeytin", "cay", "seker", "makarna",
           "salca", "su", "meyve", "yogurt"]


def sentetik_sepetler(n=2000):
    rng = np.random.default_rng(RANDOM_STATE)
    sepetler = []
    for _ in range(n):
        s = {u for u in URUNLER if rng.random() < 0.12}  # arka plan gurultusu
        if rng.random() < 0.35:                         # kahvalti sepeti
            s |= {"ekmek", "peynir", "zeytin"}
            if rng.random() < 0.6:
                s.add("cay")
        if rng.random() < 0.25:                         # cay-seker
            s |= {"cay", "seker"}
        if rng.random() < 0.20:                         # makarna-salca
            s |= {"makarna", "salca"}
        if rng.random() < 0.20:                         # sut-yumurta-yogurt
            s |= {"sut", "yumurta"}
            if rng.random() < 0.5:
                s.add("yogurt")
        if s:
            sepetler.append(s)
    return sepetler


def main():
    sepetler = sentetik_sepetler()
    onehot = pd.DataFrame([{u: (u in s) for u in URUNLER} for s in sepetler])

    freq = apriori(onehot, min_support=0.08, use_colnames=True)
    rules = association_rules(freq, metric="confidence", min_threshold=0.6)
    # Okunabilirlik icin: tek urunlu sonuc (consequent) ve lift > 1.2
    rules = rules[(rules["lift"] > 1.2) & (rules["consequents"].map(len) == 1)]
    rules = rules.sort_values(["lift", "confidence"], ascending=False)

    def fmt(x):
        return ", ".join(sorted(x))

    out = rules.assign(onculler=rules["antecedents"].map(fmt),
                       soncullar=rules["consequents"].map(fmt))[
        ["onculler", "soncullar", "support", "confidence", "lift"]].round(3)

    lines = ["== Birliktelik kurallari (SENTETIK sepet verisi) ==",
             f"Islem sayisi: {len(sepetler)}  Sik oge kumesi sayisi: {len(freq)}",
             "min_support=0.08, min_confidence=0.6, lift>1.2, tek urunlu sonuc", "",
             out.head(15).to_string(index=False), "",
             "Veriye gomulen gruplar: kahvalti (ekmek, peynir, zeytin, cay), cay-seker, "
             "makarna-salca, sut-yumurta-yogurt. Algoritma bu gruplari geri bulur; "
             "ek olarak, gruplar ayni sepette birlikte gectigi icin gruplar arasi "
             "(ornegin makarna, peynir -> salca) kurallar da gorulebilir, bunlar veri uretim "
             "surecinin yan etkisidir.",
             "support: kuralin gectigi sepet orani; confidence: onculler varken sonucun "
             "gorulme orani; lift: sonucun, bagimsiz olsaydi beklenenin kac kati sik gorulmesi."]
    save_text("05_birliktelik.txt", "\n".join(lines))

    top = out.head(10).iloc[::-1]
    plt.figure(figsize=(9, 5))
    labels = top["onculler"] + " -> " + top["soncullar"]
    plt.barh(labels, top["lift"], color="#dd8452")
    plt.axvline(1, color="k", ls="--", alpha=0.4)
    plt.xlabel("lift")
    plt.title("En yuksek lift'li 10 kural (sentetik veri)")
    plt.tight_layout()
    plt.savefig(OUT / "05_birliktelik_lift.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
