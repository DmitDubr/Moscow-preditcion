import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


class FlatPriceAnalyzer:
    """
    Анализ обновлённого датасета квартир (train.csv).

    Особенности обновлённого датасета:
      - много производных признаков (knn*, cluster_*, coord_*, *_sqm и т.д.)
      - категориальные: hm (тип дома), repair
      - пропуски закодированы флагами missing_*
      - целевая переменная: price

    Класс НЕ сохраняет новый датасет на диск.
    """

    TARGET = "price"

    # Базовые числовые признаки (сырые)
    BASE_NUMERIC = [
        "repair", "house_age", "closest_subway", "dist_to_subway",
        "sg", "lat", "lon", "agent_offers", "subway_offers",
        "address_offers", "rooms", "footage", "floor", "max_floor",
    ]

    # Производные числовые признаки (из обновлённого датасета)
    DERIVED_NUMERIC = [
        "missing_hm", "missing_repair", "missing_footage", "missing_max_floor",
        "area_per_room", "floor_ratio", "floors_above",
        "first_floor", "last_floor", "low_rise", "new_house", "old_house",
        "log_dist_to_subway", "east_km", "north_km", "center_km",
        "cluster_10_km", "cluster_30_km", "cluster_70_km", "cluster_150_km",
        "h3_freq", "closest_subway_freq",
        "cluster_10_sqm", "cluster_30_sqm", "cluster_70_sqm", "cluster_150_sqm",
        "subway_sqm", "zone_sqm", "metro_rooms_sqm",
        "coord_count", "coord_area", "coord_sqm", "coord_rooms_count",
        "coord_rooms_sqm", "local_estimate", "has_same_floor_area",
        "same_floor_estimate",
        "knn5_median", "knn5_mean", "knn5_std", "knn5_distance_km",
        "knn5_age", "knn5_area",
        "knn10_median", "knn10_mean", "knn10_std", "knn10_distance_km",
        "knn10_age", "knn10_area",
        "knn20_median", "knn20_mean", "knn20_std", "knn20_distance_km",
        "knn20_age", "knn20_area",
        "knn50_median", "knn50_mean", "knn50_std", "knn50_distance_km",
        "knn50_age", "knn50_area",
        "hm_freq",
    ]

    CATEGORICAL = ["hm", "repair"]

    # Флаги пропусков — не признаки для корреляции, а служебные индикаторы
    MISSING_FLAGS = [
        "missing_hm", "missing_repair", "missing_footage", "missing_max_floor",
    ]

    def __init__(self, csv_path: str = "train.csv"):
        self.csv_path = csv_path
        self.df_raw = None
        self.df = None
        self.numeric_cols = []
        self.corr_df = None

    # ------------------------------------------------------------------
    # 1. Загрузка и очистка
    # ------------------------------------------------------------------
    def load_and_clean(self) -> pd.DataFrame:
        self.df_raw = pd.read_csv(self.csv_path)

        print("=" * 80)
        print("ДО ОЧИСТКИ")
        print("=" * 80)
        print(f"Размер: {self.df_raw.shape}")
        print(f"Пропуски:\n{self.df_raw.isnull().sum()}")
        print(f"Дубликаты: {self.df_raw.duplicated().sum()}")

        df = self.df_raw.copy()

        # Удаляем строки с пропусками и дубликаты
        df = df.dropna()
        df = df.drop_duplicates()
        df = df.reset_index(drop=True)

        # Приводим категориальные к строкам (на случай смешанных типов)
        for c in self.CATEGORICAL:
            if c in df.columns:
                df[c] = df[c].astype(str)

        self.df = df

        print("\n" + "=" * 80)
        print("ПОСЛЕ ОЧИСТКИ")
        print("=" * 80)
        print(f"Размер: {self.df.shape}")
        print(f"Пропуски:\n{self.df.isnull().sum()}")
        print(f"Дубликаты: {self.df.duplicated().sum()}")

        # НЕ сохраняем на диск — только возвращаем
        return self.df

    # ------------------------------------------------------------------
    # 2. Корреляции с ценой
    # ------------------------------------------------------------------
    def analyze_correlations(self) -> pd.DataFrame:
        df = self.df
        candidates = self.BASE_NUMERIC + self.DERIVED_NUMERIC
        # Оставляем только реально существующие колонки
        self.numeric_cols = [c for c in candidates if c in df.columns]

        print("\n" + "=" * 80)
        print("КОРРЕЛЯЦИЯ С ЦЕНОЙ (Pearson / Spearman) — очищенные данные")
        print("=" * 80)

        results = []
        skipped = []

        for col in self.numeric_cols:
            # Принудительно приводим к числу (object -> NaN, если не парсится)
            s = pd.to_numeric(df[col], errors="coerce")
            t = pd.to_numeric(df[self.TARGET], errors="coerce")
            sub = pd.DataFrame({col: s, self.TARGET: t}).dropna()

            # Пропускаем, если мало данных или признак константный
            if len(sub) <= 2 or sub[col].nunique() <= 1:
                skipped.append((col, "мало данных / константа"))
                continue

            try:
                pr, pp = stats.pearsonr(sub[col], sub[self.TARGET])
                sr, sp = stats.spearmanr(sub[col], sub[self.TARGET])
            except Exception as e:
                skipped.append((col, f"{type(e).__name__}: {e}"))
                continue

            results.append({
                "feature": col,
                "n": len(sub),
                "pearson_r": round(pr, 4),
                "pearson_p": f"{pp:.2e}",
                "spearman_r": round(sr, 4),
                "spearman_p": f"{sp:.2e}",
                "significant": "да" if pp < 0.05 else "нет",
            })

        self.corr_df = (
            pd.DataFrame(results)
            .sort_values("pearson_r", key=lambda s: s.abs(), ascending=False)
        )
        print(self.corr_df.to_string(index=False))

        if skipped:
            print("\nПропущенные признаки:")
            for name, reason in skipped:
                print(f"  - {name}: {reason}")

        return self.corr_df

    # ------------------------------------------------------------------
    # 3. Корреляционная матрица
    # ------------------------------------------------------------------
    def plot_correlation_heatmap(self, max_features: int = 25):
        df = self.df
        # Берём топ признаков по |корреляции| + target, чтобы матрица читалась
        top = (
            self.corr_df.head(max_features)["feature"].tolist()
            if self.corr_df is not None
            else self.numeric_cols[:max_features]
        )
        cols = [c for c in top if c in df.columns] + [self.TARGET]
        cols = list(dict.fromkeys(cols))

        plt.figure(figsize=(14, 10))
        corr_matrix = df[cols].corr()
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                    annot_kws={"size": 7})
        plt.title("Корреляционная матрица (очищенные данные, топ признаков)")
        plt.tight_layout()
        plt.savefig("correlation_heatmap_new.png", dpi=120)
        plt.show()

    # ------------------------------------------------------------------
    # 4. Scatter-графики для ключевых признаков
    # ------------------------------------------------------------------
    def plot_scatter(self):
        df = self.df
        key_features = [
            f for f in [
                "house_age", "footage", "dist_to_subway", "closest_subway",
                "repair", "rooms", "floor", "sg", "agent_offers",
                "local_estimate", "knn5_median", "knn10_median",
                "area_per_room", "center_km",
            ]
            if f in df.columns
        ]

        n = len(key_features)
        ncols = 3
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(18, 5 * nrows))
        axes = np.atleast_1d(axes).flatten()

        for ax, feat in zip(axes, key_features):
            sub = df[[feat, self.TARGET]].dropna()
            ax.scatter(sub[feat], sub[self.TARGET], alpha=0.3, s=15)
            ax.set_xlabel(feat)
            ax.set_ylabel(self.TARGET)
            ax.set_title(f"{self.TARGET} vs {feat}")
            if len(sub) > 2 and sub[feat].nunique() > 1:
                z = np.polyfit(sub[feat], sub[self.TARGET], 1)
                xs = np.sort(sub[feat].values)
                ax.plot(xs, np.polyval(z, xs), "r-", lw=2)

        for ax in axes[len(key_features):]:
            ax.axis("off")

        plt.tight_layout()
        plt.savefig("scatter_plots_new.png", dpi=120)
        plt.show()

    # ------------------------------------------------------------------
    # 5. Boxplot для категориальных признаков
    # ------------------------------------------------------------------
    def plot_boxplots(self):
        df = self.df
        cat_feats = [f for f in self.CATEGORICAL if f in df.columns]
        if not cat_feats:
            print("Категориальные признаки не найдены — пропускаем boxplot.")
            return

        fig, axes = plt.subplots(1, len(cat_feats), figsize=(18, 5))
        axes = np.atleast_1d(axes)

        for ax, feat in zip(axes, cat_feats):
            sns.boxplot(data=df, x=feat, y=self.TARGET, ax=ax)
            ax.set_title(f"{self.TARGET} by {feat}")
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        plt.savefig("boxplots_new.png", dpi=120)
        plt.show()

    # ------------------------------------------------------------------
    # 6. Цена за кв.м по типу дома (hm)
    # ------------------------------------------------------------------
    def plot_price_per_sqm(self):
        df = self.df
        if "footage" in df.columns and "hm" in df.columns:
            df = df.copy()
            df["price_per_sqm"] = df[self.TARGET] / df["footage"]

            plt.figure(figsize=(10, 5))
            sns.boxplot(data=df, x="hm", y="price_per_sqm")
            plt.title("Цена за кв.м по типу дома (hm) — очищенные данные")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig("price_per_sqm_hm_new.png", dpi=120)
            plt.show()

    # ------------------------------------------------------------------
    # 7. Полный прогон
    # ------------------------------------------------------------------
    def run(self):
        self.load_and_clean()
        self.analyze_correlations()
        self.plot_correlation_heatmap()
        self.plot_scatter()
        self.plot_boxplots()
        self.plot_price_per_sqm()
        print("\nГотово! Датасет в памяти, графики — в *_new.png.")


if __name__ == "__main__":
    analyzer = FlatPriceAnalyzer("train.csv")
    analyzer.run()