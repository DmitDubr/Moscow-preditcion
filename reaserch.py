import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ============================================================
# 1. ЗАГРУЗКА И ОЧИСТКА ДАННЫХ
# ============================================================
df = pd.read_csv('train.csv')

print("=" * 80)
print("ДО ОЧИСТКИ")
print("=" * 80)
print(f"Размер: {df.shape}")
print(f"Пропуски:\n{df.isnull().sum()}")
print(f"Дубликаты: {df.duplicated().sum()}")

# Удаляем строки с пропусками (пустые строки)
df = df.dropna()

# Удаляем дубликаты
df = df.drop_duplicates()

# Сброс индекса после очистки
df = df.reset_index(drop=True)

print("\n" + "=" * 80)
print("ПОСЛЕ ОЧИСТКИ")
print("=" * 80)
print(f"Размер: {df.shape}")
print(f"Пропуски:\n{df.isnull().sum()}")
print(f"Дубликаты: {df.duplicated().sum()}")

# Сохраняем очищенный датасет
df.to_csv('train_new.csv', index=False)
print("\nОчищенный датасет сохранён как 'train_new.csv'")

# ============================================================
# 2. ПОВТОРНЫЙ АНАЛИЗ КОРРЕЛЯЦИЙ НА ОЧИЩЕННЫХ ДАННЫХ
# ============================================================
TARGET = 'price'

numeric_cols = ['repair', 'house_age', 'closest_subway', 'dist_to_subway',
                'sg', 'lat', 'lon', 'agent_offers', 'subway_offers',
                'address_offers', 'rooms', 'footage', 'floor', 'max_floor']

# Оставляем только те колонки, которые реально есть в датафрейме
numeric_cols = [c for c in numeric_cols if c in df.columns]

print("\n" + "=" * 80)
print("КОРРЕЛЯЦИЯ С ЦЕНОЙ (Pearson / Spearman) — очищенные данные")
print("=" * 80)

corr_results = []
for col in numeric_cols:
    sub = df[[col, TARGET]].dropna()
    if len(sub) > 2:
        pearson_r, pearson_p = stats.pearsonr(sub[col], sub[TARGET])
        spearman_r, spearman_p = stats.spearmanr(sub[col], sub[TARGET])
        corr_results.append({
            'feature': col,
            'n': len(sub),
            'pearson_r': round(pearson_r, 4),
            'pearson_p': f"{pearson_p:.2e}",
            'spearman_r': round(spearman_r, 4),
            'spearman_p': f"{spearman_p:.2e}",
            'significant': 'да' if pearson_p < 0.05 else 'нет'
        })

corr_df = pd.DataFrame(corr_results).sort_values('pearson_r', key=abs, ascending=False)
print(corr_df.to_string(index=False))

# ============================================================
# 3. ВИЗУАЛИЗАЦИЯ — КОРРЕЛЯЦИОННАЯ МАТРИЦА
# ============================================================
plt.figure(figsize=(14, 10))
corr_matrix = df[numeric_cols + [TARGET]].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Корреляционная матрица (очищенные данные)')
plt.tight_layout()
plt.savefig('correlation_heatmap_new.png', dpi=120)
plt.show()

# ============================================================
# 4. SCATTER-ГРАФИКИ ДЛЯ КЛЮЧЕВЫХ ПРИЗНАКОВ
# ============================================================
key_features = [f for f in ['house_age', 'footage', 'dist_to_subway', 'closest_subway',
                            'repair', 'rooms', 'floor', 'sg', 'agent_offers']
                if f in df.columns]

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
for ax, feat in zip(axes.flatten(), key_features):
    sub = df[[feat, TARGET]].dropna()
    ax.scatter(sub[feat], sub[TARGET], alpha=0.3, s=15)
    ax.set_xlabel(feat)
    ax.set_ylabel('price')
    ax.set_title(f'price vs {feat}')
    if len(sub) > 2 and sub[feat].nunique() > 1:
        z = np.polyfit(sub[feat], sub[TARGET], 1)
        xs = np.sort(sub[feat].values)
        ax.plot(xs, np.polyval(z, xs), 'r-', lw=2)
plt.tight_layout()
plt.savefig('scatter_plots_new.png', dpi=120)
plt.show()

# ============================================================
# 5. BOXPLOT ДЛЯ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ
# ============================================================
cat_feats = [f for f in ['repair', 'hm', 'rooms'] if f in df.columns]
fig, axes = plt.subplots(1, len(cat_feats), figsize=(18, 5))
if len(cat_feats) == 1:
    axes = [axes]
for ax, feat in zip(axes, cat_feats):
    sns.boxplot(data=df, x=feat, y=TARGET, ax=ax)
    ax.set_title(f'price by {feat}')
plt.tight_layout()
plt.savefig('boxplots_new.png', dpi=120)
plt.show()

# ============================================================
# 6. ЦЕНА ЗА КВ.М ПО ТИПУ ДОМА
# ============================================================
if 'footage' in df.columns and 'hm' in df.columns:
    df['price_per_sqm'] = df[TARGET] / df['footage']
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=df, x='hm', y='price_per_sqm')
    plt.title('Цена за кв.м по типу дома (hm) — очищенные данные')
    plt.tight_layout()
    plt.savefig('price_per_sqm_hm_new.png', dpi=120)
    plt.show()

print("\nГотово! Очищенный датасет сохранён как train_new.csv, графики — в *_new.png.")