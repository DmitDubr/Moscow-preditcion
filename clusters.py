import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Загрузка данных
df = pd.read_csv('train_new.csv')

# Выбираем нужные колонки и убираем пропуски
coords = df[['lat', 'lon', 'closest_subway', 'price', 'rooms']].dropna().reset_index(drop=True)

# Приводим rooms к int (на случай float)
coords['rooms'] = coords['rooms'].astype(int)

# --- 1. KMeans-кластеризация по координатам (общая для всех) ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(coords[['lat', 'lon']])
n_clusters = 200
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
coords['kmeans_cluster'] = kmeans.fit_predict(X_scaled)
centers = scaler.inverse_transform(kmeans.cluster_centers_)

# --- 2. График по closest_subway (общий) ---
subways = coords['closest_subway'].unique()
cmap = plt.get_cmap('tab20', len(subways))
subway_colors = {s: cmap(i) for i, s in enumerate(subways)}

plt.figure(figsize=(12, 9))
for s in subways:
    mask = coords['closest_subway'] == s
    plt.scatter(
        coords.loc[mask, 'lon'], coords.loc[mask, 'lat'],
        color=subway_colors[s], s=20, alpha=0.75,
        label=f'метро {int(s)}' if len(subways) <= 20 else None
    )
plt.scatter(centers[:, 1], centers[:, 0], c='red', marker='X', s=22,
            edgecolors='black', linewidths=2, label='Центры KMeans')
plt.xlabel('lon (долгота)')
plt.ylabel('lat (широта)')
plt.title('Точки, раскрашенные по ближайшему метро (closest_subway)')
plt.grid(True, alpha=0.3)
if len(subways) <= 20:
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
else:
    plt.legend(loc='best')
plt.tight_layout()
plt.show()

# --- 3. График: градиент по цене (общий) ---
plt.figure(figsize=(12, 9))
price = coords['price'].values.astype(float)
pmin, pmax = price.min(), price.max()
price_norm = (price - pmin) / (pmax - pmin) if pmax > pmin else np.zeros_like(price)
sizes = 15 + 85 * price_norm
sc = plt.scatter(coords['lon'], coords['lat'], c=price, cmap='plasma',
                 s=sizes, alpha=0.85, edgecolors='none')
plt.scatter(centers[:, 1], centers[:, 0], c='red', marker='X', s=22,
            edgecolors='black', linewidths=2, label='Центры KMeans')
cbar = plt.colorbar(sc)
cbar.set_label('Цена (чем ярче — тем дороже)')
plt.xlabel('lon (долгота)')
plt.ylabel('lat (широта)')
plt.title('Точки по координатам, градиент по цене (яркость ∝ цена)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# --- 4. Разбивка по количеству комнат ---
rooms_values = sorted(coords['rooms'].unique())
print(f"Уникальные значения rooms: {rooms_values}")

# 4a. Для каждого числа комнат — свой график с градиентом по цене
for r in rooms_values:
    sub = coords[coords['rooms'] == r]
    if len(sub) == 0:
        continue

    plt.figure(figsize=(10, 8))

    p = sub['price'].values.astype(float)
    pmin_r, pmax_r = p.min(), p.max()
    pnorm_r = (p - pmin_r) / (pmax_r - pmin_r) if pmax_r > pmin_r else np.zeros_like(p)
    sizes_r = 15 + 85 * pnorm_r

    sc = plt.scatter(sub['lon'], sub['lat'], c=p, cmap='plasma',
                     s=sizes_r, alpha=0.85, edgecolors='none')

    # Центры KMeans, пересчитанные только для этого подмножества (для наглядности)
    if len(sub) >= n_clusters:
        scaler_r = StandardScaler()
        Xr = scaler_r.fit_transform(sub[['lat', 'lon']])
        km_r = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(Xr)
        centers_r = scaler_r.inverse_transform(km_r.cluster_centers_)
        plt.scatter(centers_r[:, 1], centers_r[:, 0], c='red', marker='X', s=22,
                    edgecolors='black', linewidths=2, label='Центры KMeans')

    cbar = plt.colorbar(sc)
    cbar.set_label('Цена (чем ярче — тем дороже)')
    plt.xlabel('lon (долгота)')
    plt.ylabel('lat (широта)')
    plt.title(f'Квартиры с {r} комн. — градиент по цене (n={len(sub)})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    print(f"rooms={r}: n={len(sub)}, цена min={pmin_r:,.0f}, max={pmax_r:,.0f}")

# 4b. Опционально: сетка 2xN со всеми комнатами сразу (градиент по цене)
ncols = min(3, len(rooms_values))
nrows = int(np.ceil(len(rooms_values) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
axes = np.array(axes).reshape(-1)

for ax, r in zip(axes, rooms_values):
    sub = coords[coords['rooms'] == r]
    p = sub['price'].values.astype(float)
    pmin_r, pmax_r = p.min(), p.max()
    pnorm_r = (p - pmin_r) / (pmax_r - pmin_r) if pmax_r > pmin_r else np.zeros_like(p)
    sizes_r = 15 + 85 * pnorm_r
    ax.scatter(sub['lon'], sub['lat'], c=p, cmap='plasma',
               s=sizes_r, alpha=0.85, edgecolors='none')
    ax.set_title(f'rooms={r} (n={len(sub)})')
    ax.set_xlabel('lon')
    ax.set_ylabel('lat')
    ax.grid(True, alpha=0.3)

# Скрываем лишние оси
for ax in axes[len(rooms_values):]:
    ax.axis('off')

fig.suptitle('Градиент по цене, разбивка по количеству комнат', fontsize=14)
plt.tight_layout()
plt.show()