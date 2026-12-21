import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CAT = True
except Exception:
    HAS_CAT = False


# ============================================================
# DatasetSplitter — стратификация по бинну таргета
# ============================================================
class DatasetSplitter:
    def __init__(self, df: pd.DataFrame, target: str = 'price',
                 val_size: float = 0.3, random_state: int = 42,
                 stratify_col: str = None, n_strat_bins: int = 10):
        self.df = df.copy()
        self.target = target
        self.val_size = val_size
        self.random_state = random_state
        self.stratify_col = stratify_col
        self.n_strat_bins = n_strat_bins
        self.train_df = None
        self.val_df = None

    def split(self):
        stratify = None
        if self.stratify_col and self.stratify_col in self.df.columns:
            stratify = self.df[self.stratify_col].fillna('missing').astype(str)
        else:
            try:
                bins = pd.qcut(self.df[self.target], q=self.n_strat_bins,
                               labels=False, duplicates='drop')
                stratify = bins
            except Exception:
                stratify = None

        self.train_df, self.val_df = train_test_split(
            self.df, test_size=self.val_size,
            random_state=self.random_state, stratify=stratify
        )
        self.train_df = self.train_df.reset_index(drop=True)
        self.val_df = self.val_df.reset_index(drop=True)
        return self.train_df, self.val_df

    def info(self):
        if self.train_df is None:
            self.split()
        print(f"Train: {len(self.train_df)} строк ({len(self.train_df)/len(self.df)*100:.1f}%)")
        print(f"Val:   {len(self.val_df)} строк ({len(self.val_df)/len(self.df)*100:.1f}%)")
        print(f"Средняя цена train: {self.train_df[self.target].mean():,.0f}")
        print(f"Средняя цена val:   {self.val_df[self.target].mean():,.0f}")


# ============================================================
# FeatureBuilder — новые признаки
# ============================================================
class FeatureBuilder:
    def __init__(self, current_year: int = 2025):
        self.current_year = current_year

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        cols = set(df.columns)

        if {'floor', 'total_floors'} <= cols:
            tf = df['total_floors'].replace(0, np.nan)
            df['floor_ratio'] = df['floor'] / tf
            df['is_first_floor'] = (df['floor'] == 1).astype(np.int8)
            df['is_last_floor'] = (df['floor'] == df['total_floors']).astype(np.int8)

        if {'area', 'rooms'} <= cols:
            df['area_per_room'] = df['area'] / df['rooms'].replace(0, np.nan)

        if 'year_built' in cols:
            df['age'] = self.current_year - df['year_built']

        if {'area', 'kitchen_area'} <= cols:
            df['kitchen_ratio'] = df['kitchen_area'] / df['area'].replace(0, np.nan)

        return df


# ============================================================
# TreePreprocessor — параметрические признаки для уровней 2 и 3
# ============================================================
class TreePreprocessor:
    """
    Готовит матрицу для регрессионного ансамбля и дерева:
      - категориальные low-card -> one-hot;
      - категориальные high-card -> OOF target encoding;
      - числовые -> как есть (NaN -> медиана);
      - 'rooms', 'lat', 'lon' принудительно исключаются.
    """

    def __init__(self, categorical_cols=None, drop_cols=None,
                 high_card_threshold: int = 20, te_smoothing: float = 10.0,
                 n_te_folds: int = 5, random_state: int = 42,
                 always_drop=('rooms', 'lat', 'lon')):
        self.categorical_cols = list(categorical_cols or [])
        self.drop_cols = list(drop_cols or [])
        self.high_card_threshold = high_card_threshold
        self.te_smoothing = te_smoothing
        self.n_te_folds = n_te_folds
        self.random_state = random_state
        self.always_drop = set(always_drop)

        self.numeric_cols = []
        self.low_card_cols = []
        self.high_card_cols = []
        self.te_maps = {}
        self.te_prior = {}
        self.fill_values = {}
        self.feature_order = None

    def _fit_te(self, s: pd.Series, y: pd.Series):
        prior = float(y.mean())
        stats = pd.DataFrame({'cat': s.values, 'y': y.values}) \
                  .groupby('cat')['y'].agg(['sum', 'count'])
        te = (stats['sum'] + prior * self.te_smoothing) / \
             (stats['count'] + self.te_smoothing)
        return te.to_dict(), prior

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series):
        drop = set(self.drop_cols) | self.always_drop
        X = X_train.drop(columns=[c for c in drop if c in X_train.columns],
                         errors='ignore').copy()

        auto_cat = [c for c in X.columns
                    if not pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_cols = list(dict.fromkeys(self.categorical_cols + auto_cat))
        self.numeric_cols = [c for c in X.columns if c not in self.categorical_cols]

        for col in self.numeric_cols:
            X[col] = pd.to_numeric(X[col], errors='coerce')
            med = X[col].median()
            self.fill_values[col] = 0.0 if pd.isna(med) else float(med)
            X[col] = X[col].fillna(self.fill_values[col])

        for col in self.categorical_cols:
            if col not in X.columns:
                continue
            X[col] = X[col].fillna('missing').astype(str)
            if X[col].nunique() <= self.high_card_threshold:
                self.low_card_cols.append(col)
            else:
                self.high_card_cols.append(col)

        if self.low_card_cols:
            dummies = pd.get_dummies(
                X[self.low_card_cols], prefix=self.low_card_cols,
                dummy_na=False, dtype=np.int8
            )
            X = pd.concat([X.drop(columns=self.low_card_cols), dummies], axis=1)

        for col in self.high_card_cols:
            s = X[col].reset_index(drop=True)
            y = y_train.reset_index(drop=True)
            oof = pd.Series(index=s.index, dtype=float)
            kf = KFold(n_splits=self.n_te_folds, shuffle=True,
                       random_state=self.random_state)
            for tr_idx, va_idx in kf.split(s):
                te_map, prior = self._fit_te(s.iloc[tr_idx], y.iloc[tr_idx])
                oof.iloc[va_idx] = s.iloc[va_idx].map(te_map).fillna(prior).values
            te_map, prior = self._fit_te(s, y)
            self.te_maps[col] = te_map
            self.te_prior[col] = prior
            X[f'te_{col}'] = oof.values
            X = X.drop(columns=[col])

        self.feature_order = list(X.columns)
        return X[self.feature_order]

    def transform(self, X: pd.DataFrame):
        drop = set(self.drop_cols) | self.always_drop
        X = X.drop(columns=[c for c in drop if c in X.columns],
                   errors='ignore').copy()

        for col in self.numeric_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors='coerce')
                X[col] = X[col].fillna(self.fill_values.get(col, 0.0))
            else:
                X[col] = self.fill_values.get(col, 0.0)

        for col in self.low_card_cols:
            if col in X.columns:
                X[col] = X[col].fillna('missing').astype(str)
            else:
                X[col] = 'missing'

        if self.low_card_cols:
            dummies = pd.get_dummies(
                X[self.low_card_cols], prefix=self.low_card_cols,
                dummy_na=False, dtype=np.int8
            )
            X = pd.concat([X.drop(columns=self.low_card_cols), dummies], axis=1)

        for col in self.high_card_cols:
            if col in X.columns:
                s = X[col].fillna('missing').astype(str)
                X[f'te_{col}'] = s.map(self.te_maps[col]).fillna(self.te_prior[col])
                X = X.drop(columns=[col])
            else:
                X[f'te_{col}'] = self.te_prior.get(col, 0.0)

        for c in self.feature_order:
            if c not in X.columns:
                X[c] = 0
        return X[self.feature_order]


# ============================================================
# Уровень 1: KNN по координатам
# ============================================================
class SpatialKNN:
    def __init__(self, k: int = 7, weights: str = 'distance'):
        self.k = k
        self.weights = weights
        self.scaler = StandardScaler()
        self.knn = KNeighborsRegressor(n_neighbors=k, weights=weights)

    def fit(self, coords: np.ndarray, y: np.ndarray):
        cs = self.scaler.fit_transform(np.asarray(coords, dtype=float))
        self.knn.fit(cs, np.asarray(y, dtype=float))
        return self

    def predict(self, coords: np.ndarray):
        cs = self.scaler.transform(np.asarray(coords, dtype=float))
        return self.knn.predict(cs)


# ============================================================
# Уровень 2: небольшой ансамбль регрессий (XGB + LGBM + Cat)
# ============================================================
DEFAULT_PARAMS = {
    "xgb": {
        "n_estimators": 900, "learning_rate": 0.0611797617339553,
        "max_depth": 7, "min_child_weight": 7,
        "subsample": 0.6479101235714347,
        "colsample_bytree": 0.6490532989345373,
        "reg_lambda": 8.191407057943733, "reg_alpha": 0.0
    },
    "lgbm": {
        "n_estimators": 1500, "learning_rate": 0.018880383019007515,
        "num_leaves": 159, "max_depth": -1,
        "min_child_samples": 8, "subsample": 0.7063190238560286,
        "colsample_bytree": 0.5212635189831824,
        "reg_lambda": 2.164818008489414
    },
    "cat": {
        "iterations": 1700, "learning_rate": 0.025480914257043043,
        "depth": 7, "l2_leaf_reg": 2.678247512047476
    }
}


def build_regressors(params, random_state=42):
    """XGB + LGBM + Cat (без HGB)."""
    models = {}
    if HAS_XGB:
        p = params['xgb']
        models['xgb'] = XGBRegressor(
            n_estimators=p['n_estimators'], learning_rate=p['learning_rate'],
            max_depth=p['max_depth'], min_child_weight=p['min_child_weight'],
            subsample=p['subsample'], colsample_bytree=p['colsample_bytree'],
            reg_lambda=p['reg_lambda'], reg_alpha=p.get('reg_alpha', 0.0),
            tree_method='hist', random_state=random_state, n_jobs=-1,
            verbosity=0,
        )
    if HAS_LGBM:
        p = params['lgbm']
        models['lgbm'] = LGBMRegressor(
            n_estimators=p['n_estimators'], learning_rate=p['learning_rate'],
            num_leaves=p['num_leaves'], max_depth=p.get('max_depth', -1),
            min_child_samples=p['min_child_samples'],
            subsample=p['subsample'], colsample_bytree=p['colsample_bytree'],
            reg_lambda=p['reg_lambda'], random_state=random_state,
            n_jobs=-1, verbose=-1,
        )
    if HAS_CAT:
        p = params['cat']
        models['cat'] = CatBoostRegressor(
            iterations=p['iterations'], learning_rate=p['learning_rate'],
            depth=p['depth'], l2_leaf_reg=p['l2_leaf_reg'],
            random_seed=random_state, verbose=0, allow_writing_files=False,
            loss_function='RMSE',
        )
    return models


class RegressionStack:
    """
    OOF-стек над XGB/LGBM/Cat. Мета-модель — Ridge(positive=True).
    Обучается на произвольном таргете (в нашем случае — на остатке).
    """

    def __init__(self, params=DEFAULT_PARAMS, n_folds=5,
                 random_state=42, meta_alpha=1.0):
        self.params = params
        self.n_folds = n_folds
        self.random_state = random_state
        self.meta_alpha = meta_alpha
        self.base_models = {}
        self.meta = None
        self.model_names = []

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        kf = KFold(n_splits=self.n_folds, shuffle=True,
                   random_state=self.random_state)
        self.model_names = list(build_regressors(self.params, self.random_state).keys())
        oof = np.zeros((len(X), len(self.model_names)))

        for fold, (tr, va) in enumerate(kf.split(X)):
            models = build_regressors(self.params, self.random_state + fold)
            preds = []
            for name in self.model_names:
                m = models[name]
                m.fit(X.iloc[tr], y.iloc[tr])
                preds.append(m.predict(X.iloc[va]))
            oof[va] = np.vstack(preds).T

        self.meta = Ridge(alpha=self.meta_alpha, positive=True)
        self.meta.fit(oof, y.values)

        self.base_models = build_regressors(self.params, self.random_state)
        for name in self.model_names:
            self.base_models[name].fit(X, y.values)
        return self

    def predict(self, X):
        preds = np.vstack([
            self.base_models[name].predict(X) for name in self.model_names
        ]).T
        return self.meta.predict(preds)

    def print_weights(self, title=''):
        if self.meta is None:
            return
        parts = [f"{n}={w:.3f}" for n, w in zip(self.model_names, self.meta.coef_)]
        print(f"Веса стека {title}: " + ", ".join(parts) +
              f", intercept={self.meta.intercept_:.3f}")


# ============================================================
# Последовательный гибрид: KNN -> стек -> дерево
# ============================================================
class SequentialKNNStackTree:
    """
    Уровень 1: KNN по (lat, lon) -> p1.
    Уровень 2: RegressionStack (XGB+LGBM+Cat) на параметрических
               признаках, обучается на остатке y - p1 -> p2.
    Уровень 3: DecisionTree на параметрических признаках,
               обучается на остатке y - p1 - p2 -> p3.
    Итог: p = p1 + p2 + p3. Никаких весов SLSQP — чистая
    последовательная остаточная коррекция.
    """

    def __init__(self, params=DEFAULT_PARAMS, knn_k=7,
                 n_stack_folds=5, tree_max_depth=6,
                 tree_min_samples_leaf=25, random_state=42,
                 log_target=True):
        self.params = params
        self.knn_k = knn_k
        self.n_stack_folds = n_stack_folds
        self.tree_max_depth = tree_max_depth
        self.tree_min_samples_leaf = tree_min_samples_leaf
        self.random_state = random_state
        self.log_target = log_target

        self.spatial = None
        self.stack = None
        self.tree = None

    def _to(self, y):
        y = np.asarray(y, dtype=float)
        return np.log1p(y) if self.log_target else y

    def _from(self, y):
        y = np.asarray(y, dtype=float)
        return np.expm1(y) if self.log_target else y

    def _oof_knn(self, coords, y_t):
        kf = KFold(n_splits=self.n_stack_folds, shuffle=True,
                   random_state=self.random_state)
        oof = np.empty(len(coords))
        for tr, va in kf.split(coords):
            sp = SpatialKNN(k=self.knn_k).fit(coords[tr], y_t[tr])
            oof[va] = sp.predict(coords[va])
        return oof

    def _oof_knn_stack(self, X_tree, coords, y_t):
        """
        OOF для связки KNN + стек: на каждом фолде KNN и стек
        обучаются только на train-части фолда, предсказывают на val.
        Возвращает OOF-предсказание p1+p2.
        """
        kf = KFold(n_splits=self.n_stack_folds, shuffle=True,
                   random_state=self.random_state + 1)
        oof = np.empty(len(X_tree))
        for tr, va in kf.split(X_tree):
            sp = SpatialKNN(k=self.knn_k).fit(coords[tr], y_t[tr])
            p1_tr = sp.predict(coords[tr])
            p1_va = sp.predict(coords[va])
            resid_tr = y_t[tr] - p1_tr

            stack = RegressionStack(
                params=self.params, n_folds=3,
                random_state=self.random_state + 100,
                meta_alpha=1.0
            ).fit(X_tree.iloc[tr], resid_tr)
            p2_va = stack.predict(X_tree.iloc[va])
            oof[va] = p1_va + p2_va
        return oof

    def fit(self, X_tree, coords, y):
        y_t = self._to(y)
        coords = np.asarray(coords, dtype=float)

        # --- Уровень 1: KNN на всём train ---
        self.spatial = SpatialKNN(k=self.knn_k).fit(coords, y_t)

        # OOF KNN -> остаток 1
        oof_knn = self._oof_knn(coords, y_t)
        resid1 = y_t - oof_knn

        # --- Уровень 2: стек на остатке 1 ---
        self.stack = RegressionStack(
            params=self.params, n_folds=self.n_stack_folds,
            random_state=self.random_state + 7, meta_alpha=1.0
        ).fit(X_tree, resid1)
        self.stack.print_weights(title='(resid1)')

        # OOF связки KNN+стек -> остаток 2
        oof_knn_stack = self._oof_knn_stack(X_tree, coords, y_t)
        resid2 = y_t - oof_knn_stack

        # --- Уровень 3: дерево на остатке 2 ---
        self.tree = DecisionTreeRegressor(
            max_depth=self.tree_max_depth,
            min_samples_leaf=self.tree_min_samples_leaf,
            random_state=self.random_state,
        ).fit(X_tree, resid2)

        return self

    def predict(self, X_tree, coords):
        coords = np.asarray(coords, dtype=float)
        p1 = self.spatial.predict(coords)
        p2 = self.stack.predict(X_tree)
        p3 = self.tree.predict(X_tree)
        return self._from(p1 + p2 + p3)


# ============================================================
# Маршрутизация по комнатам
# ============================================================
class RoomsRouterSequential:
    def __init__(self, rooms_values=(1, 2), rooms_col='rooms',
                 params=DEFAULT_PARAMS, knn_k=7,
                 n_stack_folds=5, tree_max_depth=6,
                 tree_min_samples_leaf=25,
                 random_state=42, log_target=True):
        self.rooms_values = tuple(rooms_values)
        self.rooms_col = rooms_col
        self.params = params
        self.knn_k = knn_k
        self.n_stack_folds = n_stack_folds
        self.tree_max_depth = tree_max_depth
        self.tree_min_samples_leaf = tree_min_samples_leaf
        self.random_state = random_state
        self.log_target = log_target
        self.models = {}
        self.fallback_rooms = None

    def fit(self, X_tree, coords, y, rooms=None):
        if rooms is None:
            rooms = np.asarray(X_tree[self.rooms_col])
        rooms = np.asarray(rooms)

        for rv in self.rooms_values:
            m = rooms == rv
            n = int(m.sum())
            print(f"\n{'='*80}\nОБУЧЕНИЕ (KNN -> стек -> дерево) ДЛЯ rooms == {rv} (n={n})\n{'='*80}")
            if n == 0:
                print(f"[WARN] нет строк с rooms == {rv}")
                continue

            model = SequentialKNNStackTree(
                params=self.params,
                knn_k=self.knn_k,
                n_stack_folds=self.n_stack_folds,
                tree_max_depth=self.tree_max_depth,
                tree_min_samples_leaf=self.tree_min_samples_leaf,
                random_state=self.random_state,
                log_target=self.log_target,
            )
            model.fit(
                X_tree.loc[m].reset_index(drop=True),
                np.asarray(coords)[m],
                np.asarray(y)[m],
            )
            self.models[rv] = model

        self.fallback_rooms = list(self.models.keys())[0] if self.models else None
        return self

    def predict(self, X_tree, coords, rooms=None):
        if rooms is None:
            rooms = np.asarray(X_tree[self.rooms_col])
        rooms = np.asarray(rooms)
        pred = np.full(len(X_tree), np.nan)
        for rv, model in self.models.items():
            m = rooms == rv
            if m.any():
                pred[m] = model.predict(
                    X_tree.loc[m].reset_index(drop=True),
                    np.asarray(coords)[m]
                )
        unknown = np.isnan(pred)
        if unknown.any():
            print(f"[WARN] {unknown.sum()} строк с неизвестным rooms — fallback "
                  f"на rooms={self.fallback_rooms}.")
            pred[unknown] = self.models[self.fallback_rooms].predict(
                X_tree.loc[unknown].reset_index(drop=True),
                np.asarray(coords)[unknown]
            )
        return pred

    def evaluate(self, X_tree, coords, y, rooms=None, name='set'):
        pred = self.predict(X_tree, coords, rooms)
        y_arr = np.asarray(y, dtype=float)
        mae = mean_absolute_error(y_arr, pred)
        rmse = np.sqrt(mean_squared_error(y_arr, pred))
        r2 = r2_score(y_arr, pred)
        mape = np.mean(np.abs((y_arr - pred) / np.abs(y_arr))) * 100
        print(f"\n[{name}] MAE={mae:,.0f} | RMSE={rmse:,.0f} | "
              f"R2={r2:.4f} | MAPE={mape:.2f}%")

        rooms_arr = np.asarray(rooms if rooms is not None
                               else X_tree[self.rooms_col])
        for rv in self.rooms_values:
            m = rooms_arr == rv
            if not m.any():
                continue
            p = pred[m]
            yy = y_arr[m]
            print(f"  rooms=={rv}: n={m.sum()} | "
                  f"MAE={mean_absolute_error(yy, p):,.0f} | "
                  f"RMSE={np.sqrt(mean_squared_error(yy, p)):,.0f} | "
                  f"R2={r2_score(yy, p):.4f} | "
                  f"MAPE={np.mean(np.abs((yy - p) / np.abs(yy))) * 100:.2f}%")
        return {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape}


# ============================================================
# main
# ============================================================
def main():
    df = pd.read_csv('train.csv')
    print(f"Исходный датасет: {df.shape}")

    fb = FeatureBuilder()
    df = fb.transform(df)
    print(f"После feature engineering: {df.shape}")

    rooms_values = (1, 2)
    before = len(df)
    df = df[df['rooms'].isin(rooms_values)].reset_index(drop=True)
    print(f"Фильтр rooms in {rooms_values}: {before} -> {len(df)}")

    splitter = DatasetSplitter(df, target='price', val_size=0.2,
                               random_state=42, n_strat_bins=10)
    splitter.split()
    splitter.info()

    train_df = splitter.train_df.copy()
    val_df = splitter.val_df.copy()

    # Клиппинг таргета на train
    lo, hi = train_df['price'].quantile([0.005, 0.995])
    train_df['price'] = train_df['price'].clip(lo, hi)
    print(f"Клиппинг таргета train: [{lo:,.0f}; {hi:,.0f}]")

    coords_train = train_df[['lat', 'lon']].to_numpy(dtype=float)
    coords_val = val_df[['lat', 'lon']].to_numpy(dtype=float)
    y_train = train_df['price'].to_numpy(dtype=float)
    y_val = val_df['price'].to_numpy(dtype=float)
    rooms_train = train_df['rooms'].to_numpy()
    rooms_val = val_df['rooms'].to_numpy()

    # --- Препроцессинг параметрических признаков ---
    preprocessor = TreePreprocessor(
        categorical_cols=['hm'],
        drop_cols=['id'],
        high_card_threshold=28,
        te_smoothing=15.0,
        n_te_folds=6,
        random_state=42,
        always_drop=('rooms', 'lat', 'lon'),
    )
    X_tree_train = preprocessor.fit_transform(
        train_df.drop(columns=['price']), train_df['price']
    )
    X_tree_val = preprocessor.transform(val_df.drop(columns=['price']))
    print(f"\nПризнаки уровней 2-3: train={X_tree_train.shape}, "
          f"val={X_tree_val.shape}")
    print(f"  rooms в признаках? {'rooms' in X_tree_train.columns}")
    print(f"  lat/lon в признаках? "
          f"{'lat' in X_tree_train.columns or 'lon' in X_tree_train.columns}")

    # --- Обучение маршрутизируемого последовательного гибрида ---
    router = RoomsRouterSequential(
        rooms_values=rooms_values,
        rooms_col='rooms',
        params=DEFAULT_PARAMS,
        knn_k=7,
        n_stack_folds=5,
        tree_max_depth=6,
        tree_min_samples_leaf=25,
        random_state=42,
        log_target=True,
    )
    router.fit(X_tree_train, coords_train, y_train, rooms=rooms_train)

    # --- Оценка ---
    router.evaluate(X_tree_train, coords_train, y_train,
                    rooms=rooms_train, name='TRAIN')
    router.evaluate(X_tree_val, coords_val, y_val,
                    rooms=rooms_val, name='VALIDATION')

    return router, preprocessor, splitter


if __name__ == '__main__':
    router, preprocessor, splitter = main()