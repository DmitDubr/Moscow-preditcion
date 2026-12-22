import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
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

try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False


# ============================================================
# FeatureBuilder — новые признаки
# ============================================================
class FeatureBuilder:
    def __init__(self, current_year: int = 2025):
        self.current_year = current_year
        self.created_cols = []

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        cols = set(df.columns)

        if {'floor', 'total_floors'} <= cols:
            tf = df['total_floors'].replace(0, np.nan)
            df['floor_ratio'] = df['floor'] / tf
            df['is_first_floor'] = (df['floor'] == 1).astype(np.int8)
            df['is_last_floor'] = (df['floor'] == df['total_floors']).astype(np.int8)
            self.created_cols += ['floor_ratio', 'is_first_floor', 'is_last_floor']

        if {'area', 'rooms'} <= cols:
            df['area_per_room'] = df['area'] / df['rooms'].replace(0, np.nan)
            self.created_cols.append('area_per_room')

        if 'year_built' in cols:
            df['age'] = self.current_year - df['year_built']
            self.created_cols.append('age')

        if {'area', 'kitchen_area'} <= cols:
            df['kitchen_ratio'] = df['kitchen_area'] / df['area'].replace(0, np.nan)
            self.created_cols.append('kitchen_ratio')

        self.created_cols = list(dict.fromkeys(self.created_cols))
        return df


# ============================================================
# PreprocessorV2 — NaN-флаги, one-hot low-card, OOF TE high-card
# ============================================================
class PreprocessorV2:
    def __init__(self, categorical_cols=None, drop_cols=None,
                 keep_raw_cols=None,
                 high_card_threshold: int = 20, te_smoothing: float = 10.0,
                 n_te_folds: int = 5, random_state: int = 42):
        self.categorical_cols = list(categorical_cols or [])
        self.drop_cols = list(drop_cols or [])
        self.keep_raw_cols = set(keep_raw_cols or [])
        self.high_card_threshold = high_card_threshold
        self.te_smoothing = te_smoothing
        self.n_te_folds = n_te_folds
        self.random_state = random_state

        self.numeric_cols = None
        self.low_card_cols = []
        self.high_card_cols = []
        self.te_maps = {}
        self.te_prior = {}
        self.fill_values = {}
        self.null_flags = []
        self.feature_order = None

    def _fit_te(self, s: pd.Series, y: pd.Series):
        prior = float(y.mean())
        stats = pd.DataFrame({'cat': s.values, 'y': y.values}) \
                  .groupby('cat')['y'].agg(['sum', 'count'])
        te = (stats['sum'] + prior * self.te_smoothing) / \
             (stats['count'] + self.te_smoothing)
        return te.to_dict(), prior

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series):
        X = X_train.drop(columns=self.drop_cols, errors='ignore').copy()

        auto_cat = [c for c in X.columns
                    if not pd.api.types.is_numeric_dtype(X[c])
                    and c not in self.keep_raw_cols]
        self.categorical_cols = list(dict.fromkeys(self.categorical_cols + auto_cat))
        self.numeric_cols = [c for c in X.columns
                             if c not in self.categorical_cols
                             and c not in self.keep_raw_cols]

        for col in self.numeric_cols:
            X[col] = pd.to_numeric(X[col], errors='coerce')
            if X[col].isna().any():
                flag = f'is_null_{col}'
                X[flag] = X[col].isna().astype(np.int8)
                self.null_flags.append(flag)
            med = X[col].median()
            self.fill_values[col] = 0.0 if pd.isna(med) else float(med)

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

        for c in self.keep_raw_cols:
            if c in X.columns:
                X[c] = X[c].fillna('missing').astype(str)

        self.feature_order = list(X.columns)
        return X[self.feature_order]

    def transform(self, X: pd.DataFrame):
        X = X.drop(columns=self.drop_cols, errors='ignore').copy()

        for col in self.numeric_cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors='coerce')
                if f'is_null_{col}' in self.null_flags:
                    X[f'is_null_{col}'] = X[col].isna().astype(np.int8)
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

        for c in self.keep_raw_cols:
            if c in X.columns:
                X[c] = X[c].fillna('missing').astype(str)
            else:
                X[c] = 'missing'

        for c in self.feature_order:
            if c not in X.columns:
                X[c] = 0
        return X[self.feature_order]


# ============================================================
# Оптимизация весов ансамбля (RMSE, w>=0, sum=1)
# ============================================================
def fit_weights_rmse(preds_matrix, y_true):
    n = preds_matrix.shape[1]
    if n == 1:
        return np.array([1.0])
    if not HAS_SCIPY:
        return np.ones(n) / n

    def loss(w):
        return np.sqrt(np.mean((preds_matrix @ w - y_true) ** 2))

    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1}]
    bounds = [(0.0, 1.0)] * n
    w0 = np.ones(n) / n
    try:
        res = minimize(loss, w0, bounds=bounds, constraints=cons,
                       method='SLSQP',
                       options={'maxiter': 300, 'ftol': 1e-9})
        if res.success and np.all(np.isfinite(res.x)):
            w = np.clip(res.x, 0, 1)
            s = w.sum()
            return w / s if s > 1e-12 else w0
    except Exception:
        pass
    return w0


# ============================================================
# Построение базовых моделей (без gb и rf)
# ============================================================
DEFAULT_PARAMS = {
    "xgb": {
        "n_estimators": 900,
        "learning_rate": 0.0611797617339553,
        "max_depth": 7,
        "min_child_weight": 7,
        "subsample": 0.6479101235714347,
        "colsample_bytree": 0.6490532989345373,
        "reg_lambda": 8.191407057943733,
        "reg_alpha": 0.0
    },
    "lgbm": {
        "n_estimators": 1500,
        "learning_rate": 0.018880383019007515,
        "num_leaves": 159,
        "max_depth": -1,
        "min_child_samples": 8,
        "subsample": 0.7063190238560286,
        "colsample_bytree": 0.5212635189831824,
        "reg_lambda": 2.164818008489414
    },
    "cat": {
        "iterations": 1700,
        "learning_rate": 0.025480914257043043,
        "depth": 7,
        "l2_leaf_reg": 2.678247512047476
    },
    "hgb": {
        "max_iter": 1000,
        "learning_rate": 0.09,
        "max_leaf_nodes": 63,
        "min_samples_leaf": 15,
        "l2_regularization": 1.0
    }
}


def build_models(params, random_state=42):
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

    p = params['hgb']
    models['hgb'] = HistGradientBoostingRegressor(
        max_iter=p['max_iter'], learning_rate=p['learning_rate'],
        max_leaf_nodes=p['max_leaf_nodes'],
        min_samples_leaf=p['min_samples_leaf'],
        l2_regularization=p['l2_regularization'],
        random_state=random_state,
    )

    return models


# ============================================================
# StackedEnsemble — OOF-stacking с Ridge-метой
# ============================================================
class StackedEnsemble:
    def __init__(self, params=DEFAULT_PARAMS, n_folds: int = 5,
                 log_target: bool = True, random_state: int = 42,
                 meta_alpha: float = 1.0):
        self.params = params
        self.n_folds = n_folds
        self.log_target = log_target
        self.random_state = random_state
        self.meta_alpha = meta_alpha

        self.base_models = {}
        self.meta = None
        self.model_names = []
        self.feature_names = None
        self.oof_preds = None
        self.weights = None

    def _to(self, y):
        y = np.asarray(y, dtype=float)
        return np.log1p(y) if self.log_target else y

    def _from(self, y):
        y = np.asarray(y, dtype=float)
        return np.expm1(y) if self.log_target else y

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        self.feature_names = list(X.columns)

        y_t = pd.Series(self._to(y), index=y.index, name='y_t')

        kf = KFold(n_splits=self.n_folds, shuffle=True,
                   random_state=self.random_state)
        self.model_names = list(build_models(self.params, self.random_state).keys())

        oof = np.zeros((len(X), len(self.model_names)))

        for fold, (tr, va) in enumerate(kf.split(X)):
            models = build_models(self.params, self.random_state + fold)
            preds = []
            for name in self.model_names:
                m = models[name]
                m.fit(X.iloc[tr], y_t.iloc[tr])
                preds.append(m.predict(X.iloc[va]))
            oof[va] = np.vstack(preds).T

        self.oof_preds = oof

        self.meta = Ridge(alpha=self.meta_alpha, positive=True)
        self.meta.fit(oof, y_t.values)
        self.weights = self.meta.coef_
        self.meta_intercept = self.meta.intercept_

        self.base_models = build_models(self.params, self.random_state)
        for name in self.model_names:
            self.base_models[name].fit(X, y_t.values)

        return self

    def predict(self, X):
        preds = np.vstack([
            self.base_models[name].predict(X) for name in self.model_names
        ]).T
        y_t = self.meta.predict(preds)
        return self._from(y_t)

    def print_weights(self):
        if self.meta is None:
            return
        print("\nВеса базовых моделей (Ridge, positive=True):")
        for name, w in zip(self.model_names, self.meta.coef_):
            print(f"  {name:>6}: {w:.4f}")
        print(f"  intercept: {self.meta.intercept_:.4f}")

    def feature_importance(self, top_n=20):
        imps = []
        for name, m in self.base_models.items():
            if hasattr(m, 'feature_importances_'):
                fi = np.asarray(m.feature_importances_, dtype=float)
                s = fi.sum()
                if s > 0:
                    imps.append(fi / s)
        if not imps:
            return pd.DataFrame(columns=['feature', 'importance'])
        agg = np.mean(np.vstack(imps), axis=0)
        return pd.DataFrame({
            'feature': self.feature_names,
            'importance': agg
        }).sort_values('importance', ascending=False).head(top_n)


# ============================================================
# CategoricalRouterEnsemble — маршрутизация по комбинации категорий
# с иерархическим fallback и порогом минимального размера группы
# ============================================================
class CategoricalRouterEnsemble:
    """
    Обучает отдельный StackedEnsemble для каждой комбинации значений
    ключевых категориальных признаков (по умолчанию rooms, repair, hm_code).

    Иерархия маршрутизации (от частной к общей):
      уровень 0: (rooms, repair, hm_code)
      уровень 1: (rooms, repair)
      уровень 2: (rooms,)
      уровень 3: глобальная модель
    """

    def __init__(self, params=DEFAULT_PARAMS,
                 key_cols=('rooms', 'repair', 'hm_code'),
                 n_folds: int = 5, log_target: bool = True,
                 random_state: int = 42, meta_alpha: float = 1.0,
                 min_group_size: int = 500, verbose: bool = True):
        self.params = params
        self.key_cols = tuple(key_cols)
        self.n_folds = n_folds
        self.log_target = log_target
        self.random_state = random_state
        self.meta_alpha = meta_alpha
        self.min_group_size = min_group_size
        self.verbose = verbose

        self.levels = []
        self.models = {}
        self.global_model = None
        self.key_cols_present = None

    def _log(self, *a):
        if self.verbose:
            print(*a)

    def _make_key(self, df: pd.DataFrame, cols):
        parts = []
        for c in cols:
            s = df[c].fillna('missing').astype(str)
            parts.append(s)
        if len(parts) == 1:
            return parts[0].values
        key = parts[0]
        for p in parts[1:]:
            key = key + '|' + p
        return key.values

    def _fit_one(self, X, y, tag, drop_cols=None):
        self._log(f"\n{'='*80}")
        self._log(f"ОБУЧЕНИЕ МОДЕЛИ: {tag}  (n={len(X)})")
        self._log(f"{'='*80}")
        if drop_cols:
            self._log(f"  исключаем константные ключевые колонки: {list(drop_cols)}")
        ens = StackedEnsemble(
            params=self.params,
            n_folds=self.n_folds,
            log_target=self.log_target,
            random_state=self.random_state,
            meta_alpha=self.meta_alpha,
        )
        ens.fit(X.drop(columns=list(drop_cols or []), errors='ignore'), y)
        return ens

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        missing = [c for c in self.key_cols if c not in X.columns]
        if missing:
            raise ValueError(f"Признаки {missing} отсутствуют в X — "
                             "маршрутизация невозможна.")
        self.key_cols_present = list(self.key_cols)

        k = len(self.key_cols_present)
        self.levels = [tuple(self.key_cols_present[:k - i]) for i in range(k)]

        self._log(f"\n[GLOBAL] n={len(X)}")
        self.global_model = StackedEnsemble(
            params=self.params, n_folds=self.n_folds,
            log_target=self.log_target, random_state=self.random_state,
            meta_alpha=self.meta_alpha,
        )
        self.global_model.fit(X, y)

        self.models = {}
        for level_idx, cols in enumerate(self.levels):
            self._log(f"\n{'#'*80}")
            self._log(f"УРОВЕНЬ {level_idx}: ключ {cols} "
                      f"(min_group_size={self.min_group_size})")
            self._log(f"{'#'*80}")

            keys = self._make_key(X, cols)
            for key_val in pd.unique(keys):
                mask = keys == key_val
                n = int(mask.sum())
                if n < self.min_group_size:
                    self._log(f"  [SKIP] {cols}={key_val}: n={n} "
                              f"< {self.min_group_size} — fallback ниже")
                    continue
                self.models[(level_idx, key_val)] = self._fit_one(
                    X.loc[mask].reset_index(drop=True),
                    y.loc[mask].reset_index(drop=True),
                    f"{cols}={key_val}",
                    drop_cols=cols,
                )
        return self

    def _predict_level(self, X, cols, level_idx):
        keys = self._make_key(X, cols)
        pred = np.full(len(X), np.nan, dtype=float)
        resolved = np.zeros(len(X), dtype=bool)
        for key_val in pd.unique(keys):
            mask = keys == key_val
            ens = self.models.get((level_idx, key_val))
            if ens is None:
                continue
            X_sub = X.loc[mask].drop(columns=list(cols), errors='ignore') \
                        .reset_index(drop=True)
            pred[mask] = ens.predict(X_sub)
            resolved[mask] = True
        return pred, resolved

    def predict(self, X):
        X = X.reset_index(drop=True)
        pred = np.full(len(X), np.nan, dtype=float)
        todo = np.ones(len(X), dtype=bool)

        for level_idx, cols in enumerate(self.levels):
            if not todo.any():
                break
            idx = np.where(todo)[0]
            X_sub = X.iloc[idx].reset_index(drop=True)
            p_sub, resolved_sub = self._predict_level(X_sub, cols, level_idx)
            ok_idx = idx[resolved_sub]
            pred[ok_idx] = p_sub[resolved_sub]
            todo[ok_idx] = False

        if todo.any():
            idx = np.where(todo)[0]
            pred[idx] = self.global_model.predict(
                X.iloc[idx].reset_index(drop=True)
            )
        return pred

    def print_weights(self):
        for (lvl, key), ens in self.models.items():
            print(f"\n--- Уровень {lvl} ({self.levels[lvl]}), key={key} ---")
            ens.print_weights()

    def feature_importance(self, top_n=20):
        imps = []
        for ens in self.models.values():
            df_fi = ens.feature_importance(top_n=1000)
            if not df_fi.empty:
                imps.append(df_fi.set_index('feature')['importance'])
        if not imps:
            return pd.DataFrame(columns=['feature', 'importance'])
        agg = pd.concat(imps, axis=1).fillna(0).mean(axis=1)
        return (agg.sort_values(ascending=False).head(top_n)
                   .reset_index().rename(columns={0: 'importance'}))


# ============================================================
# main: train_new.csv -> обучение -> test.csv -> result.csv
# ============================================================
def main(train_path='train_new.csv', test_path='test.csv',
         result_path='result.csv', use_optuna=False, optuna_trials=30):
    # ---------- 1. TRAIN ----------
    train_df = pd.read_csv(train_path)
    print(f"Train: {train_df.shape}")

    fb = FeatureBuilder()
    train_df = fb.transform(train_df)
    print(f"После feature engineering: {train_df.shape}")

    # hm -> hm_code для маршрутизации
    hm_categories = sorted(train_df['hm'].fillna('missing').astype(str).unique())
    hm_map = {v: i for i, v in enumerate(hm_categories)}
    train_df['hm_code'] = train_df['hm'].fillna('missing').astype(str).map(hm_map).astype(int)
    print(f"hm_code: {len(hm_categories)} категорий")

    # оставляем 1- и 2-комнатные
    rooms_values = (1, 2)
    before = len(train_df)
    train_df = train_df[train_df['rooms'].isin(rooms_values)].reset_index(drop=True)
    print(f"Фильтр по rooms in {rooms_values}: {before} -> {len(train_df)}")

    # клиппинг таргета
    lo, hi = train_df['price'].quantile([0.005, 0.995])
    y_train = train_df['price'].clip(lo, hi)
    print(f"Клиппинг таргета: [{lo:,.0f}; {hi:,.0f}] "
          f"(обрезано {(train_df['price'] != y_train).sum()} значений)")

    X_train_raw = train_df.drop(columns=['price'])

    # ---------- 2. ПРЕПРОЦЕССИНГ (fit на train) ----------
    drop_cols = ['id']
    categorical_cols = ['hm']
    preprocessor = PreprocessorV2(
        categorical_cols=categorical_cols,
        drop_cols=drop_cols,
        high_card_threshold=28,
        te_smoothing=15.0,
        n_te_folds=6,
        random_state=42,
    )
    X_train = preprocessor.fit_transform(X_train_raw, y_train)
    print(f"После препроцессинга: train={X_train.shape}")

    for c in ('rooms', 'repair', 'hm_code'):
        assert c in X_train.columns, f"{c} отсутствует в X_train"

    # ---------- 3. ОБУЧЕНИЕ ----------
    params = DEFAULT_PARAMS
    if use_optuna:
        print("[INFO] Optuna-тюнинг пропущен (нет валидации в этом сценарии).")
        params = DEFAULT_PARAMS

    router = CategoricalRouterEnsemble(
        params=params,
        key_cols=('rooms', 'repair', 'hm_code'),
        n_folds=5,
        log_target=True,
        random_state=42,
        meta_alpha=1.0,
        min_group_size=500,
        verbose=True,
    )
    router.fit(X_train, y_train)
    router.print_weights()

    # ---------- 4. TEST ----------
    test_df = pd.read_csv(test_path)
    print(f"\nTest: {test_df.shape}")

    # сохраняем id в исходном порядке
    if 'id' in test_df.columns:
        test_ids = test_df['id'].values
    else:
        test_ids = np.arange(1, len(test_df) + 1)

    # feature engineering (тот же)
    test_df = fb.transform(test_df)
    # hm_code по той же карте; неизвестные -> -1
    test_df['hm_code'] = (
        test_df['hm'].fillna('missing').astype(str)
        .map(hm_map).fillna(-1).astype(int)
    )

    # фильтр по rooms: если в тесте есть другие комнаты — они не должны
    # ронять пайплайн; просто оставляем все строки, маршрутизатор
    # отправит их в fallback (rooms-уровень) или в глобальную модель.
    # Но модель обучалась только на rooms in (1,2), поэтому строки с
    # другими rooms уйдут в глобальную модель (она видела только 1/2).
    # Для чистоты — оставляем только 1/2, остальным ставим NaN и потом
    # заполняем глобальной моделью (см. ниже).
    test_df = test_df.reset_index(drop=True)

    X_test_raw = test_df.drop(columns=['price'], errors='ignore')

    X_test = preprocessor.transform(X_test_raw)
    print(f"После препроцессинга: test={X_test.shape}")

    # гарантируем наличие ключевых колонок
    for c in ('rooms', 'repair', 'hm_code'):
        if c not in X_test.columns:
            X_test[c] = -1

    # ---------- 5. ПРЕДСКАЗАНИЕ ----------
    pred = router.predict(X_test)
    pred = np.asarray(pred, dtype=float)

    # ---------- 6. RESULT.CSV ----------
    result = pd.DataFrame({
        'id': test_ids,
        'price': pred,
    })
    # порядок — как в test.csv (мы не сортировали)
    result.to_csv(result_path, index=False)
    print(f"\nСохранено: {result_path} ({len(result)} строк)")
    print(result.head(10).to_string(index=False))

    return router, preprocessor, result


if __name__ == '__main__':
    router, preprocessor, result = main(
        train_path='train_new.csv',
        test_path='test.csv',
        result_path='result.csv',
        use_optuna=False,
        optuna_trials=30,
    )