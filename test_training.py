import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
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

    def get_X_y(self):
        if self.train_df is None:
            self.split()
        X_train = self.train_df.drop(columns=[self.target])
        y_train = self.train_df[self.target]
        X_val = self.val_df.drop(columns=[self.target])
        y_val = self.val_df[self.target]
        return X_train, y_train, X_val, y_val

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

        # авто-категории, но НЕ трогаем keep_raw_cols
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

        # keep_raw_cols приводим к строке, чтобы не было NaN-сюрпризов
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

    def evaluate(self, X, y, name='set'):
        pred = self.predict(X)
        mae = mean_absolute_error(y, pred)
        rmse = np.sqrt(mean_squared_error(y, pred))
        r2 = r2_score(y, pred)
        mape = np.mean(np.abs((y - pred) / np.asarray(y))) * 100
        print(f"\n[{name}] MAE={mae:,.0f} | RMSE={rmse:,.0f} | R2={r2:.4f} | MAPE={mape:.2f}%")
        return {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape}

    def error_report(self, X, y, name='VALIDATION', by_col=None,
                     segment_cols=None, top_n_bad=10):
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        print("\n" + "=" * 80)
        print(f"ДЕТАЛЬНАЯ ОЦЕНКА ОШИБКИ — {name}")
        print("=" * 80)

        print("\n--- Распределение абсолютной ошибки (руб.) ---")
        q = np.quantile(abs_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {q[0]:,.0f}")
        print(f"75%:       {q[1]:,.0f}")
        print(f"90%:       {q[2]:,.0f}")
        print(f"95%:       {q[3]:,.0f}")
        print(f"99%:       {q[4]:,.0f}")
        print(f"Максимум:  {abs_err.max():,.0f}")

        print("\n--- Распределение относительной ошибки (%) ---")
        qr = np.quantile(rel_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {qr[0]:.2f}%")
        print(f"75%:       {qr[1]:.2f}%")
        print(f"90%:       {qr[2]:.2f}%")
        print(f"95%:       {qr[3]:.2f}%")
        print(f"99%:       {qr[4]:.2f}%")

        print("\n--- Ошибки по сегментам цены ---")
        seg = pd.DataFrame({'y_true': y_arr, 'y_pred': pred,
                            'abs_err': abs_err, 'rel_err': rel_err})
        try:
            seg['price_bin'] = pd.cut(seg['y_true'],
                                      bins=[0, 8e6, 13e6, np.inf],
                                      labels=['<8 млн', '8–13 млн', '>13 млн'])
            seg_table = seg.groupby('price_bin', observed=True).agg(
                count=('abs_err', 'size'),
                mae=('abs_err', 'mean'),
                median_abs_err=('abs_err', 'median'),
                mape=('rel_err', 'mean'),
                p90_abs_err=('abs_err', lambda s: np.quantile(s, 0.9)),
            ).round(0)
            print(seg_table.to_string())
        except Exception:
            print("Не удалось построить сегменты по цене.")

        if segment_cols:
            for col in segment_cols:
                if col in X.columns:
                    print(f"\n--- Ошибки по признаку '{col}' ---")
                    tmp = pd.DataFrame({col: X[col].values, 'abs_err': abs_err,
                                        'rel_err': rel_err})
                    t = tmp.groupby(col).agg(
                        count=('abs_err', 'size'),
                        mae=('abs_err', 'mean'),
                        mape=('rel_err', 'mean')
                    ).sort_values('mae', ascending=False).head(10).round(0)
                    print(t.to_string())

        print(f"\n--- Топ-{top_n_bad} худших предсказаний (по абсолютной ошибке) ---")
        bad = pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred.round(0),
            'abs_err': abs_err.round(0), 'rel_err': rel_err.round(2)
        }).sort_values('abs_err', ascending=False).head(top_n_bad)
        print(bad.to_string(index=False))

        print("\n--- Смещение модели ---")
        print(f"Средняя ошибка (pred - true): {err.mean():,.0f} руб.")
        print(f"Медиана ошибки:               {np.median(err):,.0f} руб.")
        print(f"Доля заниженных предсказаний: {(err < 0).mean()*100:.1f}%")
        print(f"Доля завышенных предсказаний: {(err > 0).mean()*100:.1f}%")

        return pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred,
            'abs_err': abs_err, 'rel_err': rel_err, 'bias': err
        })

    def plot_errors(self, X, y, name='VALIDATION'):
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].hist(rel_err, bins=50, color='steelblue', edgecolor='black')
        axes[0, 0].axvline(np.median(rel_err), color='red', ls='--',
                           label=f'медиана={np.median(rel_err):.1f}%')
        axes[0, 0].axvline(10, color='orange', ls=':', label='10%')
        axes[0, 0].set_xlabel('Относительная ошибка, %')
        axes[0, 0].set_ylabel('Частота')
        axes[0, 0].set_title(f'{name}: распределение относительной ошибки')
        axes[0, 0].legend()

        axes[0, 1].scatter(y_arr, abs_err, alpha=0.3, s=15)
        axes[0, 1].set_xlabel('Реальная цена')
        axes[0, 1].set_ylabel('Абсолютная ошибка')
        axes[0, 1].set_title(f'{name}: ошибка vs цена')

        axes[1, 0].scatter(pred, err, alpha=0.3, s=15)
        axes[1, 0].axhline(0, color='red', ls='--')
        axes[1, 0].set_xlabel('Предсказание')
        axes[1, 0].set_ylabel('Ошибка (pred - true)')
        axes[1, 0].set_title(f'{name}: смещение')

        axes[1, 1].scatter(y_arr, pred, alpha=0.3, s=15)
        lims = [min(y_arr.min(), pred.min()), max(y_arr.max(), pred.max())]
        axes[1, 1].plot(lims, lims, 'r--', label='идеал')
        axes[1, 1].set_xlabel('Реальная цена')
        axes[1, 1].set_ylabel('Предсказание')
        axes[1, 1].set_title(f'{name}: предсказание vs реальность')
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig(f'errors_{name.lower()}.png', dpi=120)
        plt.show()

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

    def print_weights(self):
        if self.meta is None:
            print("Мета-модель ещё не обучена.")
            return
        print("\nВеса базовых моделей (Ridge, positive=True):")
        for name, w in zip(self.model_names, self.meta.coef_):
            print(f"  {name:>6}: {w:.4f}")
        print(f"  intercept: {self.meta.intercept_:.4f}")


# ============================================================
# RoomsRouterEnsemble — маршрутизация по количеству комнат
# ============================================================
class RoomsRouterEnsemble:
    """
    Обучает отдельный StackedEnsemble для каждой группы комнат.
    В predict/evaluate/error_report/plot_errors каждая строка
    направляется в модель, соответствующую значению признака 'rooms'.
    """

    def __init__(self, params=DEFAULT_PARAMS, rooms_values=(1, 2),
                 n_folds: int = 5, log_target: bool = True,
                 random_state: int = 42, meta_alpha: float = 1.0,
                 rooms_col: str = 'rooms'):
        self.params = params
        self.rooms_values = tuple(rooms_values)
        self.n_folds = n_folds
        self.log_target = log_target
        self.random_state = random_state
        self.meta_alpha = meta_alpha
        self.rooms_col = rooms_col

        self.models = {}          # rooms_value -> StackedEnsemble
        self.fallback_rooms = None  # на случай непредвиденного значения

    def _fit_one(self, X, y, rooms_value):
        print(f"\n{'='*80}")
        print(f"ОБУЧЕНИЕ МОДЕЛИ ДЛЯ rooms == {rooms_value}  (n={len(X)})")
        print(f"{'='*80}")
        ens = StackedEnsemble(
            params=self.params,
            n_folds=self.n_folds,
            log_target=self.log_target,
            random_state=self.random_state,
            meta_alpha=self.meta_alpha,
        )
        ens.fit(X, y)
        ens.print_weights()
        return ens

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)

        if self.rooms_col not in X.columns:
            raise ValueError(
                f"Признак '{self.rooms_col}' отсутствует в X — "
                "маршрутизация по комнатам невозможна."
            )

        rooms = X[self.rooms_col].values
        self.models = {}

        for rv in self.rooms_values:
            mask = rooms == rv
            n = int(mask.sum())
            if n == 0:
                print(f"[WARN] Нет строк с rooms == {rv}, модель не обучена.")
                continue
            self.models[rv] = self._fit_one(
                X.loc[mask].reset_index(drop=True),
                y.loc[mask].reset_index(drop=True),
                rv,
            )

        if not self.models:
            raise RuntimeError("Ни одна модель по комнатам не обучена.")

        # fallback — модель с наибольшим объёмом данных
        self.fallback_rooms = max(
            self.models.keys(),
            key=lambda rv: len(self.models[rv].feature_names or [])
        ) if False else list(self.models.keys())[0]
        return self

    def _route(self, X):
        """Возвращает массив предсказаний, маршрутизируя по rooms."""
        X = X.reset_index(drop=True)
        if self.rooms_col not in X.columns:
            raise ValueError(
                f"Признак '{self.rooms_col}' отсутствует в X — "
                "маршрутизация по комнатам невозможна."
            )
        rooms = X[self.rooms_col].values
        pred = np.full(len(X), np.nan, dtype=float)

        for rv, ens in self.models.items():
            mask = rooms == rv
            if mask.any():
                pred[mask] = ens.predict(X.loc[mask].reset_index(drop=True))

        # Если встретились комнаты, для которых модели нет — используем fallback
        unknown = np.isnan(pred)
        if unknown.any():
            print(f"[WARN] {unknown.sum()} строк с неизвестным rooms — "
                  f"используется fallback (rooms={self.fallback_rooms}).")
            pred[unknown] = self.models[self.fallback_rooms].predict(
                X.loc[unknown].reset_index(drop=True)
            )
        return pred

    def predict(self, X):
        return self._route(X)

    def evaluate(self, X, y, name='set'):
        y_arr = np.asarray(y, dtype=float)
        pred = self.predict(X)

        mae = mean_absolute_error(y_arr, pred)
        rmse = np.sqrt(mean_squared_error(y_arr, pred))
        r2 = r2_score(y_arr, pred)
        mape = np.mean(np.abs((y_arr - pred) / np.abs(y_arr))) * 100
        print(f"\n[{name}] MAE={mae:,.0f} | RMSE={rmse:,.0f} | R2={r2:.4f} | MAPE={mape:.2f}%")

        # Дополнительно — метрики по каждой группе комнат
        rooms = X[self.rooms_col].values
        for rv in self.rooms_values:
            mask = rooms == rv
            if not mask.any():
                continue
            p = pred[mask]
            yy = y_arr[mask]
            print(f"  rooms=={rv}: n={mask.sum()} | "
                  f"MAE={mean_absolute_error(yy, p):,.0f} | "
                  f"RMSE={np.sqrt(mean_squared_error(yy, p)):,.0f} | "
                  f"R2={r2_score(yy, p):.4f} | "
                  f"MAPE={np.mean(np.abs((yy - p) / np.abs(yy))) * 100:.2f}%")

        return {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape}

    def error_report(self, X, y, name='VALIDATION', by_col=None,
                     segment_cols=None, top_n_bad=10):
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        print("\n" + "=" * 80)
        print(f"ДЕТАЛЬНАЯ ОЦЕНКА ОШИБКИ — {name} (маршрутизация по rooms)")
        print("=" * 80)

        print("\n--- Распределение абсолютной ошибки (руб.) ---")
        q = np.quantile(abs_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {q[0]:,.0f}")
        print(f"75%:       {q[1]:,.0f}")
        print(f"90%:       {q[2]:,.0f}")
        print(f"95%:       {q[3]:,.0f}")
        print(f"99%:       {q[4]:,.0f}")
        print(f"Максимум:  {abs_err.max():,.0f}")

        print("\n--- Распределение относительной ошибки (%) ---")
        qr = np.quantile(rel_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {qr[0]:.2f}%")
        print(f"75%:       {qr[1]:.2f}%")
        print(f"90%:       {qr[2]:.2f}%")
        print(f"95%:       {qr[3]:.2f}%")
        print(f"99%:       {qr[4]:.2f}%")

        print("\n--- Ошибки по сегментам цены ---")
        seg = pd.DataFrame({'y_true': y_arr, 'y_pred': pred,
                            'abs_err': abs_err, 'rel_err': rel_err})
        try:
            seg['price_bin'] = pd.cut(seg['y_true'],
                                      bins=[0, 8e6, 13e6, np.inf],
                                      labels=['<8 млн', '8–13 млн', '>13 млн'])
            seg_table = seg.groupby('price_bin', observed=True).agg(
                count=('abs_err', 'size'),
                mae=('abs_err', 'mean'),
                median_abs_err=('abs_err', 'median'),
                mape=('rel_err', 'mean'),
                p90_abs_err=('abs_err', lambda s: np.quantile(s, 0.9)),
            ).round(0)
            print(seg_table.to_string())
        except Exception:
            print("Не удалось построить сегменты по цене.")

        # Разбивка по rooms
        print("\n--- Ошибки по количеству комнат ---")
        tmp = pd.DataFrame({
            'rooms': X[self.rooms_col].values,
            'abs_err': abs_err, 'rel_err': rel_err
        })
        t = tmp.groupby('rooms').agg(
            count=('abs_err', 'size'),
            mae=('abs_err', 'mean'),
            mape=('rel_err', 'mean')
        ).round(0)
        print(t.to_string())

        if segment_cols:
            for col in segment_cols:
                if col in X.columns:
                    print(f"\n--- Ошибки по признаку '{col}' ---")
                    tmp = pd.DataFrame({col: X[col].values, 'abs_err': abs_err,
                                        'rel_err': rel_err})
                    t = tmp.groupby(col).agg(
                        count=('abs_err', 'size'),
                        mae=('abs_err', 'mean'),
                        mape=('rel_err', 'mean')
                    ).sort_values('mae', ascending=False).head(10).round(0)
                    print(t.to_string())

        print(f"\n--- Топ-{top_n_bad} худших предсказаний (по абсолютной ошибке) ---")
        bad = pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred.round(0),
            'abs_err': abs_err.round(0), 'rel_err': rel_err.round(2),
            'rooms': X[self.rooms_col].values
        }).sort_values('abs_err', ascending=False).head(top_n_bad)
        print(bad.to_string(index=False))

        print("\n--- Смещение модели ---")
        print(f"Средняя ошибка (pred - true): {err.mean():,.0f} руб.")
        print(f"Медиана ошибки:               {np.median(err):,.0f} руб.")
        print(f"Доля заниженных предсказаний: {(err < 0).mean()*100:.1f}%")
        print(f"Доля завышенных предсказаний: {(err > 0).mean()*100:.1f}%")

        return pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred,
            'abs_err': abs_err, 'rel_err': rel_err,
            'bias': err, 'rooms': X[self.rooms_col].values
        })

    def plot_errors(self, X, y, name='VALIDATION'):
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].hist(rel_err, bins=50, color='steelblue', edgecolor='black')
        axes[0, 0].axvline(np.median(rel_err), color='red', ls='--',
                           label=f'медиана={np.median(rel_err):.1f}%')
        axes[0, 0].axvline(10, color='orange', ls=':', label='10%')
        axes[0, 0].set_xlabel('Относительная ошибка, %')
        axes[0, 0].set_ylabel('Частота')
        axes[0, 0].set_title(f'{name}: распределение относительной ошибки')
        axes[0, 0].legend()

        axes[0, 1].scatter(y_arr, abs_err, alpha=0.3, s=15)
        axes[0, 1].set_xlabel('Реальная цена')
        axes[0, 1].set_ylabel('Абсолютная ошибка')
        axes[0, 1].set_title(f'{name}: ошибка vs цена')

        axes[1, 0].scatter(pred, err, alpha=0.3, s=15)
        axes[1, 0].axhline(0, color='red', ls='--')
        axes[1, 0].set_xlabel('Предсказание')
        axes[1, 0].set_ylabel('Ошибка (pred - true)')
        axes[1, 0].set_title(f'{name}: смещение')

        axes[1, 1].scatter(y_arr, pred, alpha=0.3, s=15)
        lims = [min(y_arr.min(), pred.min()), max(y_arr.max(), pred.max())]
        axes[1, 1].plot(lims, lims, 'r--', label='идеал')
        axes[1, 1].set_xlabel('Реальная цена')
        axes[1, 1].set_ylabel('Предсказание')
        axes[1, 1].set_title(f'{name}: предсказание vs реальность')
        axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig(f'errors_{name.lower()}.png', dpi=120)
        plt.show()

    def feature_importance(self, top_n=20):
        """Усреднённая важность по всем моделям (по группам комнат)."""
        imps = []
        for rv, ens in self.models.items():
            df_fi = ens.feature_importance(top_n=1000)
            if not df_fi.empty:
                imps.append(df_fi.set_index('feature')['importance'])
        if not imps:
            return pd.DataFrame(columns=['feature', 'importance'])
        agg = pd.concat(imps, axis=1).fillna(0).mean(axis=1)
        return (agg.sort_values(ascending=False)
                   .head(top_n)
                   .reset_index()
                   .rename(columns={0: 'importance'}))

    def print_weights(self):
        for rv, ens in self.models.items():
            print(f"\n--- Веса для rooms == {rv} ---")
            ens.print_weights()


# ============================================================
# Optuna-тюнинг (только xgb / lgbm / cat)
# ============================================================
def tune_with_optuna(X_tr, y_tr, X_va, y_va, n_trials=30,
                     tune_models=('xgb', 'lgbm', 'cat'),
                     rooms_values=(1, 2)):
    if not HAS_OPTUNA:
        print("Optuna не установлена — пропускаем тюнинг.")
        return DEFAULT_PARAMS

    def objective(trial):
        params = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}

        if 'xgb' in tune_models and HAS_XGB:
            params['xgb'].update({
                'n_estimators': trial.suggest_int('xgb_n', 400, 1500, step=100),
                'learning_rate': trial.suggest_float('xgb_lr', 0.01, 0.1, log=True),
                'max_depth': trial.suggest_int('xgb_depth', 3, 9),
                'min_child_weight': trial.suggest_int('xgb_mcw', 1, 10),
                'subsample': trial.suggest_float('xgb_sub', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('xgb_col', 0.5, 1.0),
                'reg_lambda': trial.suggest_float('xgb_l2', 0.1, 10, log=True),
            })
        if 'lgbm' in tune_models and HAS_LGBM:
            params['lgbm'].update({
                'n_estimators': trial.suggest_int('lgb_n', 400, 1500, step=100),
                'learning_rate': trial.suggest_float('lgb_lr', 0.01, 0.1, log=True),
                'num_leaves': trial.suggest_int('lgb_leaves', 31, 255),
                'min_child_samples': trial.suggest_int('lgb_mcs', 5, 50),
                'subsample': trial.suggest_float('lgb_sub', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('lgb_col', 0.5, 1.0),
                'reg_lambda': trial.suggest_float('lgb_l2', 0.1, 10, log=True),
            })
        if 'cat' in tune_models and HAS_CAT:
            params['cat'].update({
                'iterations': trial.suggest_int('cat_n', 500, 2000, step=100),
                'learning_rate': trial.suggest_float('cat_lr', 0.01, 0.1, log=True),
                'depth': trial.suggest_int('cat_depth', 4, 10),
                'l2_leaf_reg': trial.suggest_float('cat_l2', 1, 10, log=True),
            })

        router = RoomsRouterEnsemble(
            params=params, rooms_values=rooms_values,
            n_folds=5, log_target=True, random_state=42
        )
        router.fit(X_tr, y_tr)
        pred = router.predict(X_va)
        return np.sqrt(mean_squared_error(y_va, pred))

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print("\n" + "=" * 70)
    print("OPTUNA: ЛУЧШИЕ ГИПЕРПАРАМЕТРЫ")
    print("=" * 70)
    print(f"Лучший RMSE: {study.best_value:,.0f}")
    print(f"Лучший trial: #{study.best_trial.number}")
    print("\nЛучшие параметры:")
    for k, v in study.best_params.items():
        if isinstance(v, float):
            print(f"  {k:>20}: {v:.6g}")
        else:
            print(f"  {k:>20}: {v}")

    print("\n--- Топ-10 trials ---")
    trials_df = study.trials_dataframe(
        attrs=('number', 'value', 'params', 'state')
    )
    trials_df = trials_df.sort_values('value').head(10)
    print(trials_df.to_string(index=False))

    try:
        if len(study.trials) >= 10:
            importance = optuna.importance.get_param_importances(study)
            print("\n--- Важность гиперпараметров ---")
            for k, v in sorted(importance.items(), key=lambda x: -x[1]):
                print(f"  {k:>20}: {v:.4f}")
    except Exception:
        pass

    print("=" * 70 + "\n")

    best = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
    p = study.best_params
    if 'xgb' in tune_models and HAS_XGB:
        best['xgb'].update({
            'n_estimators': p['xgb_n'], 'learning_rate': p['xgb_lr'],
            'max_depth': p['xgb_depth'], 'min_child_weight': p['xgb_mcw'],
            'subsample': p['xgb_sub'], 'colsample_bytree': p['xgb_col'],
            'reg_lambda': p['xgb_l2'],
        })
    if 'lgbm' in tune_models and HAS_LGBM:
        best['lgbm'].update({
            'n_estimators': p['lgb_n'], 'learning_rate': p['lgb_lr'],
            'num_leaves': p['lgb_leaves'], 'min_child_samples': p['lgb_mcs'],
            'subsample': p['lgb_sub'], 'colsample_bytree': p['lgb_col'],
            'reg_lambda': p['lgb_l2'],
        })
    if 'cat' in tune_models and HAS_CAT:
        best['cat'].update({
            'iterations': p['cat_n'], 'learning_rate': p['cat_lr'],
            'depth': p['cat_depth'], 'l2_leaf_reg': p['cat_l2'],
        })

    try:
        import json
        with open('best_params.json', 'w') as f:
            json.dump(best, f, indent=2)
        print("Лучшие параметры сохранены в best_params.json")
    except Exception as e:
        print(f"Не удалось сохранить best_params.json: {e}")

    return best


# ============================================================
# CategoricalRouterEnsemble — маршрутизация по комбинации категорий
# с иерархическим fallback и порогом минимального размера группы
# ============================================================
class CategoricalRouterEnsemble:
    """
    Обучает отдельный StackedEnsemble для каждой комбинации значений
    ключевых категориальных признаков (по умолчанию rooms, repair, hm_code).

    Иерархия маршрутизации (от частной к общей):
      уровень 0: (rooms, repair, hm_code)   — полная комбинация
      уровень 1: (rooms, repair)
      уровень 2: (rooms,)
      уровень 3: глобальная модель (все данные)

    Важно: для модели уровня L ключевые колонки этого уровня
    константны внутри группы и исключаются из X (не несут информации).
    Колонки более высоких уровней (например, hm_code на уровне
    (rooms, repair)) остаются в X и варьируются — они используются.
    """

    def __init__(self, params=DEFAULT_PARAMS, key_cols=('rooms', 'repair', 'hm_code'),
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

        self.levels = []              # список tuple-ключей от полной комбинации к (rooms,)
        self.models = {}              # (level_idx, key_val) -> StackedEnsemble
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

        # уровни: от полной комбинации к (rooms,)
        k = len(self.key_cols_present)
        self.levels = [tuple(self.key_cols_present[:k - i]) for i in range(k)]

        # глобальная модель — все ключевые колонки остаются (они варьируются)
        self._log(f"\n[GLOBAL] n={len(X)}")
        self.global_model = StackedEnsemble(
            params=self.params, n_folds=self.n_folds,
            log_target=self.log_target, random_state=self.random_state,
            meta_alpha=self.meta_alpha,
        )
        self.global_model.fit(X, y)

        # модели по уровням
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
                    drop_cols=cols,      # <-- ключевые колонки этого уровня константны
                )
        return self

    def _predict_level(self, X, cols, level_idx):
        """
        Возвращает (pred, resolved_mask).
        Для моделей этого уровня ключевые колонки cols выкидываются из X
        (как и при обучении).
        """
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

    def evaluate(self, X, y, name='set'):
        y_arr = np.asarray(y, dtype=float)
        pred = self.predict(X)
        mae = mean_absolute_error(y_arr, pred)
        rmse = np.sqrt(mean_squared_error(y_arr, pred))
        r2 = r2_score(y_arr, pred)
        mape = np.mean(np.abs((y_arr - pred) / np.abs(y_arr))) * 100
        print(f"\n[{name}] MAE={mae:,.0f} | RMSE={rmse:,.0f} | "
              f"R2={r2:.4f} | MAPE={mape:.2f}%")

        # по ключевым признакам
        for c in self.key_cols_present:
            if c not in X.columns:
                continue
            print(f"  --- по '{c}' ---")
            for v in pd.unique(X[c].values):
                m = X[c].values == v
                if m.sum() < 2:
                    continue
                p = pred[m]; yy = y_arr[m]
                print(f"    {c}={v}: n={m.sum()} | "
                      f"MAE={mean_absolute_error(yy, p):,.0f} | "
                      f"RMSE={np.sqrt(mean_squared_error(yy, p)):,.0f} | "
                      f"MAPE={np.mean(np.abs((yy - p) / np.abs(yy))) * 100:.2f}%")
        return {'mae': mae, 'rmse': rmse, 'r2': r2, 'mape': mape}

    def error_report(self, X, y, name='VALIDATION',
                     segment_cols=None, top_n_bad=10):
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        print("\n" + "=" * 80)
        print(f"ДЕТАЛЬНАЯ ОЦЕНКА ОШИБКИ — {name} "
              f"(маршрутизация по {self.key_cols_present})")
        print("=" * 80)

        print("\n--- Распределение абсолютной ошибки (руб.) ---")
        q = np.quantile(abs_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {q[0]:,.0f}")
        print(f"75%:       {q[1]:,.0f}")
        print(f"90%:       {q[2]:,.0f}")
        print(f"95%:       {q[3]:,.0f}")
        print(f"99%:       {q[4]:,.0f}")
        print(f"Максимум:  {abs_err.max():,.0f}")

        print("\n--- Распределение относительной ошибки (%) ---")
        qr = np.quantile(rel_err, [0.5, 0.75, 0.9, 0.95, 0.99])
        print(f"Медиана:   {qr[0]:.2f}%")
        print(f"75%:       {qr[1]:.2f}%")
        print(f"90%:       {qr[2]:.2f}%")
        print(f"95%:       {qr[3]:.2f}%")
        print(f"99%:       {qr[4]:.2f}%")

        # разбивка по ключевым признакам
        for c in self.key_cols_present:
            if c not in X.columns:
                continue
            print(f"\n--- Ошибки по '{c}' ---")
            tmp = pd.DataFrame({c: X[c].values, 'abs_err': abs_err,
                                'rel_err': rel_err})
            t = tmp.groupby(c, dropna=False).agg(
                count=('abs_err', 'size'),
                mae=('abs_err', 'mean'),
                mape=('rel_err', 'mean')
            ).sort_values('mae', ascending=False).round(0)
            print(t.to_string())

        # по полной комбинации ключей
        if len(self.key_cols_present) > 1:
            print(f"\n--- Ошибки по полной комбинации {self.key_cols_present} ---")
            combo = self._make_key(X, self.key_cols_present)
            tmp = pd.DataFrame({'combo': combo, 'abs_err': abs_err,
                                'rel_err': rel_err})
            t = tmp.groupby('combo').agg(
                count=('abs_err', 'size'),
                mae=('abs_err', 'mean'),
                mape=('rel_err', 'mean')
            ).sort_values('mae', ascending=False).round(0)
            print(t.to_string())

        if segment_cols:
            for col in segment_cols:
                if col in X.columns and col not in self.key_cols_present:
                    print(f"\n--- Ошибки по признаку '{col}' ---")
                    tmp = pd.DataFrame({col: X[col].values, 'abs_err': abs_err,
                                        'rel_err': rel_err})
                    t = tmp.groupby(col).agg(
                        count=('abs_err', 'size'),
                        mae=('abs_err', 'mean'),
                        mape=('rel_err', 'mean')
                    ).sort_values('mae', ascending=False).head(10).round(0)
                    print(t.to_string())

        print(f"\n--- Топ-{top_n_bad} худших предсказаний ---")
        bad = pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred.round(0),
            'abs_err': abs_err.round(0), 'rel_err': rel_err.round(2),
            **{c: X[c].values for c in self.key_cols_present if c in X.columns}
        }).sort_values('abs_err', ascending=False).head(top_n_bad)
        print(bad.to_string(index=False))

        print("\n--- Смещение модели ---")
        print(f"Средняя ошибка (pred - true): {err.mean():,.0f} руб.")
        print(f"Медиана ошибки:               {np.median(err):,.0f} руб.")
        print(f"Доля заниженных предсказаний: {(err < 0).mean()*100:.1f}%")
        print(f"Доля завышенных предсказаний: {(err > 0).mean()*100:.1f}%")

        return pd.DataFrame({
            'y_true': y_arr, 'y_pred': pred,
            'abs_err': abs_err, 'rel_err': rel_err, 'bias': err
        })

    def plot_errors(self, X, y, name='VALIDATION'):
        # то же, что в RoomsRouterEnsemble — просто вызываем глобальный
        pred = self.predict(X)
        y_arr = np.asarray(y)
        err = pred - y_arr
        abs_err = np.abs(err)
        rel_err = abs_err / np.abs(y_arr) * 100

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes[0, 0].hist(rel_err, bins=50, color='steelblue', edgecolor='black')
        axes[0, 0].axvline(np.median(rel_err), color='red', ls='--',
                           label=f'медиана={np.median(rel_err):.1f}%')
        axes[0, 0].axvline(10, color='orange', ls=':', label='10%')
        axes[0, 0].set_xlabel('Относительная ошибка, %')
        axes[0, 0].set_ylabel('Частота')
        axes[0, 0].set_title(f'{name}: распределение относительной ошибки')
        axes[0, 0].legend()

        axes[0, 1].scatter(y_arr, abs_err, alpha=0.3, s=15)
        axes[0, 1].set_xlabel('Реальная цена')
        axes[0, 1].set_ylabel('Абсолютная ошибка')
        axes[0, 1].set_title(f'{name}: ошибка vs цена')

        axes[1, 0].scatter(pred, err, alpha=0.3, s=15)
        axes[1, 0].axhline(0, color='red', ls='--')
        axes[1, 0].set_xlabel('Предсказание')
        axes[1, 0].set_ylabel('Ошибка (pred - true)')
        axes[1, 0].set_title(f'{name}: смещение')

        axes[1, 1].scatter(y_arr, pred, alpha=0.3, s=15)
        lims = [min(y_arr.min(), pred.min()), max(y_arr.max(), pred.max())]
        axes[1, 1].plot(lims, lims, 'r--', label='идеал')
        axes[1, 1].set_xlabel('Реальная цена')
        axes[1, 1].set_ylabel('Предсказание')
        axes[1, 1].set_title(f'{name}: предсказание vs реальность')
        axes[1, 1].legend()
        plt.tight_layout()
        plt.savefig(f'errors_{name.lower()}.png', dpi=120)
        plt.show()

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

    def print_weights(self):
        for (lvl, key), ens in self.models.items():
            print(f"\n--- Уровень {lvl} ({self.levels[lvl]}), key={key} ---")
            ens.print_weights()







# ============================================================
# main
# ============================================================
def main(use_optuna: bool = False, optuna_trials: int = 30):
    df = pd.read_csv('train_new.csv')
    print(f"Исходный датасет: {df.shape}")

    fb = FeatureBuilder()
    df = fb.transform(df)
    print(f"После feature engineering: {df.shape}")

    # label-encoding hm для маршрутизации (числовая колонка)
    hm_categories = sorted(df['hm'].fillna('missing').astype(str).unique())
    hm_map = {v: i for i, v in enumerate(hm_categories)}
    df['hm_code'] = df['hm'].fillna('missing').astype(str).map(hm_map).astype(int)
    print(f"hm_code: {len(hm_categories)} категорий")

    rooms_values = (1, 2)
    before = len(df)
    df = df[df['rooms'].isin(rooms_values)].reset_index(drop=True)
    print(f"Фильтр по rooms in {rooms_values}: {before} -> {len(df)} строк")

    splitter = DatasetSplitter(df, target='price', val_size=0.2,
                               random_state=42, stratify_col=None,
                               n_strat_bins=10)
    splitter.split()
    splitter.info()
    X_train_raw, y_train, X_val_raw, y_val = splitter.get_X_y()

    lo, hi = y_train.quantile([0.005, 0.995])
    y_train_clipped = y_train.clip(lo, hi)
    print(f"\nКлиппинг таргета train: [{lo:,.0f}; {hi:,.0f}] "
          f"(обрезано {(y_train != y_train_clipped).sum()} значений)")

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
    X_train = preprocessor.fit_transform(X_train_raw, y_train_clipped)
    X_val = preprocessor.transform(X_val_raw)
    print(f"После препроцессинга: train={X_train.shape}, val={X_val.shape}")
    print(f"  колонки: {list(X_train.columns)}")

    for c in ('rooms', 'repair', 'hm_code'):
        assert c in X_train.columns, f"{c} отсутствует в X"

    if use_optuna:
        params = tune_with_optuna(
            X_train, y_train_clipped, X_val, y_val,
            n_trials=optuna_trials, rooms_values=rooms_values
        )
    else:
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
    router.fit(X_train, y_train_clipped)
    router.print_weights()

    router.evaluate(X_train, y_train_clipped, 'TRAIN')
    router.evaluate(X_val, y_val, 'VALIDATION')

    err_val = router.error_report(
        X_val, y_val, name='VALIDATION',
        segment_cols=['repair', 'hm_code']
    )
    router.error_report(
        X_train, y_train_clipped, name='TRAIN',
        segment_cols=['repair', 'hm_code']
    )

    router.plot_errors(X_train, y_train_clipped, 'TRAIN')
    router.plot_errors(X_val, y_val, 'VALIDATION')

    print("\nТОП-10 ВАЖНЫХ ПРИЗНАКОВ:")
    print(router.feature_importance(10).to_string(index=False))

    return router, preprocessor, splitter, err_val

if __name__ == '__main__':
    router, preprocessor, splitter, err_val = main(
        use_optuna=False,
        optuna_trials=30,
    )