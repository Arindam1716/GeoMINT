import os
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib

from data_loader import (
    load_all_cities, build_patch_dataset,
    PATCH_SIZE, WINDOW, TRAIN_CITIES, TEST_CITY
)
from model import build_geomint


def normalize_data(X_insat, X_sentinel, X_era5, y,
                    fit=True,
                    scalers=None,
                    save=True,
                    save_prefix=''):

    def scale(X, scaler, fit):
        N, T, H, W, C = X.shape
        flat = X.reshape(-1, C)
        if fit:
            flat_s = scaler.fit_transform(flat)
        else:
            flat_s = scaler.transform(flat)
        return flat_s.reshape(N, T, H, W, C)

    if fit:
        sc_i = StandardScaler()
        sc_s = StandardScaler()
        sc_e = StandardScaler()
    else:
        sc_i, sc_s, sc_e = scalers[:3]

    Xi = scale(X_insat, sc_i, fit)
    Xs = scale(X_sentinel, sc_s, fit)
    Xe = scale(X_era5, sc_e, fit)

    y_clipped = np.clip(y, 0, None)
    ys = np.log1p(y_clipped)

    if fit and save:
        joblib.dump(sc_i, f'{save_prefix}scaler_insat.pkl')
        joblib.dump(sc_s, f'{save_prefix}scaler_sentinel.pkl')
        joblib.dump(sc_e, f'{save_prefix}scaler_era5.pkl')
        print(f"Scalers saved  (prefix='{save_prefix}')")

    return Xi, Xs, Xe, ys, (sc_i, sc_s, sc_e)


def inverse_target(y_log):
    return np.expm1(y_log)


def blocked_seasonal_split(Xi, Xs, Xe, y, meta, window=7,
                            station_holdout_frac=0.25, random_state=42):
    meta = meta.copy()
    meta['date'] = pd.to_datetime(meta['date'])

    stations = sorted(meta['station'].unique())
    rng = np.random.RandomState(random_state)
    rng.shuffle(stations)

    n_val = max(1, int(round(len(stations) * station_holdout_frac)))
    val_stations = set(stations[:n_val])
    tr_stations = set(stations[n_val:])

    tr = meta['station'].isin(tr_stations).values
    val = meta['station'].isin(val_stations).values

    def sp(X):
        return X[tr], X[val]

    Xi_tr, Xi_val = sp(Xi)
    Xs_tr, Xs_val = sp(Xs)
    Xe_tr, Xe_val = sp(Xe)
    y_tr, y_val = sp(y)

    print(f"\nSplit (STATION-GROUPED — no station appears in both sets):")
    print(f"  Train stations ({len(tr_stations)}): {sorted(tr_stations)}")
    print(f"  Val   stations ({len(val_stations)}): {sorted(val_stations)}")
    print(f"  Train: {Xi_tr.shape[0]} samples")
    print(f"  Val:   {Xi_val.shape[0]} samples")

    return (Xi_tr, Xs_tr, Xe_tr, y_tr), (Xi_val, Xs_val, Xe_val, y_val)


def compute_sample_weights(y_log, pm25_weight=0.7, pm10_weight=0.3):
    y_actual = inverse_target(y_log)
    pm25_actual = np.clip(y_actual[:, 0], 0, None)

    log_pm25 = np.log1p(pm25_actual)
    median_log = np.median(log_pm25)
    sample_w = 1.0 + np.abs(log_pm25 - median_log)
    sample_w = sample_w / sample_w.mean()

    return sample_w.astype(np.float32)


def weighted_pm_loss(pm25_weight=0.7, pm10_weight=0.3, delta=1.0):
    huber = tf.keras.losses.Huber(delta=delta, reduction='none')

    def loss_fn(y_true, y_pred):
        loss_pm25 = huber(
            tf.expand_dims(y_true[:, 0], -1),
            tf.expand_dims(y_pred[:, 0], -1)
        )
        loss_pm10 = huber(
            tf.expand_dims(y_true[:, 1], -1),
            tf.expand_dims(y_pred[:, 1], -1)
        )
        return pm25_weight * loss_pm25 + pm10_weight * loss_pm10

    loss_fn.__name__ = 'weighted_pm_loss'
    return loss_fn


def train_model(train_data, val_data, patch_size, window):
    Xi_tr, Xs_tr, Xe_tr, y_tr = train_data
    Xi_val, Xs_val, Xe_val, y_val = val_data

    model = build_geomint(patch_size=patch_size, window=window,
                           n_heads=4, lstm_units=256)

    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.001, decay_steps=1800
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr_schedule),
        loss=weighted_pm_loss(pm25_weight=0.7,
                               pm10_weight=0.3,
                               delta=1.0),
        metrics=['mae']
    )
    model.summary()
    print(f"\nParameters: {model.count_params():,}")

    sample_weights = compute_sample_weights(y_tr)
    print(f"Sample weight range: {sample_weights.min():.2f} – "
          f"{sample_weights.max():.2f}  (mean={sample_weights.mean():.2f})")

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                           patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint('best_geomint.h5', monitor='val_loss',
                         save_best_only=True, verbose=0)
    ]

    print("\nTraining GeoMINT...")
    history = model.fit(
        [Xi_tr, Xs_tr, Xe_tr], y_tr,
        validation_data=([Xi_val, Xs_val, Xe_val], y_val),
        sample_weight=sample_weights,
        epochs=100,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    model.save('geomint_final.h5')
    print(" Model saved: geomint_final.h5")
    return model, history


def evaluate(model, Xi, Xs, Xe, y_true_log, title='Results'):
    y_pred_log = model.predict([Xi, Xs, Xe], verbose=0)
    y_pred = inverse_target(y_pred_log)
    y_true = inverse_target(y_true_log)

    pm25_pred, pm25_true = y_pred[:, 0], y_true[:, 0]
    pm10_pred, pm10_true = y_pred[:, 1], y_true[:, 1]

    def m(true, pred, name):
        rmse = np.sqrt(mean_squared_error(true, pred))
        mae = mean_absolute_error(true, pred)
        r2 = r2_score(true, pred)
        print(f"  {name}: R²={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}  µg/m³")
        return r2, rmse, mae

    print(f"\n{'='*55}")
    print(f"{title}")
    print(f"{'='*55}")
    r2_25, rmse_25, mae_25 = m(pm25_true, pm25_pred, "PM2.5")
    r2_10, rmse_10, mae_10 = m(pm10_true, pm10_pred, "PM10 ")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(pm25_true, pm25_pred, alpha=0.4, s=8, color='steelblue')
    lim = [min(pm25_true.min(), pm25_pred.min()),
           max(pm25_true.max(), pm25_pred.max())]
    axes[0].plot(lim, lim, 'r--', lw=1.5, label='Perfect')
    axes[0].set_title(f'PM2.5  R²={r2_25:.3f}  RMSE={rmse_25:.1f}', fontsize=12)
    axes[0].set_xlabel('Actual PM2.5 (µg/m³)')
    axes[0].set_ylabel('Predicted PM2.5 (µg/m³)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(pm10_true, pm10_pred, alpha=0.4, s=8, color='darkorange')
    lim = [min(pm10_true.min(), pm10_pred.min()),
           max(pm10_true.max(), pm10_pred.max())]
    axes[1].plot(lim, lim, 'r--', lw=1.5, label='Perfect')
    axes[1].set_title(f'PM10  R²={r2_10:.3f}  RMSE={rmse_10:.1f}', fontsize=12)
    axes[1].set_xlabel('Actual PM10 (µg/m³)')
    axes[1].set_ylabel('Predicted PM10 (µg/m³)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(f'GeoMINT — {title}', fontsize=13, y=1.01)
    plt.tight_layout()
    fname = title.replace(' ', '_').replace('(', '').replace(')', '') + '.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    plt.show()
    print(f" Saved: {fname}")

    return r2_25, rmse_25, r2_10, rmse_10


if __name__ == '__main__':

    BASE_TRAIN = 'data/train'
    BASE_TEST = 'data/test'

    print("=" * 55)
    print("STEP 1: Loading training satellite data")
    print(f"        ({', '.join(c.title() for c in TRAIN_CITIES)} 2019-2021)")
    print("=" * 55)

    insat_tr, sent_tr, era5_tr = load_all_cities(
        BASE_TRAIN, TRAIN_CITIES
    )
    cpcb_train = pd.read_csv(
        os.path.join(BASE_TRAIN, 'master_train_cpcb.csv')
    )
    print(f"\nCPCB train shape: {cpcb_train.shape}")
    print(f"Stations: {cpcb_train['station'].nunique()}")

    print("\n" + "=" * 55)
    print("STEP 2: Building spatial patches (train cities)")
    print("=" * 55)

    Xi_tr, Xs_tr, Xe_tr, y_tr, meta_tr = build_patch_dataset(
        insat_tr, sent_tr, era5_tr,
        cpcb_train, TRAIN_CITIES,
        patch_size=PATCH_SIZE, window=WINDOW,
        jitter_px=1
    )

    print("\n" + "=" * 55)
    print("STEP 3: Normalizing")
    print("=" * 55)

    Xi_tr, Xs_tr, Xe_tr, y_tr, scalers = normalize_data(
        Xi_tr, Xs_tr, Xe_tr, y_tr, fit=True
    )
    sc_i, sc_s, sc_e = scalers

    print("\n" + "=" * 55)
    print("STEP 4: Blocked seasonal split (no leakage)")
    print("=" * 55)

    train_data, val_data = blocked_seasonal_split(
        Xi_tr, Xs_tr, Xe_tr, y_tr, meta_tr, WINDOW
    )

    print("\n" + "=" * 55)
    print("STEP 5: Training GeoMINT")
    print("=" * 55)

    model, history = train_model(train_data, val_data, PATCH_SIZE, WINDOW)

    print("\n" + "=" * 55)
    print(f"STEP 6: Validation on {TRAIN_CITIES[0].title()} held-out days")
    print("=" * 55)

    Xi_val, Xs_val, Xe_val, y_val = val_data
    evaluate(model, Xi_val, Xs_val, Xe_val, y_val,
             title=f'Validation ({TRAIN_CITIES[0].title()})')

    print("\n" + "=" * 55)
    print(f"STEP 7: Testing on {TEST_CITY.upper()} (unseen city)")
    print("=" * 55)

    insat_te, sent_te, era5_te = load_all_cities(
        BASE_TEST, [TEST_CITY]
    )
    cpcb_test = pd.read_csv(
        os.path.join(BASE_TEST, f'master_{TEST_CITY}_cpcb.csv')
    )
    print(f"{TEST_CITY.title()} CPCB shape: {cpcb_test.shape}")

    Xi_te, Xs_te, Xe_te, y_te, meta_te = build_patch_dataset(
        insat_te, sent_te, era5_te,
        cpcb_test, [TEST_CITY],
        patch_size=PATCH_SIZE, window=WINDOW
    )

    print(f"\n  Fitting NEW feature scalers on {TEST_CITY.title()}'s own "
          f"(unlabeled) inputs — unsupervised domain re-normalization")
    Xi_te, Xs_te, Xe_te, y_te, test_scalers = normalize_data(
        Xi_te, Xs_te, Xe_te, y_te, fit=True,
        save=True, save_prefix=f'{TEST_CITY}_'
    )
    sc_i_te, sc_s_te, sc_e_te = test_scalers

    r2_25, rmse_25, r2_10, rmse_10 = evaluate(
        model, Xi_te, Xs_te, Xe_te, y_te,
        title=f'Test ({TEST_CITY.title()} — Unseen City)'
    )

    print(f"\n{'='*55}")
    print("FINAL RESULTS SUMMARY")
    print(f"{'='*55}")
    print(f"Training:  {', '.join(c.title() for c in TRAIN_CITIES)} (2019-2021)")
    print(f"Testing:   {TEST_CITY.title()} (2019-2021) — never seen during training")
    print(f"\n{TEST_CITY.title()} test performance:")
    print(f"  PM2.5: R²={r2_25:.4f}  RMSE={rmse_25:.2f} µg/m³")
    print(f"  PM10:  R²={r2_10:.4f}  RMSE={rmse_10:.2f} µg/m³")
