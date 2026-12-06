import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, mean_absolute_percentage_error

df = pd.read_csv("data/base_produtividade_logistica_limpa_v2.csv")
df["DIA_DT"] = pd.to_datetime(df["DIA"])
df["CD_ANON"] = df["CD"].replace({"BRRJ02": "BRRJ00", "BRSP02": "BRSP00"})
df = df.sort_values(["CD_ANON", "DIA_DT"]).reset_index(drop=True)

feat_cols = []
for cd, g in df.groupby("CD_ANON", group_keys=False):
    g = g.sort_values("DIA_DT").copy()
    for col in ["produtividade_bruta", "horas_previstas_decimais", "razao_trab_prev", "taxa_falta_prev"]:
        for lag in [1, 7, 14]:
            cn = f"{col}_lag{lag}"
            g[cn] = g[col].shift(lag)
            if cn not in feat_cols:
                feat_cols.append(cn)
        for win in [7, 14]:
            mn = f"{col}_roll_mean{win}"
            sn = f"{col}_roll_std{win}"
            g[mn] = g[col].shift(1).rolling(win).mean()
            g[sn] = g[col].shift(1).rolling(win).std()
            if mn not in feat_cols:
                feat_cols.extend([mn, sn])
    g["cd_code"] = (g["CD_ANON"] == "BRSP00").astype(int)
    df.loc[g.index, g.columns] = g

all_features = ["dia_semana", "mes", "eh_fim_de_semana", "eh_data_dupla", "cd_code"] + feat_cols
valid = df.dropna(subset=all_features).copy()
train_df = valid[(valid["DIA_DT"] >= "2026-01-15") & (valid["DIA_DT"] <= "2026-07-31")].copy()
test_df = valid[(valid["DIA_DT"] >= "2026-08-01") & (valid["DIA_DT"] <= "2026-10-31")].copy()

ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train_df[all_features], train_df["produtividade_bruta"])
rf = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42).fit(train_df[all_features], train_df["produtividade_bruta"])
gb = GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=3, random_state=42).fit(train_df[all_features], train_df["produtividade_bruta"])

for name, pred in [
    ("Baseline Lag 7d", test_df["produtividade_bruta_lag7"]),
    ("Regressao Ridge", ridge.predict(test_df[all_features])),
    ("Random Forest", rf.predict(test_df[all_features])),
    ("Gradient Boosting", gb.predict(test_df[all_features])),
]:
    mae = mean_absolute_error(test_df["produtividade_bruta"], pred)
    rmse = root_mean_squared_error(test_df["produtividade_bruta"], pred)
    mape = mean_absolute_percentage_error(test_df["produtividade_bruta"], pred) * 100
    print(f"{name:20s} -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | MAPE: {mape:.2f}%")
