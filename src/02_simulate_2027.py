import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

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
ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train_df[all_features], train_df["produtividade_bruta"])

dates_2027 = pd.date_range("2027-01-01", "2027-12-31", freq="D")
sim27_list = []
for cd in ["BRRJ00", "BRSP00"]:
    hist = df[df["CD_ANON"] == cd].sort_values("DIA_DT").reset_index(drop=True)
    dow_profile = hist.groupby("dia_semana")[["TOTAL_SHIPMENTS", "horas_previstas_decimais", "razao_trab_prev", "taxa_falta_prev"]].mean()
    syn = []
    for d in dates_2027:
        if d.month <= 10:
            src = hist[(hist["DIA_DT"].dt.month == d.month) & (hist["DIA_DT"].dt.day == d.day)].iloc[0]
            ship, hprev, raz, falta = src["TOTAL_SHIPMENTS"], src["horas_previstas_decimais"], src["razao_trab_prev"], src["taxa_falta_prev"]
        else:
            p_dow = dow_profile.loc[d.dayofweek]
            ship, hprev, raz, falta = p_dow["TOTAL_SHIPMENTS"], p_dow["horas_previstas_decimais"], p_dow["razao_trab_prev"], p_dow["taxa_falta_prev"]
        syn.append({
            "DIA_DT": d, "CD_ANON": cd, "TOTAL_SHIPMENTS": ship, "horas_previstas_decimais": hprev,
            "razao_trab_prev": raz, "taxa_falta_prev": falta, "dia_semana": d.dayofweek, "mes": d.month,
            "eh_fim_de_semana": int(d.dayofweek >= 5), "eh_data_dupla": int(d.day == d.month and d.month <= 10),
            "cd_code": int(cd == "BRSP00"), "produtividade_bruta": np.nan
        })
    syn_df = pd.DataFrame(syn)
    seed = hist.tail(14)[syn_df.columns].copy()
    full_sim = pd.concat([seed, syn_df], ignore_index=True)
    for idx in range(14, len(full_sim)):
        row_dict = {
            "dia_semana": full_sim.loc[idx, "dia_semana"],
            "mes": full_sim.loc[idx, "mes"],
            "eh_fim_de_semana": full_sim.loc[idx, "eh_fim_de_semana"],
            "eh_data_dupla": full_sim.loc[idx, "eh_data_dupla"],
            "cd_code": full_sim.loc[idx, "cd_code"],
        }
        for col in ["produtividade_bruta", "horas_previstas_decimais", "razao_trab_prev", "taxa_falta_prev"]:
            for lag in [1, 7, 14]:
                row_dict[f"{col}_lag{lag}"] = full_sim.loc[idx - lag, col]
            for win in [7, 14]:
                wvals = full_sim.loc[idx - win : idx - 1, col]
                row_dict[f"{col}_roll_mean{win}"] = wvals.mean()
                row_dict[f"{col}_roll_std{win}"] = wvals.std()
        X_step = pd.DataFrame([row_dict])[all_features]
        full_sim.loc[idx, "produtividade_bruta"] = float(np.clip(ridge.predict(X_step)[0], 6.0, 30.0))
    res_cd = full_sim.iloc[14:].copy()
    res_cd["cut"] = np.where(res_cd["DIA_DT"] <= "2027-12-15", 2/44, 4/44)
    res_cd["horas_prev_2027"] = res_cd["horas_previstas_decimais"] * (1 - res_cd["cut"])
    res_cd["horas_nec_2027"] = res_cd["TOTAL_SHIPMENTS"] / res_cd["produtividade_bruta"]
    sim27_list.append(res_cd)

sim27 = pd.concat(sim27_list, ignore_index=True)
sim27.to_csv("data/simulacao_2027_ridge.csv", index=False)
for cd in ["BRRJ00", "BRSP00"]:
    s = sim27[sim27["CD_ANON"] == cd]
    hp = s["horas_prev_2027"].sum()
    hn = s["horas_nec_2027"].sum()
    print(f"{cd} -> Saldo 2027 (0%): {hp - hn:+,.0f} h")
