import time
import numpy as np
import pandas as pd


def process_system_imbalance(input_csv_path_SI: str, input_csv_path_Price: str, output_csv_path: str):
    start_time = time.time()
    print("Chargement complet du fichier System Imbalance...")

    # Chargement et normalisation des noms de colonnes
    df = pd.read_csv(input_csv_path_SI, sep=";")
    df.columns = [c.strip().lower() for c in df.columns]

    df2 = pd.read_csv(input_csv_path_Price, sep=";")
    df2.columns = [c.strip().lower() for c in df2.columns]

    # Conversion en heure locale belge (naive après tz_localize(None))
    df["datetime"] = (
        pd.to_datetime(df["datetime"], utc=True)
        .dt.tz_convert("Europe/Brussels")
        .dt.tz_localize(None)
    )
    df2["datetime"] = (
        pd.to_datetime(df2["datetime"], utc=True)
        .dt.tz_convert("Europe/Brussels")
        .dt.tz_localize(None)
    )

    # Vérification des doublons de timestamps dans chaque dataset
    dup_si = df["datetime"].duplicated().sum()
    dup_price = df2["datetime"].duplicated().sum()
    if dup_si > 0 or dup_price > 0:
        print(f"Attention : doublons détectés -> SI: {dup_si}, Price: {dup_price}")

    # 1. Calcul de l'IGCC : IGCC_+ - IGCC_-
    col_igcc_plus = [c for c in df.columns if "igcc" in c and ("+" in c or "up" in c)][0]
    col_igcc_minus = [c for c in df.columns if "igcc" in c and ("-" in c or "down" in c)][0]

    df["igcc"] = (df[col_igcc_plus] - df[col_igcc_minus]).round(4)

    # 2. Gestion de la NRV (nrv_old et nrv_new)
    df["nrv_old"] = (df["ace"] - df["system imbalance"]).round(4)
    df["nrv_new"] = (df["nrv_old"] - df["igcc"]).round(4)

    # 3. Alignement des données Price sur les bonnes dates via merge
    price_cols = ["datetime", "marginal incremental price", "marginal decremental price", "system imbalance","imbalance price"]
    df2_subset = df2[price_cols].drop_duplicates(subset=["datetime"],keep="last")
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")

    df = pd.merge(
        df,
        df2_subset,
        on="datetime",
        how="left",
        suffixes=("", "_price"),
    )

    # Renommage vers les noms attendus en sortie
    df = df.rename(
        columns={
            "marginal incremental price": "MIP",
            "marginal decremental price": "MDP",
            "system imbalance_price": "system imbalance intégré",
            "imbalance price" : "imbalance price"
        }
    )

    price_target_cols = ["MIP", "MDP", "system imbalance intégré","imbalance price"]

    # S'assurer que le tri temporel est fait avant l'interpolation
    df = df.sort_values("datetime").reset_index(drop=True)

    # Interpolation uniquement si l'écart est d'exactement 1 pas consécutif
    df[price_target_cols] = df[price_target_cols].interpolate(
        method="linear",
        limit=1,
        limit_area="inside",
    )


    # Vérification : y a-t-il des dates de SI sans correspondance dans Price ?
    missing_price = df["MIP"].isna().sum()
    if missing_price > 0:
        dates_manquantes = df.loc[df["MIP"].isna(), "datetime"].head(5).tolist()
        print(
            f"Attention : {missing_price} lignes de SI n'ont pas trouvé de correspondance exacte dans Price. "
            f"Exemples : {dates_manquantes}"
        )
    
    df = df.dropna(subset=["MIP", "MDP","imbalance price"]).sort_values("datetime").reset_index(drop=True)

    # Calcul des variables temporelles (sin/cos)
    dt = df["datetime"]
    minutes = dt.dt.minute
    hours = dt.dt.hour
    day_of_year = dt.dt.dayofyear
    total_days_in_year = np.where(dt.dt.is_leap_year, 366, 365)

    df["min_sin"] = np.sin(2 * np.pi * minutes / 60).round(6)
    df["min_cos"] = np.cos(2 * np.pi * minutes / 60).round(6)
    df["h_sin"] = np.sin(2 * np.pi * hours / 24).round(6)
    df["h_cos"] = np.cos(2 * np.pi * hours / 24).round(6)
    df["day_sin"] = np.sin(2 * np.pi * (day_of_year - 1) / total_days_in_year).round(6)
    df["day_cos"] = np.cos(2 * np.pi * (day_of_year - 1) / total_days_in_year).round(6)

    # Sélection des colonnes finales
    columns_to_keep = [
        "datetime",
        "system imbalance",
        "system imbalance intégré",
        "ace",
        "igcc",
        "nrv_old",
        "nrv_new",
        "min_sin",
        "min_cos",
        "h_sin",
        "h_cos",
        "day_sin",
        "day_cos",
        "MIP",
        "MDP",
        "imbalance price"
    ]

    columns_to_keep = [c for c in columns_to_keep if c in df.columns]
    df_final = df[columns_to_keep]

    df_final.to_csv(output_csv_path, sep=";", index=False)

    elapsed = time.time() - start_time
    print(f"Traitement complet terminé avec succès en {elapsed:.2f} secondes !")

if __name__ == "__main__":
  INPUT_FILE_SI = (
      "C:\\Document_UMONS\\Thèse-Code\\SI_side_repository\\Data\\Raw_Data_Elia\\"
      "Current system imbalance_05_03_25-25_10_2026.csv"
  )
  INPUT_FILE_Price = (
        "C:\\Document_UMONS\\Thèse-Code\\SI_side_repository\\Data\\Raw_Data_Elia\\"
        "Imbalance price per minute_05_03_25-25_10_2026.csv"
    )
 
  OUTPUT_FILE = (
      "C:\\Document_UMONS\\Thèse-Code\\SI_side_repository\\Data\\"
      "SI+Price_processed.csv"
    )

  process_system_imbalance(INPUT_FILE_SI, INPUT_FILE_Price, OUTPUT_FILE)