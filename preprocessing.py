"""
Pengolahan data untuk proyek ML:
Perbandingan Metode Random Forest dan Linear Regression untuk Prediksi Harga Laptop
Berdasarkan Spesifikasi Komponen

Dataset: laptop_price.csv (delimiter titik koma ';')
Output:  - laptop_clean.csv  (data hasil preprocessing siap model)
         - X_train, X_test, y_train, y_test (disimpan dalam variabel saat diimpor)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_PATH = r"C:\Users\kanag\OneDrive\UNOPAS DOC\Tugas_kuliah\semester 5\Machine Learning\laptop_price.csv"
CLEAN_PATH = r"C:\Users\kanag\OneDrive\UNOPAS DOC\Tugas_kuliah\semester 5\Machine Learning\laptop_clean.csv"


def load_data(path=DATA_PATH):
    """Muat dataset dengan delimiter titik koma."""
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, sep=";", encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise
    print(f"Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df


def clean_screen_resolution(df):
    """Ekstrak fitur dari ScreenResolution."""
    res = df["ScreenResolution"].astype(str)

    # Touchscreen?
    df["Touchscreen"] = res.str.contains("Touchscreen", case=False).astype(int)

    # IPS Panel?
    df["IPS"] = res.str.contains("IPS Panel", case=False).astype(int)

    # Resolusi width x height (ambil angka terakhir berupa WxH)
    def extract_res(s):
        import re
        m = re.search(r"(\d{3,5})[xX×](\d{3,5})", s)
        if m:
            return int(m.group(1)), int(m.group(2))
        return np.nan, np.nan

    w_h = res.apply(extract_res)
    df["ResWidth"] = [x[0] for x in w_h]
    df["ResHeight"] = [x[1] for x in w_h]
    df["PPI"] = np.sqrt(df["ResWidth"] ** 2 + df["ResHeight"] ** 2) / df["Inches"]

    df = df.drop(columns=["ScreenResolution"])
    return df


def clean_cpu(df):
    """Ekstrak brand dan kecepatan CPU."""
    cpu = df["Cpu"].astype(str)

    # Brand CPU
    def cpu_brand(s):
        s = s.lower()
        if "intel" in s:
            return "Intel"
        if "amd" in s:
            return "AMD"
        return "Lainnya"

    df["CpuBrand"] = cpu.apply(cpu_brand)

    # Kecepatan GHz (ambil angka sebelum GHz)
    def cpu_ghz(s):
        import re
        m = re.search(r"(\d+[.,]?\d*)\s*GHz", s)
        if m:
            return float(m.group(1).replace(",", "."))
        return np.nan

    df["CpuGHz"] = cpu.apply(cpu_ghz)
    df = df.drop(columns=["Cpu"])
    return df


def clean_ram(df):
    """Ram -> numerik dalam GB."""
    df["Ram"] = df["Ram"].astype(str).str.replace("GB", "", regex=False).str.strip()
    df["Ram"] = pd.to_numeric(df["Ram"], errors="coerce")
    return df


def clean_memory(df):
    """Ekstrak kapasitas penyimpanan dan tipe drive dari Memory."""
    mem = df["Memory"].astype(str)

    # Apakah ada SSD / HDD / Flash Storage / Hybrid
    df["HasSSD"] = mem.str.contains("SSD", case=False).astype(int)
    df["HasHDD"] = mem.str.contains("HDD", case=False).astype(int)
    df["HasFlash"] = mem.str.contains("Flash Storage", case=False).astype(int)
    df["HasHybrid"] = mem.str.contains("Hybrid", case=False).astype(int)

    # Total kapasitas dalam GB (konversi TB -> GB)
    def total_capacity(s):
        import re
        total = 0
        for cap, unit in re.findall(r"([\d.]+)\s*(GB|TB)", s, flags=re.I):
            val = float(cap)
            if unit.upper() == "TB":
                val *= 1024
            total += val
        return total if total > 0 else np.nan

    df["MemoryGB"] = mem.apply(total_capacity)

    # Jumlah drive
    df["NumDrives"] = mem.str.count(r"\+") + 1

    df = df.drop(columns=["Memory"])
    return df


def clean_gpu(df):
    """Ekstrak brand GPU."""
    gpu = df["Gpu"].astype(str)

    def gpu_brand(s):
        s = s.lower()
        if "nvidia" in s or "geforce" in s or "quadro" in s or "gtx" in s or "rtx" in s:
            return "Nvidia"
        if "amd" in s or "radeon" in s:
            return "AMD"
        if "intel" in s:
            return "Intel"
        return "Lainnya"

    df["GpuBrand"] = gpu.apply(gpu_brand)
    df = df.drop(columns=["Gpu"])
    return df


def clean_weight(df):
    """Weight -> numerik dalam kg."""
    df["Weight"] = df["Weight"].astype(str).str.replace("kg", "", regex=False).str.strip()
    df["Weight"] = pd.to_numeric(df["Weight"], errors="coerce")
    return df


def clean_opsys(df):
    """Kelompokkan sistem operasi menjadi kategori utama."""
    os = df["OpSys"].astype(str)

    def os_group(s):
        s = s.lower()
        if "mac" in s or "os x" in s:
            return "macOS"
        if "windows" in s:
            return "Windows"
        if "linux" in s:
            return "Linux"
        if "chrome" in s:
            return "Chrome OS"
        if "android" in s:
            return "Android"
        if "no os" in s or s.strip() == "":
            return "No OS"
        return "Lainnya"

    df["OpSysGroup"] = os.apply(os_group)
    df = df.drop(columns=["OpSys"])
    return df


def preprocess(df, save_clean=True):
    """Jalankan seluruh langkah bersih data."""
    df = df.copy()

    # Hapus baris duplikat jika ada
    df = df.drop_duplicates()

    # Hapus ID (tidak berguna untuk modeling)
    if "laptop_ID" in df.columns:
        df = df.drop(columns=["laptop_ID"])

    df = clean_screen_resolution(df)
    df = clean_cpu(df)
    df = clean_ram(df)
    df = clean_memory(df)
    df = clean_gpu(df)
    df = clean_weight(df)
    df = clean_opsys(df)

    # Tangani missing value numerik dengan median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if "Price_euros" in num_cols:
        num_cols.remove("Price_euros")
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Tangani missing value kategorikal dengan modus
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Simpan hasil bersih
    if save_clean:
        df.to_csv(CLEAN_PATH, index=False, sep=";")
        print(f"Data bersih disimpan ke: {CLEAN_PATH}")

    return df


def build_model_df(df):
    """Siapkan X dan y, encode kategorikal, skala numerik, split train/test."""
    y = df["Price_euros"]
    X = df.drop(columns=["Price_euros"])

    numeric_features = [
        "Inches", "ResWidth", "ResHeight", "PPI", "Touchscreen", "IPS",
        "CpuGHz", "Ram", "MemoryGB", "NumDrives", "Weight", "HasSSD", "HasHDD",
        "HasFlash", "HasHybrid",
    ]
    numeric_features = [c for c in numeric_features if c in X.columns]

    categorical_features = [c for c in X.columns if c not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    # Dapatkan nama kolom setelah encoding
    cat_names = []
    if categorical_features:
        cat_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
            categorical_features
        ).tolist()
    feature_names = numeric_features + cat_names

    X_train_df = pd.DataFrame(X_train_proc, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_proc, columns=feature_names, index=X_test.index)

    return X_train_df, X_test_df, y_train, y_test, preprocessor


if __name__ == "__main__":
    df = load_data()
    df_clean = preprocess(df, save_clean=True)
    print("\nContoh 5 baris data bersih:")
    print(df_clean.head())
    print("\nInfo data bersih:")
    print(df_clean.info())

    X_train, X_test, y_train, y_test, preprocessor = build_model_df(df_clean)
    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print("Target Price_euros - mean:", round(y_train.mean(), 2), "std:", round(y_train.std(), 2))