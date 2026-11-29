from pathlib import Path
import tkinter as tk
from tkinter import messagebox, filedialog, ttk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from PIL import Image, ImageTk

background = tk.Tk()
background.withdraw()    

def close_app():
    plt.close("all")
    background.destroy()

background.protocol("WM_DELETE_WINDOW", close_app)
background.title("DATA PREPROCESSING")

width  = background.winfo_screenwidth()
height = background.winfo_screenheight()
w = int(width  * 0.92)
h = int(height * 0.88)

font1 = max(10, int(h * 0.018))
font2 = max(9,  int(h * 0.015))

GRAPH_DPI = 90
_GFW = int((w - int(w * 0.15)) * 0.98)  
_GFH = int(h * 0.42)                     

def _figsize(wr=1.0, hr=1.0):
    return (max(4.5, (_GFW / GRAPH_DPI) * wr),
            max(2.2, (_GFH / GRAPH_DPI) * hr))

background.geometry(f"{width}x{height}")

try:
    background.state("zoomed")
except tk.TclError:
    try:
        background.attributes("-zoomed", True)
    except tk.TclError:
        pass 

background.resizable(True, True)
background.deiconify()      

def main():
    background.mainloop()

if width > height:
    BTN_W      = int(width  * 0.01)
    PAD_B      = int(height * 0.011)
    PAD_GX     = int(width  * 0.0065)
    PAD_GY     = int(height * 0.0057)
    TBL_W      = int(width  * 0.078)
else:
    BTN_W      = int(width  * 0.02)
    PAD_B      = int(height * 0.0065)
    PAD_GX     = int(width  * 0.011)
    PAD_GY     = int(height * 0.0032)
    TBL_W      = int(width  * 0.138)

SIDEBAR_W   = int(w * 0.15)
FILE_VIEW_H = int(h * 0.55)

_state = {} 

def safe_numeric(df):
    temp = df.copy()
    for col in temp.columns:
        temp[col] = pd.to_numeric(temp[col], errors='coerce')
    return temp

def _clear_state(win):
    plt.close("all")
    _state.pop(win, None)
    win.destroy()

def render_table(df, container):
    for w_ in container.winfo_children():
        w_.destroy()
    ys = ttk.Scrollbar(container, orient="vertical")
    xs = ttk.Scrollbar(container, orient="horizontal")
    ys.pack(side="right",  fill="y")
    xs.pack(side="bottom", fill="x")
    tv = ttk.Treeview(container, yscrollcommand=ys.set, xscrollcommand=xs.set)
    tv.pack(side="left", fill="both", expand=True)
    ys.config(command=tv.yview)
    xs.config(command=tv.xview)
    tv["columns"] = list(df.columns)
    tv["show"]    = "headings"
    for col in df.columns:
        tv.heading(col, text=col)
        tv.column(col, width=TBL_W, stretch=False)
    for row in df.head(1000).to_numpy().tolist():
        tv.insert("", "end", values=row) 

def render_graph(fig, container):
    for w in container.winfo_children():
        w.destroy()
    c = FigureCanvasTkAgg(fig, master=container)
    c.draw()
    widget = c.get_tk_widget()
    widget.pack(fill='both', expand=True)

    container._canvas = c  

def _empty_fig(msg="No visualization applicable"):
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12,
            color="dimgrey", fontweight="bold", wrap=True)
    ax.axis('off')
    fig.tight_layout()
    return fig

def overview_graph(df, container, title="Data Visualization"):
    for w_ in container.winfo_children():
        w_.destroy()
    plt.close("all")
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    temp = df.copy()

    for col in temp.columns:
        temp[col] = pd.to_numeric(temp[col], errors="coerce")

    num = temp.select_dtypes(include="number").columns.tolist()
    num = [c for c in num if temp[c].notna().sum() > 0]
    cat = df.select_dtypes(include="object").columns.tolist() 

    if len(num) >= 2:
        subset = temp[[num[0], num[1]]].dropna()
        if not subset.empty:
            ax.scatter(subset[num[0]], subset[num[1]],
                       color="steelblue", alpha=0.5, s=18)
            ax.set_xlabel(num[0]); ax.set_ylabel(num[1])
        else:
            ax.text(0.5, 0.5,
                    f"Not enough valid intersecting data in\n{num[0]} and {num[1]}",
                    ha="center", va="center", color="grey")
            ax.axis('off')

    elif len(num) == 1:
        valid_data = temp[num[0]].dropna()
        if not valid_data.empty:
            ax.hist(valid_data, bins=15, color="mediumseagreen", edgecolor="black")
            ax.set_xlabel(num[0])

    elif len(cat) >= 1:
        vc = df[cat[0]].value_counts().head(10)
        if not vc.empty:
            ax.bar(vc.index.astype(str), vc.values, color="orange", edgecolor="black")
            ax.set_xlabel(cat[0])
            plt.xticks(rotation=45, ha="right")

    else:
        ax.text(0.5, 0.5, "Data requires cleaning before overview",
                ha="center", va="center", fontsize=12, color="grey")
        ax.axis('off')

    ax.set_title(title)
    plt.tight_layout()
    render_graph(fig, container)

def run_technique(fn, win, fvf, gf):
    df = _state[win]["df"]
    if df is None:
        messagebox.showwarning("No File", "Please load a file first.", parent=win)
        return
    plt.close("all")
    try:
        result_df, fig = fn(df)
    except Exception as e:
        messagebox.showerror("Error", str(e), parent=win)
        return
    _state[win]["df"] = result_df        
    render_table(result_df, fvf)      
    if fig is not None:
        render_graph(fig, gf)

# DATA CLEANING

def _dc_remove_duplicates(df):
    before  = len(df)
    result  = df.drop_duplicates()
    removed = before - len(result)
    fig, ax = plt.subplots(figsize=_figsize(0.45), dpi=GRAPH_DPI)
    vals  = [before, len(result)]
    bars  = ax.bar(["Before", "After"], vals,
                   color=["tomato", "mediumseagreen"], edgecolor="black", width=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(1, before * 0.01),
                str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Duplicate Removal — {removed} duplicates removed")
    ax.set_ylabel("Row Count")
    ax.set_ylim(0, max(before * 1.18, 5))
    plt.tight_layout()
    return result, fig

def _dc_handle_missing(df):
    result = df.copy()

    b  = result.isna().sum()
    mb = b[b > 0]

    drop_cols = [c for c in result.columns if result[c].isna().mean() > 0.8]
    result = result.drop(columns=drop_cols)

    for col in result.columns:
        if result[col].isna().any():
            vals = pd.to_numeric(result[col], errors='coerce')
            if vals.notna().sum() > 0:
                result[col] = vals.fillna(vals.median())
            else:
                mode  = result[col].mode()
                fillv = mode.iloc[0] if not mode.empty else 'Unknown'
                result[col] = result[col].fillna(fillv)

    if mb.empty:
        return result, _empty_fig("No missing values found in the dataset")

    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)

    colors = ["crimson" if c in drop_cols else "tomato" for c in mb.index]
    mb.plot(kind='bar', ax=ax, color=colors, edgecolor='black')

    ax.set_title('Missing Values Before Handling\n'
                 '(dark red = dropped >80 %, light red = imputed)')
    ax.set_ylabel("Missing Count")

    fs = max(5, 10 - len(mb) // 4)
    plt.xticks(rotation=45, ha='right', fontsize=fs)
    plt.tight_layout()
    return result, fig

def _dc_fix_inconsistencies(df):
    result = df.copy()
    for col in result.select_dtypes(include="object").columns:
        result[col] = result[col].str.strip().str.title()
    for col in [c for c in result.columns if "year" in c.lower()]:
        try:
            result[col] = pd.to_numeric(result[col], errors="coerce")
            result = result[result[col].between(1800, 2100) | result[col].isna()]
        except Exception:
            pass
    fig, ax = plt.subplots(figsize=_figsize(0.55), dpi=GRAPH_DPI)
    dc    = result.dtypes.astype(str).value_counts()
    x_pos = range(len(dc))
    ax.bar(x_pos, dc.values, color="mediumpurple", edgecolor="black")
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels(dc.index.tolist(), rotation=20, ha="right", fontsize=9)
    ax.set_title("Data Types After Fixing Inconsistencies")
    ax.set_ylabel("Column Count")
    plt.tight_layout()
    return result, fig

def _dc_outlier_detection(df):
    num = safe_numeric(df).dropna(axis=1, how='all')
    if num.shape[1] == 0:
        return df, _empty_fig("No numeric columns available to detect outliers")
    cols = num.columns[:5]
    fig, axes = plt.subplots(1, len(cols), figsize=_figsize(), dpi=GRAPH_DPI)
    if len(cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        data = num[col].dropna()
        if len(data) > 0:
            ax.boxplot(data)
        ax.set_title(col, fontsize=max(7, 10 - len(cols)))
    plt.tight_layout()
    return df, fig

def _dc_outlier_capping(df):
    result = df.copy()
    num    = result.select_dtypes(include="number").columns.tolist()
    if not num:
        return result, _empty_fig("No numeric columns available to cap outliers")
    for col in num:
        Q1, Q3 = result[col].quantile(0.25), result[col].quantile(0.75)
        result[col] = result[col].clip(Q1 - 1.5 * (Q3 - Q1), Q3 + 1.5 * (Q3 - Q1))
    cols = num[:5]
    n    = len(cols)
    fig, axes = plt.subplots(1, n, figsize=_figsize(), dpi=GRAPH_DPI)
    if n == 1:
        axes = [axes]
    for ax, col in zip(axes, cols):
        data = result[col].dropna().values
        if len(data) == 0:
            continue
        bp = ax.boxplot(data, patch_artist=True, widths=0.5,
                        medianprops=dict(color="red", linewidth=2),
                        whiskerprops=dict(color="darkgreen"),
                        capprops=dict(color="darkgreen"))
        bp["boxes"][0].set_facecolor("mediumseagreen")
        bp["boxes"][0].set_alpha(0.75)
        ax.set_title(col, fontsize=max(7, 10 - n), fontweight="bold")
        ax.tick_params(labelbottom=False)
    fig.suptitle("After Outlier Capping (Winsorization)", fontweight="bold", fontsize=10)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return result, fig

# DATA INTEGRATION

def _di_schema_matching(df):
    result = df.copy()
    result.columns = (result.columns.str.strip()
                      .str.lower()
                      .str.replace(r"[^a-z0-9]+", "_", regex=True)
                      .str.strip("_"))
    cols    = result.columns.tolist()
    lengths = [len(c) for c in cols]
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    y_pos   = range(len(cols))
    ax.barh(list(y_pos), lengths, color="cornflowerblue", edgecolor="black")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(cols, fontsize=max(6, 10 - len(cols) // 5))
    for yp, val in zip(y_pos, lengths):
        ax.text(val + 0.1, yp, str(val), va="center", fontsize=8)
    ax.set_title("Column Names After Schema Standardisation")
    ax.set_xlabel("Column name length (chars)")
    plt.tight_layout()
    return result, fig

def _di_entity_resolution(df):
    obj = df.select_dtypes(include="object").columns.tolist()[:2]
    if not obj:
        return df, _empty_fig("No text/categorical columns found for entity resolution")
    dups = df.duplicated(subset=obj, keep=False).sum()
    vals = [len(df) - dups, dups]
    fig, ax = plt.subplots(figsize=_figsize(0.45), dpi=GRAPH_DPI)
    bars = ax.bar(["Unique", "Duplicate"], vals,
                  color=["mediumseagreen", "tomato"], edgecolor="black", width=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(1, len(df) * 0.01),
                str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Entity Resolution\nColumns: {obj}")
    ax.set_ylabel("Records")
    ax.set_ylim(0, max(len(df) * 1.18, 5))
    plt.tight_layout()
    return df, fig

def _di_correlation_analysis(df):
    num = df.select_dtypes(include="number")
    if num.shape[1] < 2:
        return df, _empty_fig("Correlation requires at least 2 numeric columns")
    num  = num.iloc[:, :12]
    corr = num.corr().fillna(0)
    n    = len(corr)
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    cax = ax.imshow(corr.values, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    fs_tick = max(5, 9 - n // 2)
    fs_ann  = max(4, 7 - n // 3)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=fs_tick)
    ax.set_yticklabels(corr.columns, fontsize=fs_tick)
    if n <= 10:
        for i in range(n):
            for j in range(n):
                val   = corr.values[i, j]
                color = "white" if abs(val) > 0.65 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=fs_ann, color=color)
    ax.set_title("Correlation Matrix")
    plt.tight_layout()
    return df, fig

def _di_conflict_resolution(df):
    result    = df.copy()
    date_cols = [c for c in result.columns
                 if any(k in c.lower() for k in ["date", "year", "time"])]
    for col in date_cols:
        try:
            result[col] = pd.to_datetime(result[col], errors="coerce")
        except Exception:
            pass
    before  = len(result)
    result  = result.dropna(subset=date_cols) if date_cols else result
    removed = before - len(result)
    vals    = [len(result), removed]
    fig, ax = plt.subplots(figsize=_figsize(0.45), dpi=GRAPH_DPI)
    bars = ax.bar(["Valid", "Removed"], vals,
                  color=["mediumseagreen", "tomato"], edgecolor="black", width=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(1, before * 0.01),
                str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Conflict Resolution (Date / Time Validity)")
    ax.set_ylabel("Records")

    ax.set_ylim(0, max(before * 1.18, 5))
    plt.tight_layout()
    return result, fig

# DATA TRANSFORMATION

def _dt_minmax(df):
    result = df.copy()
    num = result.select_dtypes(include="number").columns.tolist()
    if not num:
        return result, _empty_fig("No numeric columns available to normalize")

    had_nan = result[num].isna().any().any()
    result[num] = result[num].fillna(result[num].median())
    result[num] = MinMaxScaler().fit_transform(result[num])

    show       = num[:6]
    valid_cols = []
    data_list  = []
    for c in show:
        d = result[c].dropna().values
        if len(d) > 0:
            valid_cols.append(c)
            data_list.append(d)

    if not data_list:
        return result, _empty_fig("All numeric data is missing")

    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    bp = ax.boxplot(data_list, patch_artist=True, widths=0.5,
                    medianprops=dict(color="red", linewidth=2))
    cmap = plt.cm.Set2(np.linspace(0, 1, len(valid_cols)))
    for patch, color in zip(bp["boxes"], cmap):
        patch.set_facecolor(color); patch.set_alpha(0.85)
    ax.set_xticks(range(1, len(valid_cols) + 1))
    ax.set_xticklabels(valid_cols, rotation=30, ha="right",
                       fontsize=max(7, 10 - len(valid_cols)))
    note = " (NaN filled with median before scaling)" if had_nan else ""
    ax.set_title(f"Min-Max Normalization (range 0–1){note}")
    ax.set_ylabel("Normalized Value")
    plt.tight_layout()
    return result, fig

def _dt_zscore(df):
    result = df.copy()
    num = result.select_dtypes(include="number").columns.tolist()
    if not num:
        return result, _empty_fig("No numeric columns available to standardize")

    had_nan = result[num].isna().any().any()
    result[num] = result[num].fillna(result[num].median())
    result[num] = StandardScaler().fit_transform(result[num])

    show       = num[:6]
    valid_cols = []
    data_list  = []
    for c in show:
        d = result[c].dropna().values
        if len(d) > 0:
            valid_cols.append(c)
            data_list.append(d)

    if not data_list:
        return result, _empty_fig("All numeric data is missing")

    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    bp = ax.boxplot(data_list, patch_artist=True, widths=0.5,
                    medianprops=dict(color="red", linewidth=2))
    cmap = plt.cm.Set1(np.linspace(0, 1, len(valid_cols)))
    for patch, color in zip(bp["boxes"], cmap):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(valid_cols) + 1))
    ax.set_xticklabels(valid_cols, rotation=30, ha="right",
                       fontsize=max(7, 10 - len(valid_cols)))
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    note = " (NaN filled with median before scaling)" if had_nan else ""
    ax.set_title(f"Z-Score Normalization (mean≈0, std≈1){note}")
    ax.set_ylabel("Standardized Value")
    plt.tight_layout()
    return result, fig

def _dt_log(df):
    result = df.copy()
    num = result.select_dtypes(include='number').columns.tolist()
    if not num:
        return result, _empty_fig("No numeric columns available for Log Transform")

    before, after, valid_show = [], [], []
    show = num[:6]

    for col in show:
        valid_data = result[col].dropna()
        if valid_data.empty:
            continue
        skew_before = valid_data.skew()

        if pd.isna(skew_before):
            continue
        valid_show.append(col)
        before.append(skew_before)
        shifted = (result[col] - result[col].min()
                   if result[col].min() <= 0 else result[col])
        result[col] = np.log1p(shifted)
        skew_after = result[col].dropna().skew()
        after.append(skew_after if not pd.isna(skew_after) else 0.0)

    if not valid_show:
        return result, _empty_fig("All numeric data is missing or constant")

    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    x = np.arange(len(valid_show))
    ax.bar(x - 0.2, before, 0.4, label='Before', color="steelblue",  edgecolor="black")
    ax.bar(x + 0.2, after,  0.4, label='After',  color="mediumseagreen", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(valid_show, rotation=30, ha='right',
                       fontsize=max(7, 10 - len(valid_show)))
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_ylabel("Skewness")
    ax.legend()
    ax.set_title('Skewness Before vs After Log Transform')
    fig.tight_layout()
    return result, fig

def _dt_label_encoding(df):
    result = df.copy()
    cat = result.select_dtypes(include="object").columns.tolist()
    if not cat:
        return result, _empty_fig("No categorical columns available to encode")
    le = LabelEncoder()
    for col in cat:
        result[col] = le.fit_transform(result[col].astype(str))
    vc = result[cat[0]].value_counts().head(10)
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    ax.bar(vc.index.astype(str), vc.values, color="orchid", edgecolor="black")
    ax.set_title(f"Label Encoded — {cat[0]}")
    ax.set_xlabel("Encoded Value"); ax.set_ylabel("Count")
    plt.tight_layout()
    return result, fig

def _dt_aggregation(df):
    num = df.select_dtypes(include="number").columns.tolist()
    cat = df.select_dtypes(include="object").columns.tolist()
    if not num:
        return df, _empty_fig("No numeric columns available to aggregate")

    if cat:
        agg = df.groupby(cat[0])[num[0]].mean().reset_index()
        if agg.empty:
            return df, _empty_fig("Aggregation failed due to missing data")
        fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
        top = agg.head(10)
        ax.bar(top[cat[0]].astype(str), top[num[0]],
               color="steelblue", edgecolor="black")
        ax.set_title(f"Mean {num[0]} by {cat[0]}")
        ax.set_xlabel(cat[0]); ax.set_ylabel(f"Mean {num[0]}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        return agg, fig
    else:
        agg = df[num].agg(["mean", "median", "std"]).T.reset_index()
        if agg.empty:
            return df, _empty_fig("Aggregation failed due to missing data")
        fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)

        name_col = agg.columns[0]
        ax.bar(agg[name_col][:8], agg["mean"][:8],
               color="steelblue", edgecolor="black")
        ax.set_title("Column Means (Aggregation)"); ax.set_ylabel("Mean")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        return agg, fig

# DATA REDUCTION

def _dr_variance_threshold(df):
    num = df.select_dtypes(include="number")
    if num.empty or num.shape[1] < 2:
        return df, _empty_fig("Requires at least 2 numeric columns")
    if num.isna().any().any():
        return df, _empty_fig("Variance Threshold requires complete data.\n"
                               "Please run 'Handle Missing' first.")

    scaled    = MinMaxScaler().fit_transform(num)
    sel       = VarianceThreshold(threshold=0.01)
    sel.fit(scaled)
    variances = pd.Series(sel.variances_, index=num.columns)
    removed   = num.columns[~sel.get_support()].tolist()
    selected  = num.columns[sel.get_support()].tolist()
    obj       = df.select_dtypes(include="object").columns.tolist()
    result    = df[selected + obj]
    col_names = variances.index.tolist()
    x_pos     = list(range(len(col_names)))
    colors    = ["tomato" if c in removed else "mediumseagreen" for c in col_names]
    fig, ax   = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    ax.bar(x_pos, variances.values, color=colors, edgecolor="black")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(col_names, rotation=45, ha="right",
                       fontsize=max(6, 10 - len(col_names) // 3))
    ax.axhline(0.01, color="black", linestyle="--", linewidth=1.5,
               label="Threshold = 0.01")
    ax.set_title("Variance Threshold  (red = removed,  green = kept)")
    ax.set_ylabel("Variance (after MinMax scaling)")
    ax.legend()
    plt.tight_layout()
    return result, fig

def _dr_pca(df):
    num = safe_numeric(df)
    if num.empty or num.shape[1] < 2:
        return df, _empty_fig("PCA requires at least 2 numeric columns")
    if num.isna().any().any():
        return df, _empty_fig("PCA requires complete data.\n"
                               "Please run 'Handle Missing' first.")

    scaled = StandardScaler().fit_transform(num)
    pca    = PCA()
    pca.fit(scaled)
    ev  = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    n95 = int(np.argmax(cum >= 0.95)) + 1
    X   = PCA(n_components=n95).fit_transform(scaled)
    result = pd.DataFrame(X, columns=[f'PC{i+1}' for i in range(n95)])

    fig, ax1 = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)

    x_vals = range(1, len(ev) + 1)
    ax1.bar(x_vals, ev * 100, color="steelblue", alpha=0.8,
            edgecolor="black", label="Individual variance %")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual Explained Variance (%)", color="steelblue")
    ax1.tick_params(axis='y', labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(x_vals, cum * 100, marker='o', color="darkorange",
             linewidth=2, markersize=5, label="Cumulative variance %")
    ax2.axhline(95, linestyle='--', color="crimson", linewidth=1.2,
                label="95 % threshold")
    ax2.set_ylabel("Cumulative Explained Variance (%)", color="darkorange")
    ax2.tick_params(axis='y', labelcolor="darkorange")
    ax2.set_ylim(0, 110)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               loc="center right", fontsize=8)

    ax1.set_title(f"PCA Scree Plot  —  {n95} component(s) explain ≥ 95 % variance")
    fig.tight_layout()
    return result, fig

def _dr_random_sampling(df):
    n      = min(200, len(df))
    result = df.sample(n=n, random_state=42)
    vals   = [len(df), n]
    fig, ax = plt.subplots(figsize=_figsize(0.45), dpi=GRAPH_DPI)
    bars = ax.bar(["Full Dataset", f"Random Sample\n(n={n})"], vals,
                  color=["steelblue", "orange"], edgecolor="black", width=0.4)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(1, len(df) * 0.01),
                str(val), ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Random Sampling")
    ax.set_ylabel("Row Count")
    ax.set_ylim(0, max(len(df) * 1.18, 5))
    plt.tight_layout()
    return result, fig

def _dr_stratified_sampling(df):
    cat = df.select_dtypes(include='object').columns.tolist()
    if not cat:
        return df, _empty_fig("No categorical columns available for stratification")
    col = cat[0]

    sampler = lambda x: x.sample(max(1, int(len(x) * 0.3)), random_state=42)
    try:
        result = (df.groupby(col, group_keys=False)
                    .apply(sampler, include_groups=False)
                    .reset_index(drop=True))
    except TypeError:
        # Older pandas that don't support include_groups parameter
        result = (df.groupby(col, group_keys=False)
                    .apply(sampler)
                    .reset_index(drop=True))

    if col not in result.columns:
        result = result.join(df[[col]].loc[result.index])

    counts = result[col].value_counts().head(10)
    fig, ax = plt.subplots(figsize=_figsize(), dpi=GRAPH_DPI)
    ax.bar(counts.index.astype(str), counts.values,
           color="cornflowerblue", edgecolor="black")
    ax.set_title(f'Stratified Sample (30 %) — {col}')
    ax.set_xlabel(col); ax.set_ylabel("Count")
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()
    return result, fig

def save_file(win):
    df = _state[win].get("df")
    if df is None:
        messagebox.showwarning("No Data", "No data to save.", parent=win)
        return
    path = filedialog.asksaveasfilename(
        parent=win, title="Save File",
        defaultextension=".csv",
        filetypes=[("CSV File", "*.csv"), ("Excel File", "*.xlsx")])
    if not path:
        return
    try:
        if path.endswith(".xlsx"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False)
        messagebox.showinfo("Saved", f"File saved:\n{path}", parent=win)
    except Exception as e:
        messagebox.showerror("Save Error", str(e), parent=win)

def add_sidebar(win, sidebar_buttons):
    _state[win] = {"df": None}
    win.protocol("WM_DELETE_WINDOW", lambda: _clear_state(win))

    sidebar = tk.Frame(win, width=SIDEBAR_W, bg="darkgrey", relief="solid")
    sidebar.pack(side="left", fill="y")
    sidebar.pack_propagate(False)

    file_label = tk.Label(sidebar, text="No file selected",
                          fg="black", bg="white",
                          wraplength=int(w * 0.14),
                          font=("Arial", font1, "bold"))
    file_label.pack(pady=int(h * 0.02))

    right_frame = tk.Frame(win, bg="#d0d0d0")
    right_frame.pack(side="left", fill="both", expand=True)

    fvf = tk.Frame(right_frame, bg="white", relief="solid", bd=1,
                   height=FILE_VIEW_H)
    fvf.pack(fill="x", padx=PAD_GX, pady=(PAD_GX, PAD_GY))
    fvf.pack_propagate(False)

    ph_label = tk.Label(fvf, text="File Preview", bg="white", fg="grey",
                        font=("Arial", font1, "bold"))
    ph_label.pack(expand=True)

    gf = tk.Frame(right_frame, bg="white", relief="solid", bd=1)
    gf.pack(fill="both", expand=True, padx=PAD_GX, pady=(PAD_GY, PAD_GX))

    graph_canvas = tk.Canvas(gf, bg="white", highlightthickness=0)
    graph_canvas.pack(fill="both", expand=True)
    graph_canvas.create_text(0, 0, text="Data Visualization",
                             font=("Arial", font1, "bold"),
                             fill="grey", tags="txt")
    graph_canvas.bind("<Configure>",
                      lambda e: graph_canvas.coords("txt", e.width / 2, e.height / 2))

    def choose_file():
        path = filedialog.askopenfilename(
            parent=win, title="Select File",
            filetypes=[("CSV Files", "*.csv"), ("Excel Files", "*.xlsx")])
        if not path:
            return
        try:
            df = (pd.read_csv(path, encoding="latin1")
                  if path.endswith(".csv") else pd.read_excel(path))
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=win)
            return
        file_label.config(text=path)
        _state[win]["df"] = df
        ph_label.pack_forget()
        render_table(df, fvf)
        overview_graph(df, gf, "Raw Data — Overview")

    tk.Button(sidebar, text="Add File", command=choose_file,
              font=("Arial", font2, "bold"), width=BTN_W).pack(pady=PAD_B)

    for label, fn in sidebar_buttons:
        tk.Button(sidebar, text=label, width=BTN_W, font=("Arial", font2, "bold"),
                  command=lambda f=fn: run_technique(f, win, fvf, gf)
                  ).pack(pady=PAD_B)

    def show_viz():
        df = _state[win].get("df")
        if df is None:
            messagebox.showwarning("No File", "Please load a file first.", parent=win)
            return
        overview_graph(df, gf, "Data Visualization")

    tk.Button(sidebar, text="Data Visualization", width=BTN_W,
              font=("Arial", font2, "bold"), bg="#4a90d9", fg="white",
              command=show_viz).pack(pady=PAD_B)

    tk.Button(sidebar, text="Save File", width=BTN_W,
              font=("Arial", font2, "bold"), bg="#2ecc71", fg="white",
              command=lambda: save_file(win)).pack(pady=PAD_B)

def open_window(title):
    s = tk.Toplevel(background)
    s.title(title)
    s.update_idletasks()
    sw = s.winfo_screenwidth()
    sh = s.winfo_screenheight()
    cx = (sw - w) // 2
    cy = (sh - h) // 2
    s.geometry(f"{w}x{h}+{cx}+{cy}")
    return s

def datacleaning():
    win = open_window("DATA CLEANING")
    add_sidebar(win, [
        ("Remove Duplicates",   _dc_remove_duplicates),
        ("Handle Missing",      _dc_handle_missing),
        ("Fix Inconsistencies", _dc_fix_inconsistencies),
        ("Outlier Detection",   _dc_outlier_detection),
        ("Outlier Capping",     _dc_outlier_capping),
    ])

def dataintegration():
    win = open_window("DATA INTEGRATION")
    add_sidebar(win, [
        ("Schema Matching",      _di_schema_matching),
        ("Entity Resolution",    _di_entity_resolution),
        ("Correlation Analysis", _di_correlation_analysis),
        ("Conflict Resolution",  _di_conflict_resolution),
    ])

def datatransformation():
    win = open_window("DATA TRANSFORMATION")
    add_sidebar(win, [
        ("Min-Max Normalize", _dt_minmax),
        ("Z-Score Normalize", _dt_zscore),
        ("Log Transform",     _dt_log),
        ("Label Encoding",    _dt_label_encoding),
        ("Aggregation",       _dt_aggregation),
    ])

def datareduction():
    win = open_window("DATA REDUCTION")
    add_sidebar(win, [
        ("Variance Threshold",  _dr_variance_threshold),
        ("PCA",                 _dr_pca),
        ("Random Sampling",     _dr_random_sampling),
        ("Stratified Sampling", _dr_stratified_sampling),
    ])

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def load_photo(path, size=None, popup=False):
    try:
        img = Image.open(ASSETS_DIR / path)
        if size:
            try:
                resample_filter = Image.Resampling.LANCZOS
            except AttributeError:
                resample_filter = Image.LANCZOS
            img = img.resize(size, resample_filter)
        return ImageTk.PhotoImage(img)
    except FileNotFoundError:
        if popup:
            messagebox.showerror("Error", f"{path} missing")
        else:
            print(f"{path} missing")
        return None

icon = load_photo("icon.png", popup=False)
if icon:
    background.iconphoto(True, icon)

resized_img = load_photo("datapreprocessing.png", (width, height), popup=True)
background_label = tk.Label(background, image=resized_img)
background_label.place(x=0, y=0, relwidth=1, relheight=1)
background_label.b_image = resized_img

functions  = [datacleaning, dataintegration, datatransformation, datareduction]
labels     = ["Data Cleaning", "Data Integration", "Data Transformation", "Data Reduction"]
images     = ["datacleaning.png", "dataintegration.png",
              "datatransformation.png", "datareduction.png"]
image_refs = []

if width > height:
    title_box_w = int(width * 0.14);  title_box_h = int(height * 0.034)
    pad_x       = int(width * 0.043); pad_y       = int(height * 0.247)
    menu_box_w  = int(width * 0.162); menu_box_h  = int(height * 0.40)
    about_box_w = int(width * 0.078); about_box_h = int(height * 0.019)
else:
    title_box_w = int(width * 0.25);  title_box_h = int(height * 0.019)
    pad_x       = int(width * 0.3);   pad_y       = int(height * 0.019)
    menu_box_w  = int(width * 0.4);   menu_box_h  = int(height * 0.162)
    about_box_w = int(width * 0.023); about_box_h = int(height * 0.010)

title_box = tk.Frame(background_label, width=title_box_w, height=title_box_h,
                     bg="black", relief="solid")
title_box.place(relx=0.5, rely=0, anchor="n")
tk.Label(title_box, text="DATA PREPROCESSING",
         font=("Arial", font1, "bold"), bd=1, relief="flat"
         ).pack(expand=True, fill="both")

for i in range(4):
    gx = 0; gy = i
    if width <= height:
        gx = i; gy = 0
    menu_box = tk.Frame(background_label, width=menu_box_w, height=menu_box_h,
                        bg="lightgray", relief="solid", bd=0)
    menu_box.grid(row=gx, column=gy, padx=pad_x, pady=pad_y)
    menu_box.pack_propagate(False)
    btn_img = load_photo(images[i], (menu_box_w, menu_box_h - 20), popup=False)
    image_refs.append(btn_img)
    if btn_img:
        tk.Button(menu_box, image=image_refs[i], text=labels[i],
                  bd=2, font=("Arial", font1, "bold"),
                  compound="top", command=functions[i],
                  relief="flat", overrelief="raised"
                  ).pack(fill="both", expand=True)

if __name__ == "__main__":
    main()