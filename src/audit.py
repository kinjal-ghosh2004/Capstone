import json
import os
import re
import pandas as pd


def _detect_script_and_lang(texts, dir_rel, filename):
    sample = " ".join(str(t) for t in texts[:200] if t is not None)
    has_latin = bool(re.search(r"[A-Za-z]", sample))
    has_indic = bool(re.search(r"[\u0600-\u06FF\u0900-\u0DFF\uABC0-\uABFF]", sample))
    if has_latin and has_indic:
        script = "Mixed (Latin + Indic)"
    elif has_indic:
        script = "Indic Native Script"
    elif has_latin:
        script = "Roman/Latin"
    else:
        script = "Unknown"

    lower_path = f"{dir_rel}/{filename}".lower()
    if "thar" in lower_path:
        lang = "hi-en (Code-Mixed)"
    elif "kannada" in lower_path:
        lang = "kn-en (Code-Mixed)"
    elif "malayalam" in lower_path or "mal_" in lower_path:
        lang = "ml-en (Code-Mixed)"
    elif "tamil" in lower_path:
        lang = "ta-en (Code-Mixed)"
    elif "olid" in lower_path:
        lang = "en"
    elif "hinglish" in lower_path:
        lang = "hi-en (Lexicon)"
    elif "indicsentiment" in lower_path:
        lang = os.path.splitext(filename)[0]
    else:
        lang = "Mixed/Unknown"
    return lang, script


def _infer_split(dir_rel, filename):
    tokens = set(re.split(r"[/\\._\-\s]+", f"{dir_rel}/{filename}".lower()))
    if "validation" in tokens or "val" in tokens or "dev" in tokens:
        return "validation" if ("validation" in tokens or "val" in tokens) else "dev"
    if "test" in tokens or "testset" in tokens:
        return "test"
    if "train" in tokens:
        return "train"
    return "single_file"


def _read_tabular(filepath, ext):
    sep = "\t" if ext == ".tsv" else ","
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(filepath, sep=sep, on_bad_lines="skip", engine="python", encoding=enc)
            if len(df.columns) <= 1 and ext == ".csv":
                df = pd.read_csv(filepath, sep="\t", header=None, on_bad_lines="skip", engine="python", encoding=enc)
            df = df.dropna(axis=1, how="all")
            return df
        except Exception:
            continue
    return pd.DataFrame()


def analyze_file(filepath, datasets_dir):
    ext = os.path.splitext(filepath)[1].lower()
    rel_dir = os.path.relpath(os.path.dirname(filepath), datasets_dir)
    filename = os.path.basename(filepath)

    metadata = {
        "Directory": rel_dir,
        "File": filename,
        "Format": ext,
        "Samples": 0,
        "Columns": "",
        "Text_Column": "",
        "Label_Column": "",
        "Language": "",
        "Script": "",
        "Split": _infer_split(rel_dir, filename),
        "Label_Definitions": "",
        "Class_Distribution": "",
        "Missing_Values": 0,
        "Duplicate_Samples": 0,
        "Avg_Length": 0.0,
        "Max_Length": 0,
    }

    try:
        if ext in [".csv", ".tsv"]:
            df = _read_tabular(filepath, ext)
            if df.empty:
                return metadata

            metadata["Samples"] = int(len(df))
            metadata["Columns"] = ", ".join(str(c) for c in df.columns)
            metadata["Missing_Values"] = int(df.isna().sum().sum())

            # Identify text and label columns robustly
            text_col = None
            label_col = None
            for col in df.columns:
                cname = str(col).lower()
                if cname in ("comment", "tweet", "text", "indic review", "0") and text_col is None:
                    text_col = col
                elif cname in ("subtask1", "subtask_a", "label", "1") and label_col is None:
                    label_col = col

            if text_col is None or label_col is None:
                for col in df.columns:
                    if df[col].dtype == object:
                        avg_len = df[col].dropna().astype(str).str.len().mean()
                        if text_col is None and avg_len > 15:
                            text_col = col
                        elif label_col is None and df[col].nunique(dropna=True) < 25:
                            label_col = col

            if text_col is None and len(df.columns) > 0:
                text_col = df.columns[0]
            if label_col is None and len(df.columns) > 1:
                label_col = df.columns[1]

            metadata["Text_Column"] = str(text_col) if text_col is not None else ""
            metadata["Label_Column"] = str(label_col) if label_col is not None else ""

            if text_col is not None and text_col in df.columns:
                texts = df[text_col].dropna().astype(str)
                lens = texts.str.len()
                metadata["Avg_Length"] = round(float(lens.mean()), 2) if len(lens) > 0 else 0.0
                metadata["Max_Length"] = int(lens.max()) if len(lens) > 0 else 0
                metadata["Duplicate_Samples"] = int(texts.duplicated().sum())
                lang, script = _detect_script_and_lang(texts.tolist(), rel_dir, filename)
                metadata["Language"] = lang
                metadata["Script"] = script

            if label_col is not None and label_col in df.columns:
                vc = df[label_col].dropna().astype(str).value_counts()
                if len(vc) <= 20:
                    metadata["Label_Definitions"] = ", ".join(vc.index.tolist())
                    metadata["Class_Distribution"] = json.dumps(vc.to_dict(), ensure_ascii=False)
                else:
                    metadata["Label_Definitions"] = f"{len(vc)} unique values (non-categorical)"

        elif ext == ".json":
            with open(filepath, "r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            metadata["Samples"] = len(lines)
            if lines:
                records = []
                for ln in lines:
                    try:
                        records.append(json.loads(ln))
                    except Exception:
                        pass
                if records and isinstance(records[0], dict):
                    df = pd.DataFrame(records)
                    metadata["Columns"] = ", ".join(str(c) for c in df.columns)
                    metadata["Missing_Values"] = int(df.isna().sum().sum())
                    text_col = "INDIC REVIEW" if "INDIC REVIEW" in df.columns else ("text" if "text" in df.columns else df.columns[0])
                    label_col = "LABEL" if "LABEL" in df.columns else ("label" if "label" in df.columns else None)
                    metadata["Text_Column"] = str(text_col)
                    metadata["Label_Column"] = str(label_col) if label_col else ""

                    texts = df[text_col].dropna().astype(str)
                    lens = texts.str.len()
                    metadata["Avg_Length"] = round(float(lens.mean()), 2) if len(lens) > 0 else 0.0
                    metadata["Max_Length"] = int(lens.max()) if len(lens) > 0 else 0
                    metadata["Duplicate_Samples"] = int(texts.duplicated().sum())
                    lang, script = _detect_script_and_lang(texts.tolist(), rel_dir, filename)
                    metadata["Language"] = lang
                    metadata["Script"] = script

                    if label_col and label_col in df.columns:
                        vc = df[label_col].fillna("MISSING").astype(str).value_counts()
                        metadata["Label_Definitions"] = ", ".join(vc.index.tolist())
                        metadata["Class_Distribution"] = json.dumps(vc.to_dict(), ensure_ascii=False)
    except Exception as e:
        print(f"Error processing {filepath}: {e}")

    return metadata


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    datasets_dir = os.path.join(base_dir, "Datasets")
    skip_dirs = {".cache", "pretraining", "pretraining_adapted", "processed", "code", "azure_ml", "docs", "ml models", "rnn models", "transformer models"}

    results = []
    for root, dirs, files in os.walk(datasets_dir):
        dirs[:] = [d for d in dirs if d.lower() not in skip_dirs]
        for f in sorted(files):
            if f.lower().endswith((".csv", ".tsv", ".json")):
                res = analyze_file(os.path.join(root, f), datasets_dir)
                results.append(res)

    df_res = pd.DataFrame(results)
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dataset_audit.csv")
    df_res.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Audit complete. Processed {len(df_res)} dataset files -> {out_path}")


if __name__ == "__main__":
    main()
