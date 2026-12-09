import sys, os, ast, importlib
print("Python:", sys.version.split()[0])
print("Folder:", os.getcwd())

print("\n1) Required files")
for f in ["app.py", "model.pkl", "features_v2.csv", "labels.csv"]:
    print(f"   {f:18s}", "OK" if os.path.exists(f) else "MISSING")

print("\n2) Packages")
for p in ["streamlit", "altair", "mne", "matplotlib", "sklearn", "joblib", "pandas", "numpy"]:
    try:
        m = importlib.import_module(p)
        print(f"   {p:12s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"   {p:12s} FAILED: {e}")

print("\n3) app.py")
try:
    src = open("app.py", encoding="utf-8").read()
    ast.parse(src)
    print("   syntax OK;", "NEW design" if "NeuroDetect" in src else "OLD design (no 'NeuroDetect')")
    print("   has CORE block:", "# ==== CORE START" in src)
except Exception as e:
    print("   PROBLEM:", e)

print("\n4) model.pkl")
try:
    import joblib
    b = joblib.load("model.pkl")
    print("   keys:", list(b.keys()))
    print("   subjects in oof:", len(b["oof"]), " features:", len(b["cols"]))
except Exception as e:
    print("   PROBLEM:", repr(e))