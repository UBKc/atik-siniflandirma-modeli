# statik int8 modelin dogrulugu islemciye gore degisiyor mu diye bakiyorum
# varsayilan ayarlarla ve grafik optimizasyonlari kapaliyken ayni test kumesi
# kullanim (repo klasorunden): python optimizasyon/int8_islemci.py
import json
import platform
from pathlib import Path

import onnxruntime as ort

from onnx_karsilastir import CIKTI, TEST, on_isle

SEVIYE = {"varsayilan": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
          "optimizasyon kapali": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}

if __name__ == "__main__":
    dosyalar = sorted(TEST.glob("*/*.jpg"))
    siniflar = sorted({f.parent.name for f in dosyalar})
    goruntuler = [on_isle(f) for f in dosyalar]
    sonuc = {"islemci": platform.processor(), "onnxruntime": ort.__version__, "test_goruntusu": len(dosyalar)}
    for ad, seviye in SEVIYE.items():
        secenek = ort.SessionOptions()
        secenek.graph_optimization_level = seviye
        oturum = ort.InferenceSession(str(CIKTI / "atik_int8_statik.onnx"), secenek, providers=["CPUExecutionProvider"])
        giris = oturum.get_inputs()[0].name
        dogru = sum(siniflar[int(oturum.run(None, {giris: x})[0].argmax())] == f.parent.name
                    for x, f in zip(goruntuler, dosyalar))
        sonuc[ad] = {"dogru": dogru, "dogruluk": round(dogru / len(dosyalar), 4)}
    Path("optimizasyon/int8_islemci.json").write_text(json.dumps(sonuc, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, indent=2))
