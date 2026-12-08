# دليل ربط Google Colab عبر الـ CLI وربط TomTom Traffic API

## 1. تشغيل والتدريب على Google Colab عبر `colab` CLI

أداة `google-colab-cli` مثبّتة ومربوطة بحسابك، ويمكنك تشغيل الدفاتر ورفع ملفات **قصبة إربد** مباشرة من سطر الأوامر دون الحاجة لرفع يدوي عبر المتصفح.

### أ. التشغيل التلقائي بأمر واحد (موصى به)
يقوم السكربت [colab_run_pipeline.py](../scripts/colab_run_pipeline.py) بإنشاء الجلسة (يطلب `T4` GPU وينتقل تلقائياً إلى CPU إذا لم تتوفر حصة GPU)، رفع الملفات الثلاثة إلى `/content/`، تشغيل الدفتر وحفظ مخرجاته محلياً في `notebooks/01_kaggle_colab_fedstgnn_starter_output.ipynb`، ثم إيقاف الجلسة تلقائياً:

```powershell
python scripts/colab_run_pipeline.py --session irbid-fedtwin --gpu T4
```

ولإبقاء الجلسة مفتوحة بعد التنفيذ للمتابعة أو فتحها بالمتصفح:
```powershell
python scripts/colab_run_pipeline.py --session irbid-fedtwin --gpu T4 --keep
colab url -s irbid-fedtwin --open
colab stop -s irbid-fedtwin   # أوقفها دائماً عند الانتهاء
```

### ب. أوامر `colab` CLI الأساسية يدوياً
```powershell
colab sessions                                      # عرض الجلسات النشطة
colab new -s irbid-fedtwin --gpu T4                 # إنشاء جلسة ببطاقة T4 (أو بدون --gpu لـ CPU)
colab upload -s irbid-fedtwin data/processed/irbid_qasabah_fedgraph.npz /content/irbid_qasabah_fedgraph.npz
colab upload -s irbid-fedtwin data/processed/irbid_qasabah_metadata.json /content/irbid_qasabah_metadata.json
colab upload -s irbid-fedtwin data/processed/irbid_qasabah_traffic_timeseries.npz /content/irbid_qasabah_traffic_timeseries.npz
colab exec -s irbid-fedtwin -f notebooks/01_kaggle_colab_fedstgnn_starter.ipynb
colab stop -s irbid-fedtwin                         # إيقاف الجلسة ومنع استهلاك الموارد
```

---

## 2. خطوات ربط TomTom Traffic API لجمع السرعات الحقيقية من إربد

لجمع قياسات سرعة حقيقية من الشوارع الـ 18 المحددة في [traffic_probes.json](../configs/traffic_probes.json):

### الخطوة 1: الحصول على مفتاح API مجاني
1. سجّل حساباً مجانياً على بوابة مطوري TomTom: `https://developer.tomtom.com/`
2. من لوحة التحكم (**Dashboard** -> **My Apps**)، أنشئ تطبيقاً جديداً وتأكد من تفعيل خدمة **Traffic API**.
3. انسخ قيمة **API Key**.
*(ملاحظة: سحب 18 نقطة رصد كل 15 دقيقة يستهلك **1,728 طلب/يوم** فقط، وهو ضمن الخطة المجانية البالغة **2,500 طلب/يوم**).*

### الخطوة 2: إعداد ملف `.env`
انسخ قالب [.env.example](../.env.example) إلى ملف `.env` في جذر المشروع:
```powershell
Copy-Item .env.example .env
```
ثم افتح `.env` وضع مفتاحك الفعلي:
```ini
TOMTOM_API_KEY=ضع_مفتاح_TomTom_الحقيقي_هنا
```

### الخطوة 3: تجربة السحب ومعايرة التوأم الرقمي (عبر TomTom Orbis Routing API v2)
1. **اختبار لقطة حية واحدة فورية (18 طلباً فقط):**
   ```powershell
   python src/phase2_digital_twin/collect_real_traffic.py --provider tomtom --once
   ```
   سيُنشئ الملف `data/raw/real_traffic_samples.csv` ويسجل السرعة الحالية، السرعة الحرة، نسبة الازدحام، وزمن العبور لكل مقطع رصد عبر خدمة **TomTom Orbis Routing v2** (`traffic=live`).
2. **سحب ملف يومي كامل لـ 24 ساعة دفعة واحدة (432 طلباً) لمعايرة SUMO فوراً:**
   ```powershell
   python src/phase2_digital_twin/collect_real_traffic.py --provider tomtom --diurnal-profile-date 2026-12-07
   ```
   ويُحفظ في `data/raw/tomtom_orbis_diurnal_profile.csv`.
3. **السحب المستمر كل 15 دقيقة لمدة 24 ساعة (أو عدة أيام):**
   ```powershell
   python src/phase2_digital_twin/collect_real_traffic.py --provider tomtom --interval-min 15 --duration-hours 24
   ```
4. **معايرة SUMO تلقائياً بالبيانات الحقيقية:**
   ```powershell
   python src/phase2_digital_twin/calibrate_demand.py --mode real --real-csv data/raw/real_traffic_samples.csv --auto-tune
   ```
