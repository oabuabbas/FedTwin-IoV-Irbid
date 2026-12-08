# بروتوكول جمع البيانات الواقعية والمعايرة (Phase 2 — Data Anchoring & SUMO Calibration)

لضمان قبول البحث في مجلات **Q1 / Q2**، لا يجوز أن تكون محاكاة التوأم الرقمي (`SUMO`) معزولة عن الواقع. يوضح هذا البروتوكول خطوات ربط محاكاة **قصبة إربد** ببيانات سرعات حقيقية.

---

## 1. نقاط الرصد الاستراتيجية (18 Traffic Probe Corridors)
يتم اختيار **18 مقطعاً شارعياً استراتيجياً** (3 نقاط رصد داخل كل منطقة من مناطق `RSU-0..RSU-5`) عبر السكربت [select_traffic_probes.py](../src/phase2_digital_twin/select_traffic_probes.py)، مع اشتراط:
* الأولوية للشوارع الرئيسية المسماة (`trunk`, `primary`, `secondary`) مثل: شارع الجامعة، الملك حسين، فلسطين، وصفي التل، الهاشمي، الملك عبدالله الثاني، القدس، والثورة العربية الكبرى.
* تباعد مكاني لا يقل عن **450 متراً** بين كل نقطتي رصد في نفس المنطقة لتغطية التباين المكاني داخل كل RSU.

---

## 2. جمع السرعات الحقيقية عبر API مجاني (14–28 يوماً)
* **المزود الموصى به:** `TomTom Traffic Flow Segment Data API v4` (الحد المجاني: **2,500 طلب/يوم**).
* **معدل السحب:** مرة كل **15 دقيقة** (96 لقطة يومياً × 18 نقطة رصد = **1,728 طلب/يوم** — مجاني 100%).
* **خطوات التفعيل:**
  1. أنشئ حساباً مجانياً على `developer.tomtom.com` واحصل على `TOMTOM_API_KEY`.
  2. انسخ `.env.example` إلى `.env` وضع المفتاح.
  3. لاختبار التنسيق دون استهلاك أي طلبات:
     ```bash
     python src/phase2_digital_twin/collect_real_traffic.py --dry-run
     ```
  4. لجمع لقطة واحدة أو تشغيل جدول سحب لمدة 24 ساعة:
     ```bash
     python src/phase2_digital_twin/collect_real_traffic.py --provider tomtom --once
     python src/phase2_digital_twin/collect_real_traffic.py --provider tomtom --interval-min 15 --duration-hours 24
     ```
* تُحفظ البيانات في `data/raw/real_traffic_samples.csv` (لا يتم اختلاق أو تزييف أي عينات API في غياب المفتاح).

---

## 3. المعايرة والتحقق (SUMO Calibration Protocol)
* تُبنى شبكة SUMO مطابقة 1-إلى-1 مع `irbid_qasabah_fedgraph.npz` (2,480 عقدة و3,241 وصلة موجهة).
* تُولَّد مصفوفة الأصل-الوجهة (OD Matrix) لـ **24 ساعة** تعكس الذروة الصباحية (07:00–09:30)، ذروة خروج الجامعات (13:00–15:30)، الذروة المسائية (17:30–20:30)، والليل.
* عند توفر بيانات API الحقيقية، يُشغَّل:
  ```bash
  python src/phase2_digital_twin/calibrate_demand.py --real-csv data/raw/real_traffic_samples.csv --auto-tune
  ```
* معيار القبول المعتمد للمحاكاة في الأوراق المحكمة: **$\text{MAPE} < 10\%\text{--}12\%$** بين سرعات SUMO والسرعات المرصودة على نقاط الفحص الـ 18.
