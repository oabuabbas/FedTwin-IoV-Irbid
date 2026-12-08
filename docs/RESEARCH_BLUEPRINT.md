# المخطط البحثي (Research Blueprint — Q1/Q2)
## العنوان المقترح
**FedTwin-IoV: Privacy-Preserving Boundary-Aware Federated Spatio-Temporal Graph Digital Twin for Traffic Forecasting and Predictive Eco-Routing in Sparse-Sensor Growing Cities**

*(دراسة تطبيقية مُعايَرة على مدينة إربد — قصبة إربد، الأردن)*

---

## 1. المجلات المستهدفة (Target Q1/Q2 Journals)
* **Q1 Tier:**
  * *IEEE Internet of Things Journal (IoT-J)*
  * *IEEE Transactions on Intelligent Transportation Systems (T-ITS)*
  * *Vehicular Communications* (Elsevier)
  * *Sustainable Cities and Society* (Elsevier)
* **Q1/Q2 Tier:**
  * *Applied Soft Computing* (Elsevier)
  * *IET Intelligent Transport Systems*
  * *IEEE Access*

---

## 2. الفجوة البحثية والمساهمات العلمية (Research Gap & Contributions)
تواجه المدن المتوسطة سريعة النمو (مثل **قصبة إربد**) ثلاث تحديات مترابطة لا تعالجها الأبحاث التقليدية المعتمدة على المدن الذكية عالية الحساسات:
1. **ندرة الحساسات الثابتة (Sparse Roadside Sensing):** غياب عدادات المرور والكاميرات الكثيفة على معظم المحاور، مما يجعل الاعتماد على بيانات المركبات المتصلة (**IoV / Floating Car Data**) ضرورة.
2. **معضلة الخصوصية وعرض النطاق (Privacy & Bandwidth Bottleneck):** إرسال مسارات GPS الخام لجميع المركبات إلى خادم مركزي ينتهك الخصوصية ويستهلك اتصال الشبكة.
3. **عدم التجانس المكاني وقطع الحدود في التعلم الاتحادي (Spatial Non-IID & Boundary Cut Problem):** عند تقسيم شبكة الطرق بين وحدات طرفية (**RSUs**)، تختلف أنماط المرور جذرياً بين المناطق (مثلاً: محيط جامعة اليرموك مقابل وسط البلد ومقابل المحاور الطبية)، كما أن الازدحام ينتقل عبر الحدود بين المناطق، فيفشل التجميع الاتحادي التقليدي (`FedAvg`) في التقاطه.

### المساهمات الأربع للورقة (4 Key Contributions):
1. **إطار توأم رقمي اتحادي (FedTwin-IoV Architecture):** دمج التعلم الاتحادي البياني مع التوأم الرقمي المعاير ببيانات حقيقية لمدينة ذات بنية حساسات محدودة (قصبة إربد).
2. **تقسيم مكاني مترابط لوحدات RSU (`Contiguous RSU Graph Partitioning`):** خوارزمية تقسيم تحافظ على ترابط الشبكة الفرعية لكل منطقة وتحدد المواقع المثلى لوحدات RSU بناءً على المركزية البينية (`Betweenness Centrality`).
3. **شبكة ST-GNN اتحادية واعية بالحدود (`Boundary-Aware Federated ST-GNN`):** تبادل تمثيلات مضغوطة للعُقد الحدودية $B_k$ مع تجميع اتحادي موزون مكانياً (`Spatial-Weighted Aggregation`) لمعالجة التباين المكاني دون مشاركة بيانات GPS الخام.
4. **محرك توجيه أخضر تنبؤي (`Digital Twin Predictive Eco-Routing`):** استخدام مخرجات التنبؤ لتوجيه مركبات IoV مسبقاً وفق دالة تكلفة تجمع زمن الرحلة المتوقع وانبعاثات $\text{CO}_2$، مع تقييم الحساسية عند نسب انتشار IoV من $10\%$ إلى $100\%$.

---

## 3. المعمارية ذات الأربع طبقات (4-Layer System Architecture)

```text
[Layer 4: GIS Visual Analytics & Decision Support]
    ├── خرائط إربد المرجعية، مناطق RSU، وخرائط الاختناقات (GeoPandas / Folium / QGIS)
    └── خرائط حرارية مكانية-زمانية للسرعات والانبعاثات قبل وبعد التوجيه
                       ▲
[Layer 3: Cloud Digital Twin & Federated Aggregator]
    ├── Spatial-Weighted Federated Aggregation (تجميع أوزان RSU)
    └── Predictive Eco-Routing Engine (إعادة التوجيه المسبق للمركبات)
                       ▲  (Model Weights + Compressed Boundary Embeddings Only)
[Layer 2: Edge / RSU Federated Layer (K = 6 Contiguous Zones)]
    └── Local ST-GNN Training on V2I Floating Car Telemetry + Privacy Guard
                       ▲  (Local V2I Telemetry — No Raw GPS Uploaded to Cloud)
[Layer 1: Physical Urban Roads & IoV Simulation (SUMO Calibrated)]
    └── شبكة طرق قصبة إربد الحقيقية (OSM) + مركبات متصلة (IoV) + مركبات تقليدية
```

---

## 4. الصياغة الرياضية (Mathematical Formulation)

### أ. تمثيل شبكة الطرق والتقسيم الاتحادي
نمثل شبكة الشوارع الشريانية لقصبة إربد برسم بياني موجّه وموزون $G = (V, E, W)$ حيث $|V| = N$ عدد التقاطعات/العقد، و$|E|$ عدد المقاطع الشارعية، وتحتوي كل وصلة $e=(u,v)$ على الطول $l_{uv}$ والسرعة القصوى $v^{\max}_{uv}$ وزمن العبور الحر $\tau^{0}_{uv}$.

يتم تقسيم $V$ إلى $K = 6$ مناطق RSU مترابطة مكانياً $\{G_k = (V_k, E_k)\}_{k=1}^K$ بحيث:
$$V = \bigcup_{k=1}^{K} V_k, \quad V_i \cap V_j = \emptyset \ (i \neq j)$$

تُعرّف **مجموعة الوصلات العابرة للحدود** للمنطقة $k$ و**مجموعة العقد الحدودية** $B_k \subseteq V_k$ كالتالي:
$$E^{\text{cross}}_k = \{(u,v) \in E \mid u \in V_k, v \notin V_k\} \cup \{(u,v) \in E \mid u \notin V_k, v \in V_k\}$$
$$B_k = \{u \in V_k \mid \exists v \notin V_k : (u,v) \in E \text{ or } (v,u) \in E\}$$

### ب. التنبؤ المكاني-الزماني الاتحادي الواعي بالحدود
عند الخطوة الزمنية $t$، تمتلك كل منطقة حالة مرورية محلية $X_k^{(t)} \in \mathbb{R}^{|V_k| \times F}$ (مثل متوسط السرعة، الكثافة، الإشغال، ومؤشرات الزمن). الهدف التنبؤي هو تعلم دالة محلية $f_{\theta_k}$ تتنبأ بالسرعات للأفق المستقبلي $H$ خطوة:
$$\hat{Y}_k^{(t+1:t+H)} = f_{\theta_k}\left(X_k^{(t-P+1:t)}, G_k, \{Z_{B_j}^{(t)}\}_{j \in \mathcal{N}_{\text{zone}}(k)}\right)$$
حيث $Z_{B_j}^{(t)}$ هي تمثيلات مضغوطة (Compressed Embeddings) أو حالات ملخصة للعقد الحدودية من المناطق المجاورة دون كشف مسارات الأفراد.

### ج. التجميع الاتحادي الموزون مكانياً (Spatial-Weighted Aggregation)
بدلاً من الاعتماد على عدد العينات فقط كما في `FedAvg`، ندمج وزن الحجم البياني مع ترابط الحدود والتباين المكاني في الجولة الاتحادية $r$:
$$\theta^{(r+1)} = \sum_{k=1}^{K} \alpha_k \theta_k^{(r)}, \quad \alpha_k = \frac{\lambda \frac{|V_k|}{|V|} + (1-\lambda)\frac{|B_k|}{\sum_j |B_j|}}{\sum_{m=1}^{K} \left(\lambda \frac{|V_m|}{|V|} + (1-\lambda)\frac{|B_m|}{\sum_j |B_j|}\right)}$$
ويمكن إضافة حد تنظيم قريب (`FedProx`) $\frac{\mu}{2}\|\theta_k - \theta^{(r)}\|^2$ للحد من انحراف النماذج المحلية الناتج عن عدم التجانس المكاني (`Spatial Non-IID`).

### د. التوجيه الأخضر التنبؤي في التوأم الرقمي (Predictive Eco-Routing)
يستخدم التوأم الرقمي السرعات المتنبأ بها $\hat{v}_{uv}(t)$ لحساب تكلفة كل وصلة $e=(u,v)$ كدالة متعددة الأهداف تجمع زمن الرحلة المتوقع وانبعاثات ثاني أكسيد الكربون المقدرة $\widehat{\text{CO}}_2(u,v,t)$:
$$C_{uv}(t) = w_T \cdot \frac{l_{uv}}{\max(\hat{v}_{uv}(t), v_{\min})} + w_E \cdot \widehat{\text{CO}}_2(u, v, \hat{v}_{uv}(t))$$
حيث $w_T + w_E = 1$ أوزان الموازنة بين سرعة الوصول والاستدامة البيئية.

---

## 5. خطة جمع البيانات والمعايرة الواقعية (Data Anchoring & SUMO Calibration)
1. **الشبكة الحقيقية (المرحلة 1 - منجزة الآن):** استخراج شبكة قصبة إربد (`32.5180°N–32.5850°N`, `35.8150°E–35.8900°E`) وإسقاطها على نظام الإحداثيات المتري الدقيق للأردن `EPSG:32636` (UTM Zone 36N).
2. **بيانات السرعات الحقيقية (المرحلة 2):** سحب عينات سرعات وأزمنة رحلات حقيقية عبر `TomTom Traffic API` أو `HERE Traffic API` (ضمن الخطة المجانية) كل 15 دقيقة على المحاور الرئيسية لمدة 14–28 يوماً (أيام دوام + عطلة).
3. **معايرة SUMO:** بناء مصفوفات الأصل-الوجهة (OD Matrix) لنقاط الجذب الرئيسية في قصبة إربد (وسط البلد، جامعة اليرموك، مستشفى الأميرة بسمة، البارحة، المحاور الدائرية)، ومعايرة معاملات التدفق حتى يتحقق تطابق مع السرعات الحقيقية ($\text{MAPE} < 10\%$).

---

## 6. مصفوفة التجارب (Experimental Matrix — معايير Q1)
* **مقارنات التنبؤ (Forecasting Baselines):**
  1. `Centralized ST-GNN` *(الحد الأعلى النظري — بدون خصوصية)*.
  2. `Local-Only ST-GNN` *(كل RSU مستقلة بدون تعلم اتحادي)*.
  3. `FedLSTM / FedGRU` *(اتحادي زمني بدون بنية Graph)*.
  4. `Standard FedAvg-GCN` *(اتحادي بياني بدون وعي بالحدود وNon-IID)*.
  5. **`FedTwin-STGNN` (المقترح)**.
* **مقارنات التوجيه (Routing Baselines):**
  1. `Static Shortest Path (Dijkstra)`
  2. `Reactive Real-Time Routing`
  3. **`FedTwin Predictive Eco-Routing` (المقترح)**.
* **دراسات التحقق الإلزامية:**
  * **Ablation Study:** فصل أثر (1) تمثيلات الحدود $Z_{B_j}$، (2) التجميع الموزون مكانياً، (3) حد `FedProx`.
  * **Sensitivity Analysis:** تغيير نسبة انتشار مركبات IoV (`10%, 25%, 50%, 75%, 100%`) وميزانية الخصوصية $\epsilon$ في حال تفعيل Differential Privacy.
  * **Incident Resilience:** محاكاة إغلاق مفاجئ لشارع حيوي (مثل شارع الجامعة أو محور وسط البلد) وقياس سرعة استجابة التوجيه.
* **مقاييس الأداء:** `MAE`, `RMSE`, `MAPE` (التنبؤ) + `Avg. Travel Time`, `Waiting Time`, `CO2 (g/km)` (النقل) + `Communication Overhead (MB)`, `Convergence Rounds`, `Inference Latency (ms)` (الشبكة والزمن الحقيقي).

---

## 7. خارطة التنفيذ المرحلية (Local vs Kaggle/Colab)
* **المرحلة 1 (محلياً — الآن):** استخراج شبكة قصبة إربد، التقسيم المترابط لـ 6 مناطق RSU، إنتاج الخرائط عالية الدقة، وتصدير حزمة Kaggle/Colab (`irbid_qasabah_fedgraph.npz`).
* **المرحلة 2 (محلياً):** جمع عينات Traffic API حقيقية لإربد + بناء ومعايرة محاكي `SUMO` لتوليد بيانات السلاسل الزمنية المرورية `(T, N, F)`.
* **المرحلة 3 (سحابياً — Kaggle / Colab GPU):** تدريب ومقارنة نماذج `FedTwin-STGNN` والمقارنات المرجعية عبر Notebook مخصص دون استهلاك موارد الجهاز المحلي.
* **المرحلة 4 (محلياً/سحابياً):** تقييم التوجيه التنبؤي داخل SUMO + توليد خرائط النتائج النهائية وكتابة الورقة العلمية.
