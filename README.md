# صوت العميل — صندوق التنمية العقارية

تحليل شكاوى المستفيدين المنشورة على منصة X: تصنيفها آليًا، إسنادها للإدارة المختصة، ثم توليد رؤى وتوصيات تنفيذية.

## ماذا يفعل

يجمع تغريدات المستفيدين التي تذكر حساب العناية بالمستفيدين @RedfKsaCC في X، ويمرّرها على نموذج لغوي يحدد **نوع الشكوى** و**الجهة المسؤولة**، ثم يُسند شكاوى الصندوق إلى **الإدارة المختصة**. بعدها يحسب الإحصاءات محليًا ويولّد تقريرًا تنفيذيًا يُعرض في واجهة ويب.

## التشغيل السريع

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

ضع مفتاح OpenRouter وتوكن X في `.env` ثم:

```
run.bat
```

تفتح الواجهة على <http://localhost:8502>.

## الإعدادات

| المتغير | الوصف |
|---|---|
| `LLM_API_KEY` | مفتاح OpenRouter من <https://openrouter.ai/keys> |
| `LLM_MODEL` | اسم النموذج، افتراضيًا `qwen/qwen3-32b` |
| `LLM_BASE_URL` | رابط الـ API المتوافق مع OpenAI |
| `X_BEARER_TOKEN` | Bearer Token من <https://developer.x.com> — الدفع حسب الاستخدام، نحو $0.005 لكل تغريدة |
| `X_TARGET_USERNAME` | الحسابات التي تُجمع الشكاوى من المنشن والردود عليها، مفصولة بفواصل |

`.env` يحتوي مفاتيح ولا يُرفع مع الكود. استخدم `.env.example` كقالب.

## السلسلة

تُشغَّل المراحل من `main.py`، وكلٌ منها يعمل مستقلًا:

```
python main.py --stages fetch,prepare,classify,analyze,report
```

| المرحلة | الوصف | المخرج |
|---|---|---|
| `fetch` | جلب المنشن والردود من X API، آخر 7 أيام | `data/tweets.csv` |
| `prepare` | تنظيف النصوص وحذف المكرر والفارغ | `data/tweets.csv` |
| `classify` | Prompt 1 + Prompt 2 | `output/results.csv` |
| `analyze` | حساب الإحصاءات محليًا، بلا شبكة | `output/summary.json` |
| `report` | Prompt 3 — الرؤى والتوصيات | `output/executive_report.json` |

الافتراضي بدون `--stages` هو `prepare,classify,analyze,report`.

خيارات مفيدة: `--limit N` لتصنيف عدد محدود، و`--no-resume` لإعادة التصنيف من الصفر.

## البرومتات

في مجلد `prompts/`، وتُقرأ من الملفات مباشرة — تعديلها لا يتطلب تعديل الكود.

1. `prompt_1_classify.txt` — نوع الشكوى والجهة المسؤولة
2. `prompt_2_rootcause.txt` — الإدارة المختصة
3. `prompt_3_executive_report.txt` — الرؤى والتوصيات

القوائم المسموح بها (أنواع الشكاوى، الجهات، الإدارات) معرّفة في `services/taxonomy.py`. أي قيمة يرجعها النموذج خارج القائمة تُقرَّب لأقرب قيمة مسموحة، وتُسجَّل كتحذير.

## ملاحظات تشغيلية

**الاستئناف**: مرحلة `classify` تتخطى ما صُنِّف بنجاح سابقًا، وتحفظ بعد كل دفعة. لو نفد الرصيد تتوقف بخروج نظيف ويبقى المحفوظ سليمًا.

**التحقق من الأرقام**: `report.py` يتأكد أن كل رقم يذكره النموذج في الرؤى والتوصيات وارد فعلًا في الإحصاءات، ويطبع تحذيرًا لأي رقم غير مطابق.

**التكلفة**: مرحلتا `classify` و`report` فقط تستدعيان النموذج. `analyze` والواجهة يعملان محليًا بلا تكلفة.

## الواجهة

`app.py` على ستريملت، وفيها تبويبان:

- **تجربة شكوى** — لصق نص وتصنيفه مباشرة، يستدعي النموذج
- **التحليل والرؤى** — المؤشرات والتوزيعات والتقرير، تُقرأ من `output/` بلا شبكة

لتدريب المصنّف المحلي وتحديث مقارنة الاختبار بعد تحديث بيانات التقسيم:

```powershell
.venv\Scripts\python.exe train.py --predict
.venv\Scripts\python.exe analytics.py
```

يحمّل أمر التدريب أوزان E5 Large عند أول تشغيل ويحفظ نتائج تصنيف ML التي تعرضها لوحة المقارنة في `output/`.

## البنية

```
main.py            تشغيل السلسلة
pipeline.py        التصنيف والتوجيه، متوازٍ مع استئناف
analytics.py       الإحصاءات والمؤشرات
report.py          التقرير التنفيذي والتحقق منه
app.py             واجهة ستريملت
prepare_data.py    تنظيف البيانات
try.py             تجربة شكوى واحدة من الطرفية
services/
  llm_service.py   استدعاء النموذج
  twitter_service.py  جلب الشكاوى
  preprocessing.py    تنظيف النصوص
  taxonomy.py         القوائم المعتمدة
```

## مخطط سير العمل

```mermaid
%%{init: {'theme':'base','themeVariables':{'edgeLabelBackground':'#ffffff','lineColor':'#8a8a8a'}}}%%
flowchart TB
    START([البداية]) --> COLLECT[جمع شكاوى المستفيدين من منصة X]

    COLLECT --> TYPE[تحديد نوع الشكوى]
    COLLECT --> ENTITY[تحديد الجهة المسؤولة]

    TYPE --> Q{الشكوى تخص الصندوق؟}
    ENTITY --> Q

    Q -->|نعم| ROUTE[إسنادها للإدارة المختصة]
    Q -->|لا| OUT[خارج نطاق الصندوق]

    ROUTE --> ANALYZE[تحليل الشكاوى وحساب المؤشرات]
    OUT --> ANALYZE

    ANALYZE --> DASH[لوحة عرض تفاعلية]
    ANALYZE --> INSIGHT[رؤى رئيسية]
    ANALYZE --> ACTION[توصيات تنفيذية]

    DASH --> FIN([النهاية])
    INSIGHT --> FIN
    ACTION --> FIN

    classDef terminal fill:#e6f2e0,stroke:#4e9a3f,stroke-width:2px,color:#2f5c22
    classDef process fill:#e6e4dc,stroke:#8c8579,stroke-width:1.5px,color:#3d3a33
    classDef box fill:#cfe3f7,stroke:#2e7ebb,stroke-width:2px,color:#1f5c99
    classDef decision fill:#fdecd6,stroke:#e08b2a,stroke-width:2px,color:#b5651d

    class START,FIN terminal
    class COLLECT,ANALYZE process
    class TYPE,ENTITY,ROUTE,OUT,DASH,INSIGHT,ACTION box
    class Q decision

    linkStyle default stroke:#8a8a8a,stroke-width:2px
```
