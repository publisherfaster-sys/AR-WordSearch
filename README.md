# Real-Time AR Word Search Solver

مشروع مقرر الرؤية الحاسوبية — جامعة دمشق، كلية الهندسة المعلوماتية.

تطبيق يرى ورقة Word Search أمام الكاميرا، يكشف الشبكة، يقرأ الحروف، يبحث عن الكلمات في الاتجاهات الثمانية، ويرسم خطاً ملوّناً فوق كل كلمة على الفيديو المباشر نفسه، ويبقى الخط ملتصقاً بالورقة عند تحريكها.

**Classical Computer Vision فقط:** Python + OpenCV + NumPy. لا Machine Learning ولا Deep Learning ولا OCR.

> **مهم:** الكود اختُبر على صور وفيديو **مصطنعة** فقط (يولّدها `tools/synth.py`). لم يُجرَّب بعد على كاميرا حقيقية وورقة مطبوعة — هذا أول شيء يجب فعله (انظر "ما بقي على الفريق").

---

## 1. التشغيل على لابتوب آخر (Windows) — بدون تنصيب أي شيء

الحزمة `AR-WordSearch-portable.zip` فيها Python 3.12 محمول مع NumPy و OpenCV داخل مجلد `runtime\`، فلا حاجة لتنصيب Python ولا لإنترنت.

1. انسخ الملف `AR-WordSearch-portable.zip` إلى اللابتوب الآخر (فلاشة مثلاً).
2. فكّ الضغط في **مسار قصير** مثل `C:\ARWS` أو سطح المكتب (المسارات الطويلة جداً تتجاوز حد Windows وهو 260 حرفاً).
3. دبل كليك على:

| الملف | ماذا يفعل |
|---|---|
| `run_tests.bat` | يتأكد أن البيئة سليمة ويشغّل الـ Unit Tests |
| `run_demo.bat` | يشغّل التطبيق على فيديو مصطنع (بدون كاميرا) |
| `check_camera.bat` | يفتح الكاميرا ثانيتين ويطبع دقتها وسرعتها |
| `run.bat` | **التشغيل الحقيقي على الكاميرا** |

يمكن تمرير خيارات إضافية: `run.bat --source 1 --mirror --debug`

المتطلبات: Windows 10/11 بمعالج 64-bit. (على نسخ Windows "N" يجب تنصيب Media Feature Pack لأن OpenCV يحتاجه.)

## 2. التشغيل بدون الحزمة المحمولة (أي نظام)

إذا كان عندك الكود فقط (بدون مجلد `runtime\`) وعندك Python 3.9 أو أحدث:

- **Windows:** دبل كليك `setup.bat` ثم `run.bat`
- **Linux / macOS:** `./setup.sh` ثم `./run.sh`

أو يدوياً:

```
python -m venv .venv
.venv\Scripts\activate            (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python -m ar_wordsearch --source 0 --words words.txt
```

`requirements.txt` فيه مكتبات التشغيل فقط (NumPy و OpenCV). `requirements-dev.txt` يضيف Pillow و pytest، وهما لأدوات التطوير فقط (توليد أوراق الاختبار والقوالب، والـ Unit Tests).

## 3. الاستعمال

```
python -m ar_wordsearch --source 0 --words words.txt
```

| الخيار | المعنى |
|---|---|
| `--source` | رقم الكاميرا (`0`)، أو ملف فيديو، أو رابط كاميرا الهاتف (مثل `http://192.168.1.5:8080/video`)، أو مجلد صور، أو صورة واحدة |
| `--words` | ملف نصي، كلمة في كل سطر |
| `--mirror` | يقلب الصورة أفقياً (لكاميرات الويب التي تعكس الصورة) |
| `--debug` | يبدأ في الـ Debug Mode |
| `--record out.mp4` | يحفظ الفيديو الناتج |
| `--stats stats.json` | يحفظ القياسات عند الخروج (FPS، زمن كل مرحلة، ...) |
| `--no-display --max-frames N` | تشغيل بدون نافذة (للقياس) |
| `--loop` / `--hold N` | تكرار الفيديو / عدد الـ Frames لكل صورة في مجلد الصور |

**المفاتيح:** `q` أو `Esc` خروج — `Space` إيقاف مؤقت — `s` حفظ Snapshot (في مجلد `snapshots/`) — `d` Debug Mode — `r` Reset — `m` Mirror.

**ورقة التجربة:** اطبع `data/sample_sheet.pdf` (شبكة 12×12، كلماتها في `words.txt`، والكلمة TENSOR غير موجودة في الشبكة عمداً). لتوليد ورقة جديدة:

```
python tools/make_sheet.py --words words.txt --rows 10 --cols 14 --seed 7 --out data/sheet2
```

**نصائح للكاميرا:** اجعل الشبكة تملأ ثلث الصورة على الأقل (الخلية ≥ 30 بكسل تقريباً)، وإطار الشبكة كله ظاهر لحظة القراءة، ثم يمكنك تغطية جزء منها باليد.

## 4. كيف يعمل (ملف لكل مهمة)

```
ar_wordsearch/
  video.py        T1  VideoSource (كاميرا/فيديو/صور), FpsMeter, StageTimer
  preprocess.py   T1  الفلاتر, PSNR, Threshold, Background Normalization, Motion Blur
  grid.py         T2  كشف الإطار, ترتيب الزوايا, Warp, عدّ الصفوف والأعمدة, CellMap
  letters.py      T3  قارئ الحروف بالـ Template Matching
  search.py       T3  البحث في 8 اتجاهات + Tolerant Search
  tracker.py      T4  LK Optical Flow + RANSAC Homography, Pose Smoothing
  occlusion.py    T4  كشف الخلايا المغطاة
  pipeline.py     T4  الـ State Machine التي تربط كل شيء
  overlay.py      T5  الـ Canvas, الـ Projection, الـ Status Bar, الـ Debug
  __main__.py     T5  التطبيق والمفاتيح
  config.py           كل الـ Parameters في مكان واحد
  data/templates.npz  قوالب الحروف (تولّدها tools/make_templates.py)
tools/        أدوات تطوير: توليد الأوراق والقوالب والفيديو المصطنع، فحص البيئة
tests/        Unit Tests (pytest)
experiments/  سكربتات القياس ونتائجها في experiments/results/
```

### T1 — Video and Preprocessing
- `VideoSource` يقرأ من أي مصدر بالـ Interface نفسه (`read()` / `release()`).
- كشف الشبكة والـ Tracking يعملان على نسخة مصغّرة عرضها 640px، وقراءة الحروف من الـ Frame الكامل.
- فصل الحبر عن الورقة: نقسم الصورة على خلفيتها (Closing مورفولوجي يحذف الحروف ويبقي إضاءة الورقة) فتصير الورقة بيضاء متجانسة، ثم Otsu.

### T2 — Grid Detection
1. `adaptiveThreshold` ← `findContours` ← `approxPolyDP` ← نحتفظ بالـ Convex Quadrilaterals.
2. لكل Candidate نعمل Warp إلى مربع ونحسب الـ Projection Profile (مجموع الحبر في كل عمود وكل صف). شبكة الحروف تعطي Profile دورياً، فنقيس أقوى مركّبة Fourier ضمن 8–16 دورة. حافة الورقة ليست دورية على المحورين فتُرفض، ونختار الأقوى لا الأكبر.
3. **عدد الأعمدة** = التردد الأقوى، و**موضع أول عمود** من الـ Phase، فلا يشترط أن تلامس الحروف الإطار. إن وُجدت خطوط خلايا مطبوعة نعدّها مباشرة.
4. `cornerSubPix` للزوايا، ثم `getPerspectiveTransform` و `warpPerspective` بخلايا مربعة 40×40، ونحتفظ بالـ H ومعكوسها.
5. `CellMap`: لكل خلية صفها وعمودها ومركزها في الصورة (بالـ Inverse H) وجيرانها الثمانية.
6. **Rejection:** إذا لم ينجح أي Candidate (دورية ضعيفة، أو عدد خارج 8–16، أو عدد الـ Blobs لا يناسب عدد الخلايا) نعيد `None`.

### T3 — Letters and Search
- **فصل الحرف:** `connectedComponentsWithStats` على الشبكة كلها، وكل Component يُنسب للخلية التي فيها مركزه.
- **التطبيع:** الحرف يُقصّ ويُكبَّر ليصير أطول ضلع 24px داخل صورة 32×32، مع تقريب الـ Aspect Ratio من المربع (فتتشابه الخطوط العريضة والضيقة) مع بقاء الحرف الرفيع مثل I رفيعاً.
- **القوالب:** A–Z بـ 14 خطاً، كل خط بثلاث "مسافات" مُحاكاة (ارتفاع الحرف 30 / 16 / 11 بكسل ثم Blur) = 42 قالباً لكل حرف.
- **المطابقة:** NCC بين الحرف وكل القوالب دفعة واحدة (جداء مصفوفات)، وهو نفسه `cv2.matchTemplate` بـ `TM_CCOEFF_NORMED` لصورتين بالحجم نفسه (يثبته `tests/test_letters.py`). لكل خلية: الحرف، الـ Confidence، وأفضل 3 Candidates.
- **Orientation:** نجرّب الدورانات الأربعة ونختار التي يجد فيها البحث أكثر كلمات (الـ Confidence لكسر التعادل فقط).
- **Search:** Exact في 8 اتجاهات، يعيد كل التكرارات، والـ Palindrome مرة واحدة. إن لم توجد الكلمة: **Tolerant Search** يسمح باستبدال حرف (أو حرفين للكلمات ≥ 7) بشرط أن يكون الحرف المطلوب ضمن أفضل 3 Candidates وأن تكون الخلية غير مؤكدة، وتُعلَّم الكلمة «وُجدت مع شك» (خط مفرّغ + علامة `?`).
- **قراءة غير واضحة:** إذا كانت أكثر من 30% من الخلايا غير مؤكدة (`Config.max_unclear`) لا تُعلَن أي كلمة، ويبقى النظام في READ مع رسالة `letters not clear - move closer` حتى تتضح الحروف.

### T4 — Tracking and State Machine
```
SEARCH → LOCK → READ → TRACK → LOST → SEARCH
```
- **SEARCH:** كشف كامل في كل Frame.
- **LOCK:** يجب أن تُكشف الشبكة نفسها (الحجم نفسه، حركة صغيرة) في 3 Frames متتالية.
- **READ:** نقرأ 5 Frames حادّة (الـ Frame الذي فيه Motion Blur لا يصوّت: Variance of Laplacian) ونجمع الـ Scores = Voting، ثم نحدّد الاتجاه ونبحث.
- **TRACK:** `goodFeaturesToTrack` داخل الشبكة ← `calcOpticalFlowPyrLK` مع Forward-Backward Check ← `findHomography` بالـ RANSAC. الكشف الكامل مرة كل 10 Frames فقط (يصحّح الانحراف ويقيس الـ Reprojection Error). كل ثاني كشف يعيد القراءة ويضيف أصواتاً؛ البحث لا يُعاد إلا إذا تغيّر حرف.
- **LOST:** عند نقص الـ Inliers، أو ارتفاع الـ Reprojection Error، أو تغطّي أكثر من 60% من الخلايا لعدة Frames، أو قراءة تخالف الحروف المخزّنة (ورقة أخرى).
- **Occlusion:** نقارن كل خلية بصورتها المرجعية بالـ NCC؛ إذا هبط فالخلية مغطاة فلا يُرسم فوقها.

### T5 — AR
- Canvas بحجم الشبكة المسطّحة فيها خط سميك نصف شفاف بنهايتين مستديرتين لكل كلمة، تُرسم فقط عند تغيّر النتائج.
- تُنقل إلى الـ Frame بالـ Inverse Homography (داخل الـ Bounding Box فقط للسرعة)، بعد Smoothing لزوايا الشبكة عبر الزمن.
- Status Bar على الـ Frame نفسه: الـ State والـ FPS والكلمات بألوان خطوطها، وغير الموجودة رمادية مشطوبة.

## 5. الاختبارات والتجارب

```
run_tests.bat                              أو: python -m pytest -q tests
python experiments/exp_filters.py          T1: الفلاتر، Otsu/Adaptive، Motion Blur
python experiments/exp_reader.py           T3: Confusion Matrix
python experiments/exp_limits.py           T4: أصغر خلية وأكبر إمالة
python experiments/exp_video.py            T4/T5: التطبيق كاملاً على فيديو مع Ground Truth
python experiments/eval_snapshots.py --images snapshots --answer data/sample_sheet_answer.json
```
(مع الحزمة المحمولة استعمل `runtime\python\python.exe` بدل `python`.)

### نتائج على بيانات مصطنعة (1280×720، Intel i7-1360P)

هذه أرقام على مشاهد مولّدة بالحاسوب، **وليست** بديلاً عن القياس على Snapshots حقيقية المطلوب في التقرير. الملفات الكاملة في `experiments/results/`.

| القياس | النتيجة |
|---|---|
| دقة قراءة الحروف، Frame واحد (12,867 حرفاً من 99 مشهداً؛ في مشهد واحد من 100 لم تُكشف الشبكة) | 99.72% — الحرف الصحيح ضمن أفضل 3 Candidates: 99.96% |
| خطوط غير موجودة في القوالب | 99.98% |
| حسب حجم الخلية: 22–26 / 26–32 / 32–40 / 40–47 px | 99.25% / 99.74% / 99.96% / 100% |
| أكثر الأخطاء تكراراً | Z تُقرأ E (7 مرات)، B تُقرأ H (6)، U تُقرأ L (5)، S تُقرأ B (5) |
| أصغر خلية: كل الشبكات صحيحة 100% / دقة ≥ 99% | 32 px / 24 px (تحت 20 px تنهار القراءة) |
| أكبر إمالة: كل الشبكات صحيحة / دقة ≥ 99% | 40° / 65° (عند 70° يفشل) |
| Otsu مع إضاءة غير متجانسة قوية (0.8) | 89% مقابل 100% للـ Adaptive والـ Background Normalization |
| Motion Blur بطول 5 / 9 / 13 px | الدقة 93% / 66% / 25% (لذلك هذه الـ Frames لا تصوّت) |
| فيديو مصطنع 476 Frame (حركة، يد، Blur، تبديل ورقة) | 0 قرار خاطئ من 3708 (كلمة موجودة/غير موجودة)، 0 حرف خاطئ |
| خطأ زوايا الشبكة المرسومة مقابل الحقيقة | متوسط 1.3 px، أقصى 2.2 px |
| الـ Tracking مع اليد | استمر في 80 من 80 Frame |
| السرعة (Median FPS) | بين 48 و 74 حسب حمل الجهاز (المطلوب ≥ 15) |
| نسبة الـ Frames التي فيها Full Detection | 10% أثناء الـ TRACK؛ 20% على الفيديو كله مع فترات الـ SEARCH |

**عن الـ Feature الثانية (Holes):** جُرّبت وقيست في `exp_reader.py`: لم تُحسّن على الـ Template Matching وحده (99.72% بدونها، 99.54% معها بعقوبة من جهة واحدة، 98.3% من الجهتين) لأن الـ Blur يملأ الثقوب الصغيرة أو يخلق ثقوباً وهمية، فهي مطفأة افتراضياً (`Config.hole_penalty`). الـ Aspect Ratio داخل أصلاً في تطبيع الحرف.

### نتائج الكاميرا (14 لقطة في `snapshots/`)

في 13 لقطة تظهر الورقة: كُشفت الشبكة بحجمها الصحيح من إطار واحد في 8، ودقة الحروف فيها 99.74% (1149 من 1152)، وعلى اللقطات الـ 13 كلها 61.4%. التطبيق الحي وجد الكلمات الثماني في اللقطات الـ 13، وانزاحت الخطوط في واحدة. السرعة الظاهرة: وسيط 11.2 FPS.
```
python experiments/eval_snapshots.py --images snapshots
```

## المهام الاختيارية

### T6 — خوارزميات من الصفر (`t6_from_scratch/`)
NumPy فقط: Normalized DLT و RANSAC، و Inverse Warping بـ Bilinear Interpolation، و NCC، و Morphology، و Connected Components (Runs + Union-Find). المقارنة مع OpenCV على مثالي المشروع:
```
python -m t6_from_scratch.compare
```
كل الفروق ضمن الحدود: الـ Homography أقل من 0.01 px، والـ Warp بمتوسط أقل من 0.001 درجة رمادية، والـ NCC أقل من 0.00001، والـ Morphology والـ Components متطابقة تماماً (`experiments/results/t6_comparison.json`).

### B1 — الحروف العربية (`ar_wordsearch/arabic.py`)
```
python -m ar_wordsearch --source 0 --words words_ar.txt
```
القارئ العربي يُختار تلقائياً إذا كانت الكلمات عربية. ورقة التجربة: `data/sample_sheet_ar.pdf`. الهمزات تُكتب ألفاً، والتاء المربوطة هاءً، والألف المقصورة ياءً، لتطابق حروف الشبكة الـ 28.
1. **الجسم:** أكبر Component في الخلية يُطابَق بالـ Templates فيعطي مجموعة الحرف.
2. **النقاط:** عددها وموضعها (فوق/تحت) يحسمان الحرف بقواعد مكتوبة يدوياً، دون تدريب. كل نقطة تُنسب إلى أقرب جسم، لأن نقاط الياء قد تقع في خلية السطر التالي.

النتائج على مشاهد مصطنعة، خلية 30 px فأكبر (`exp_arabic.py`، 10,799 حرفاً):

| القياس | النتيجة |
|---|---|
| خطوط ضمن القوالب | 96.5% |
| خطوط خارج القوالب | 82.4% (Dubai: 96–98%، Courier: 92%، Andalus الزخرفي: 53%) |
| كل الخطوط معاً | 89.9%، مقابل 99.85–100% للإنكليزية بالحجوم نفسها |
| عدّ النقاط صحيح: 22 / 26 / 30 px | 77% / 85% / 88% |

الحدود: لم يُجرَّب على ورقة مطبوعة؛ الخطوط ذات النقاط الصغيرة جداً (Tahoma Bold) والزخرفية أضعف؛ والقراءة الواحدة لشبكة 12×12 تستغرق نحو 0.4–0.5 ثانية، فتظهر وقفة قصيرة نحو مرة كل 60 Frame أثناء الـ TRACK (الـ Median بقي 55 FPS).

### B2 — كلمات منعطفة (`ar_wordsearch/freepath.py`)
```
python -m ar_wordsearch --source 0 --words words.txt --free
```
البحث بـ Backtracking على الجيران الثمانية مع Trie يقطع المسارات الخاطئة مبكراً، ويعيد كل المسارات. ومعه رسم الـ Polyline مع رقم البداية وسهم النهاية، والمفتاح `n` للتنقل بين المسارات، وورقة `data/sample_sheet_free.pdf`، والاختبارات (`tests/test_freepath.py`) وقياس الزمن (`experiments/exp_freepath.py`).

زمن البحث على 50 شبكة 16×16 بعشر كلمات: الوسيط 1.93 ms والأقصى 3.71 ms (المسموح 66.7 ms).

## 6. حدود النظام
- يحتاج إطار الشبكة ظاهراً كاملاً وغير مقطوع لحظة الكشف والقراءة (بعدها يتحمّل تغطية جزئية).
- الورقة البعيدة جداً (خلية < 24 px) أو خط إطار رفيع جداً: يفشل الكشف أو تكثر أخطاء القراءة.
- إمالة أكبر من ~65°.
- Salt & Pepper Noise قوي بدون فلتر يكسر كونتور الإطار (`t1_filters.csv`).
- الخلايا تُفترض مربعة، والحروف Capital وكل حرف قطعة واحدة.
- خطوط زخرفية بعيدة جداً عن خطوط القوالب قد تُقرأ خطأً — أضف الخط إلى `tools/make_templates.py` وأعد توليد القوالب.

## 7. ما بقي على الفريق
- [x] **تجربة حقيقية:** اطبع `data/sample_sheet.pdf` وشغّل `run.bat`، وعدّل قيم `config.py` إن لزم.
- [x] احفظ نحو 10 Snapshots (المفتاح `s`) بدوران ومسافات وإضاءات مختلفة، ثم `eval_snapshots.py` لقياس الدقة عليها.
- [ ] التقرير PDF (3–5 صفحات) ومساهمة كل عضو.
- [ ] Demo Video (2–4 دقائق، Screen Recording على كاميرا حية).
- [ ] مراجعة `AI_LOG.md` وتعبئة قسم الفريق. المناقشة فردية وبدون مساعد، فيجب أن يفهم كل عضو الكود كاملاً.
- [ ] B2: تجربة `data/sample_sheet_free.pdf` مطبوعة أمام الكاميرا.
- [ ] T6: الأجوبة النظرية المكتوبة.
- [ ] B1: تجربة `data/sample_sheet_ar.pdf` مطبوعة أمام الكاميرا.

## 8. مشاكل شائعة
| المشكلة | الحل |
|---|---|
| `cannot open video source: 0` | جرّب `run.bat --source 1`، وأغلق أي برنامج يستعمل الكاميرا، واسمح للتطبيقات بالوصول للكاميرا من إعدادات Windows |
| الحروف معكوسة / لا يُقفل على الشبكة مع كاميرا الويب | `run.bat --mirror` أو المفتاح `m` |
| يبقى في SEARCH | قرّب الورقة، أظهر الإطار كاملاً، خفّف الانعكاس الضوئي، شغّل `--debug` |
| FPS منخفض | أغلق البرامج الأخرى؛ الكاميرا نفسها قد تعطي 15 FPS في إضاءة ضعيفة |
| خطأ عند فك الضغط أو ملفات ناقصة | فكّ الضغط في مسار أقصر مثل `C:\ARWS` |
| `ImportError: DLL load failed` عند استيراد cv2 | Windows "N": نصّب Media Feature Pack |
