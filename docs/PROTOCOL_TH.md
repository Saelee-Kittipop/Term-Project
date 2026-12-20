# Protocol ที่ล็อกไว้และการแปลงเป็นโค้ด

เอกสารนี้แสดงว่าข้อกำหนดแต่ละข้อในร่างรายงาน `portfolio_volatility_research_th_2008_core60.docx` (ฉบับปรับปรุง 2) ถูกนำไปใช้ที่ไฟล์ใด ค่าตัวเลขทั้งหมดอยู่ใน `configs/protocol.yaml` และถูกคัดลอกเป็น `config_frozen.yaml` ในทุก run โดยระบบจะไม่ยอมรันต่อถ้า config เปลี่ยนภายใต้ run name เดิม

## 1. ข้อกำหนดหลักและตำแหน่งในโค้ด

| ข้อกำหนด | ค่า | ไฟล์ / ฟังก์ชัน |
|---|---|---|
| สินทรัพย์และลำดับ | ACWI, SHY, XLK, XLV, GLD | `protocol.yaml: data.tickers` |
| แหล่งราคา | Yahoo chart API v8 ดึงตรงผ่าน HTTPS (endpoint ที่ yfinance ใช้); adjusted Close = adjclose ตาม `auto_adjust=True` | `data/yahoo_direct.py`, `data/from_files.parse_yahoo_chart`; ทางเลือก `configs/source_yfinance.yaml` |
| แหล่ง VIX | Cboe CLOSE; Yahoo `^VIX` ใช้ตรวจเทียบ และใช้แทนเฉพาะเมื่อ Cboe ดาวน์โหลดไม่ได้ (บันทึก `vix_source_used`) | `data/from_files.py` |
| น้ำหนักอ้างอิง (Normal) | 40/20/20/15/5 | `portfolio.reference_weights`, ตรวจผลรวม=1 ใน `config.validate_config` |
| น้ำหนัก Alert | 20/60/10/7.5/2.5 (= 50% อ้างอิง + 50% SHY) | `portfolio.alert_weights`, ตรวจสูตรใน `validate_config` |
| พอร์ตเปรียบเทียบไม่เพิ่ม sector | ACWI 75 / SHY 20 / GLD 5 | `portfolio.no_tilt_weights` |
| จุดเริ่มข้อมูล | วันแรกที่มีราคาจริงครบ 5 ETF (ตรวจจาก raw ไม่กำหนดเอง) | `data/clean.py: clean_snapshot → common_start` |
| Lookback เริ่มต้น | 60 ผลตอบแทนแรก → origin แรกคือ position 60 | `data/dataset.py: build_samples`, test `test_first_origin_uses_first_60_returns` |
| Target | sd(r_ref t+1..t+5, ddof=1)×√252 | `dataset.forward_target`, ตรวจเทียบ `rolling(5).std().shift(-5)` |
| Input | R = 60×5 returns, RV = 60×6 (+ VIX ของวัน s−1) | `dataset.feature_matrix`, `clean.py: vix_lag1` |
| Split | train ≤ 2017, validation 2018–2019, test 2020–2025 (ตามวัน origin) | `protocol.yaml: splits` |
| Purge | เก็บ origin เฉพาะเมื่อ target_end อยู่ในช่วงเดียวกัน | `build_samples`, `split_manifest` |
| Scaler | StandardScaler fit บนแถวรายวันที่ไม่ซ้ำในหน้าต่างของ training samples | `dataset.TrainOnlyScaler`, `training.fit_scalers` |
| Baselines | HV20, EWMA λ=0.94 (init = mean r² ของ 60 วันแรก), GARCH(1,1) constant mean Gaussian fit บน training returns | `baselines.py` |
| GARCH 5 วัน | √(252/5 · Σ v̂(t+h)) หน่วย % → /10000 | `baselines.garch_forecast`, test เทียบ recursion มือ |
| Models | LSTM(32)→Dropout→Dense16 ReLU→Dense1 ; Transformer proj32 + PE + 1 encoder block (2 heads, FF64) → GAP → Dense16 → Dense1 | `models.py` |
| Loss | MSE บน z = log(max(y, 1e−6)) | `training.train_one` |
| การฝึก | Adam, batch 32, ≤100 epochs, patience 10, คืนน้ำหนัก epoch ที่ val log-MSE ต่ำสุด | `training.train_one` |
| Grid | lr {1e−3, 3e−4} × dropout {0.1, 0.2} × seeds {11,22,33} × 2 feature sets × 2 architectures = 48 runs | `training.grid_specs` |
| เลือก config | 1 ชุดต่อ architecture จาก mean val log-MSE ข้าม 2 feature sets × 3 seeds; เสมอ → dropout สูงกว่า → lr ต่ำกว่า | `training.select_configs` |
| Ensemble | เฉลี่ย predicted log-vol 3 seeds แล้วจึง exp | `training.ensemble_predict_log` |
| High risk | τ = P90 ของ training targets ที่ label ครบ | `evaluation.tau_from_train`, `pipeline.stage_freeze` |
| Alert cutoff | max F1 บน validation, alert เมื่อ forecast > c, รวมค่าต่ำกว่าค่าต่ำสุด, เสมอ → cutoff สูงสุด, ไม่มี positive → c = τ | `evaluation.select_cutoff` |
| Static comparator | (1−q)·Normal + q·Alert, q = ความถี่ alert บน validation | `stage_freeze` |
| ตรึงก่อน test | `frozen/freeze.json` เก็บ τ, cutoffs, q, selection และ SHA-256 ของ config, data, scalers, baselines, checkpoints 12 ไฟล์ | `stage_freeze`, `verify_freeze` |
| ใช้ test ครั้งเดียว | สร้าง `test/TEST_OPENED.json`; รันซ้ำต้องระบุเหตุผล (แก้ implementation เท่านั้น) และถูกบันทึก | `stage_test` |
| Backtest | signal หลัง close t → ซื้อขาย close t+1 → รับผล t+2; rebalance ทุกวัน; ต้นทุน 10 bps (sensitivity 5/20); หักจาก NAV ด้วย bisection | `backtest.py` |
| ตัวชี้วัดลงทุน | net CAGR, vol, Sharpe (excess เหนือ RF รายวัน), MDD, ระยะฟื้นตัว, turnover/ปี, ต้นทุนสะสม | `backtest.summarize` |

## 2. รายละเอียด implementation ที่ร่างรายงานไม่ได้ระบุ (บันทึกไว้เพื่อความโปร่งใส ไม่ได้เลือกจากผล test)

1. **StandardScaler** ใช้ส่วนเบี่ยงเบนมาตรฐานแบบ population (ddof=0) เหมือน scikit-learn
2. **τ** ใช้ `numpy.quantile` แบบ linear interpolation (ค่าเริ่มต้น)
3. **Output bias** ของชั้นสุดท้ายถูกตั้งเป็นค่าเฉลี่ย z ของ training ก่อนฝึก (`training.init_output_bias_to_train_mean`) เพื่อให้เริ่มที่ระดับ log-vol ที่สมเหตุสมผล ใช้เฉพาะข้อมูล training
4. **Mini-batch shuffle** สุ่มลำดับตัวอย่าง training ทุก epoch ด้วย generator ที่ผูกกับ seed (ไม่ใช่ random split ของเวลา ตัวอย่างยังเป็นหน้าต่างตามเวลาเดิม)
5. **Early stopping** นับว่าดีขึ้นเมื่อ val log-MSE ต่ำกว่าค่าที่ดีที่สุดเดิมอย่างเคร่งครัด
6. **Transformer** ใช้ `nn.TransformerEncoderLayer` (post-LayerNorm, ReLU, dropout ภายใน block) และ dropout หลัง global average pooling, positional encoding แบบ sinusoidal ไม่มี causal mask เพราะทุกแถวในหน้าต่าง ≤ t
7. **ตัวอย่างร่วม (common evaluation set)** ทุกโมเดลและทั้ง R/RV ใช้ origin ชุดเดียวกัน คือ origin ที่หน้าต่าง 60 วันมี returns ครบและ VIX lag ครบ เพื่อให้ ablation ควบคุมตัวอย่างเท่ากัน
8. **EWMA** หากมีผลตอบแทนใช้ไม่ได้ จะไม่อัปเดต variance วันนั้นและบันทึกตำแหน่งไว้ (origin ที่ได้รับผลกระทบถูกตัดออกจากการประเมินอยู่แล้ว)
9. **GARCH** ใช้ `arch` (`rescale=False`, ผลตอบแทน×100) ประมาณบนผลตอบแทนถึงวันทำการสุดท้ายของ 2017 แล้ว `fix(params)` เพื่อกรอง variance ไปข้างหน้า หากไม่ลู่เข้าจะคืนค่า NaN และบันทึก `converged=false` ไม่แทนด้วยโมเดลอื่น
10. **Backtest**: CAGR นับต้นทุนซื้อครั้งแรกใน NAV; daily net returns เริ่มจากวันถัดจากวันซื้อครั้งแรก (N = จำนวนวันผลตอบแทน); turnover รวมการซื้อครั้งแรก; วันสุดท้ายไม่มีการซื้อขาย; ถ้าขาด signal ในวันใด (ไม่ควรเกิดกับข้อมูลที่สะอาด) จะคงสถานะเดิมและบันทึกใน `signal_log.csv`; ถ้าขาดผลตอบแทนในช่วง backtest จะหยุดพร้อม error (ไม่ข้ามวันเงียบ ๆ)
11. **Sharpe** ใช้เฉพาะวันที่มี RF จาก French; จำนวนวันที่ขาดถูกรายงานใน `sharpe_days_missing_rf`
12. **แหล่งราคา**: ร่างรายงานระบุ yfinance แต่โค้ดดึง Yahoo chart API โดยตรงตามที่ผู้จัดทำขอ ข้อมูลมาจาก endpoint เดียวกันและแปลงด้วยกติกาเดียวกับ `auto_adjust=True` ควรเขียนในรายงานว่า "ข้อมูลราคาจาก Yahoo Finance (chart API v8)"
13. **VIX** ใช้คอลัมน์ CLOSE ของไฟล์ Cboe `VIX_History.csv`; RF ใช้คอลัมน์ RF ของ `F-F_Research_Data_Factors_daily` หาร 100
14. **ปฏิทิน** ใช้ NYSE จาก `pandas_market_calendars`; หากไม่มีแพ็กเกจจะใช้ union ของวันที่ ETF และบันทึกแหล่งปฏิทินในรายงานคุณภาพข้อมูล

## 3. ความต่างระหว่าง Project instructions กับร่างรายงาน และการตัดสินใจ

ผู้ใช้กำหนดให้ร่างรายงานเป็น specification หลัก จึงยึดร่างรายงานในจุดที่ขัดกัน

| ประเด็น | Project instructions | ร่างรายงาน (ที่ใช้) | การจัดการ |
|---|---|---|---|
| การแบ่งข้อมูล | Walk-forward | Chronological split เดียว ไม่ refit | ใช้ split เดียวตามรายงาน และ purge 5 วันที่ขอบ |
| Features ของ Model B | VIX level, VIX returns, term structure | VIX level lag 1 วันเท่านั้น | ใช้ VIX level lag 1 ตามรายงาน |
| Features ของ Model A | returns, realized vol, technical stats | ETF returns 60×5 | ใช้ returns ตามรายงาน |
| DM test, VaR, Kupiec, Christoffersen | ต้องรายงาน | ไม่อยู่ใน protocol | คำนวณเป็น **ผลเสริม** ในไฟล์ `supplementary_*` ไม่ใช้เลือกโมเดล |

## 4. ประเภทของการรัน

| run_kind | ข้อมูล | ขั้นตอนที่อนุญาต | ความหมาย |
|---|---|---|---|
| `smoke` | จริงหรือสังเคราะห์ | data, baselines, train (1 config, 1 seed, 2 epochs), freeze | ตรวจว่าโค้ดรันได้บน train/validation เท่านั้น ไม่ใช่ผล |
| `synthetic_e2e` | สังเคราะห์เท่านั้น | ทุกขั้นตอน | ตรวจ code path ครบวงจร ตัวเลขไม่ใช่ผลวิจัย ภาพมีลายน้ำ SYNTHETIC |
| `formal` | จริงเท่านั้น | ทุกขั้นตอน | การทดลองจริงตาม protocol |


## ภาคผนวก: การตรวจงานวิจัยและ repository ก่อนนำโค้ดมาใช้

ตรวจเมื่อ 19 พฤศจิกายน 2569 (commit และ license อ่านจาก GitHub API ณ วันตรวจ) หลักการ: นำโค้ดมาใช้ได้เฉพาะเมื่อ license อนุญาต **และ** นิยาม target กับการป้องกัน leakage ตรงกับ protocol ของเรา

### สรุปผล

**ไม่มีการคัดลอกโค้ดจาก repository วิจัยใดเข้ามาในโครงการนี้** โค้ดทั้งหมดเขียนใหม่ตาม protocol ส่วนที่ใช้จากภายนอกมีเพียงไลบรารีที่ติดตั้งผ่าน pip ตามเงื่อนไข license ของแต่ละตัว

### รายละเอียดราย repository

| Repository / แหล่ง | Commit ที่ตรวจ | License | สิ่งที่ศึกษา | นำมาใช้หรือไม่ | เหตุผลและการตรวจ target/leakage |
|---|---|---|---|---|---|
| [EduardoRamosP/MultiTransformer](https://github.com/EduardoRamosP/MultiTransformer) (Ramos-Pérez et al., 2021) | `a94784e6862615c5031de073fc40796159a435f4` | ไฟล์ LICENSE.txt ระบุทั้ง "Creative Commons Attribution 4.0" และ "CC-BY-NC-ND 4.0" (GitHub: NOASSERTION) | การคำนวณ forward SD (`TrueSDCalculation`), โครง Transformer+GARCH (Keras) | ไม่ใช้ | license กำกวมและมีเงื่อนไข NoDerivatives จึงไม่ดัดแปลงโค้ด; `TrueSDCalculation` คำนวณ `std(returns[i:i+5])` ซึ่งรวมผลตอบแทนวัน i เอง ต่างจาก target t+1..t+5 ของเรา จึงต้องระวังหากเทียบผล; ใช้ log returns ขณะที่เราใช้ simple returns |
| [hugogobato/Forecasting-Realized-Volatility-through-Financial-Turbulence-and-Neural-Networks](https://github.com/hugogobato/Forecasting-Realized-Volatility-through-Financial-Turbulence-and-Neural-Networks) (Souto & Moradi, 2023) | `6f620efd622af72def9fdd6fe3e6fedd7cd634fc` | ไม่มีไฟล์ license (สงวนสิทธิ์ทั้งหมดโดยปริยาย) | แนวคิด ablation ข้อมูลพื้นฐาน vs ข้อมูลความเสี่ยงเพิ่ม (Financial Turbulence) ภายใต้ LSTM เดียวกัน | ไม่ใช้ (ใช้แนวคิดการออกแบบเท่านั้น) | target เป็น realized volatility จาก OHLC (Yang–Zhang) ไม่ใช่ forward 5-day sample SD; ไม่มี license จึงไม่คัดลอกโค้ด |
| [zcakhaa/Deep-Learning-in-Quantitative-Trading](https://github.com/zcakhaa/Deep-Learning-in-Quantitative-Trading) (companion ของหนังสือ Zhang & Zohren, 2025) | `7c4ace779818b433097d14d490f8e1149bd3ec1c` | MIT | `Utilis/early_stopper.py`, Chapter 6 portfolio optimization | ไม่ใช้ (เขียน early stopping เอง) | `EarlyStopping` ใน repo ไม่บันทึก checkpoint เมื่อ epoch แรกเป็นค่าที่ดีที่สุด (ครั้งแรกตั้ง best_loss โดยไม่ save) และไม่คืนน้ำหนัก best ให้อัตโนมัติ; protocol ต้องคืนน้ำหนัก epoch ที่ val ต่ำสุด จึงเขียนใหม่ใน `training.train_one`; Chapter 6 เรียนรู้น้ำหนักพอร์ตโดยตรง ต่างจากการแยก forecast กับกฎลงทุนของเรา |
| [stevearchuleta/riskml-capstone](https://github.com/stevearchuleta/riskml-capstone) (แหล่ง GitHub ที่ sync ใน Project) | `fc1bf2a5fadc5f67e30cfe74a2286c33ab911dab` | Apache-2.0 | `riskml/features/transforms.py` (realized vol), `etl/market_data.py` (yfinance `auto_adjust=True`) | ไม่ใช้ | ใช้ daily **log** returns และ rolling vol ย้อนหลังเป็น feature; ไม่มี forward 5-day target แบบ purge ตามของเรา จึงใช้เป็นตัวอย่างเปรียบเทียบเท่านั้น |

### ไลบรารีที่ใช้เป็น dependency (ไม่ได้คัดลอกโค้ด)

| ไลบรารี | Commit/เวอร์ชันที่ตรวจ | License | ใช้ทำอะไร | การตรวจกับ protocol |
|---|---|---|---|---|
| [arch](https://github.com/bashtage/arch) | `04b6e283fd2e4f77adf02de8343481dbcb8290fc` (main), ทดสอบกับ arch 9.0.0 | NCSA/University of Illinois style (permissive) | ประมาณ GARCH(1,1) และ forecast variance หลาย horizon | ทดสอบใน `tests/test_baselines_and_metrics.py` ว่าค่าที่ได้เท่ากับ recursion มือ √(252/5·Σv)/100 และไม่ใช่ vol ของวันที่ 5 เพียงค่าเดียว |
| [yfinance](https://github.com/ranaroussi/yfinance) | `2492a853aee975b4f39f230ad763298f039e37ae` | Apache-2.0 | ดาวน์โหลดราคา `auto_adjust=True` และ `auto_adjust=False` (เพื่อตรวจ corporate actions) | ไม่ใช้ `repair=True` เพื่อไม่ให้ข้อมูลถูกแก้ไขโดยไม่บันทึก; ตรวจเงินปันผลซ้ำใน `corporate_actions_audit.csv` |
| PyTorch | ตามที่ติดตั้งใน Colab (บันทึกใน `pip_freeze.txt`) | BSD-3-Clause | LSTM, TransformerEncoder | positional encoding เขียนเองตามสูตร Vaswani et al. (2017) |
| scikit-learn | ตามที่ติดตั้ง | BSD-3-Clause | `average_precision_score`, `precision_recall_curve` | AP ใช้ forecast volatility เป็น score ไม่เรียกว่า probability |
| pandas_market_calendars | ตามที่ติดตั้ง | MIT | ปฏิทิน NYSE สำหรับตรวจ missing sessions | — |

### แหล่งข้อมูล

| ข้อมูล | URL | หมายเหตุ |
|---|---|---|
| ราคา ETF | Yahoo Finance chart API v8 ดึงตรง (`query1/query2.finance.yahoo.com/v8/finance/chart/<T>`) ไฟล์ JSON ต้นฉบับเก็บใน snapshot; yfinance เป็นทางเลือก | ไม่ใช่ point-in-time archive; adjusted prices อาจถูกผู้ให้บริการปรับย้อนหลัง จึงเก็บ raw snapshot + hash |
| VIX | https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv | ใช้ CLOSE, lag 1 วันทำการ; เทียบกับ Yahoo `^VIX` ใน `snapshot_metadata.json` |
| RF รายวัน | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip | หน่วยเปอร์เซ็นต์ → หาร 100; ใช้เฉพาะคำนวณ Sharpe |
