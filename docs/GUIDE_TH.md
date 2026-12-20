# คู่มือการรัน ส่งต่อผล และทำรายงาน

รวมจากคู่มือเดิม 3 ไฟล์ (COLAB_RUN_TH, HANDOVER_GUIDE_TH, HANDOFF_SLIDES_REPORT_TH) เนื้อหาเดิมไม่เปลี่ยน


## คู่มือรันบน Google Colab และรายการผลลัพธ์ที่ต้องส่งกลับ

### ก่อนเริ่ม
1. เปิด notebook จากลิงก์ **Open in Colab** ใน README (ลิงก์ผูกกับ commit ที่ตรึงไว้)
2. Runtime → Change runtime type → **T4 GPU**
3. ผลทั้งหมดจะอยู่ที่ `MyDrive/vix_term_project/` (ข้อมูลดิบ, checkpoints, ผลลัพธ์) ไม่มีอะไรเก็บใน Git

### ขั้นตอน (รันทีละ cell ตามลำดับ)
| ข้อ | ทำอะไร | เวลาโดยประมาณ | ต้องตรวจอะไร |
|---|---|---|---|
| 0 | mount Drive, clone repo ที่ commit ที่ตรึงไว้, ติดตั้ง arch/yfinance/pandas_market_calendars | 1–2 นาที | ข้อความ `repository pinned at <commit>` |
| 1 | pytest (ข้อมูลสังเคราะห์) | < 1 นาที | ต้องผ่านทั้งหมด ถ้าไม่ผ่านให้หยุดและส่ง log |
| 2 | ตรวจ SHA-256 ของไฟล์ 8 ไฟล์ใน `MyDrive/vix_term_project/input_files/` (Yahoo chart JSON 6 ไฟล์, Cboe `VIX_History.csv`, French RF) เทียบกับไฟล์ของ formal_v1 → สร้าง raw snapshot `FILES_*` แล้วรัน smoke (train/validation เท่านั้น) | 1–3 นาที | ทุกไฟล์ขึ้น `OK`, `sample counts match formal_v1: True`, alignment checks ต้อง `True` ทุกแถว |
| 3 | formal: data + baselines (ใช้ snapshot เดียวกับ smoke) | < 1 นาที | GARCH `converged: true` |
| 4 | train 48 runs | ประมาณ 30–90 นาที (ขึ้นกับ early stopping) | `completed 48` |
| 5 | freeze | < 1 นาที | τ, config ที่เลือก, cutoffs, validation metrics |
| 6 | เปิด test ครั้งเดียว, backtest, กราฟ, handover | 2–5 นาที | ตาราง test และ handover ภาษาไทย |
| 7 | mirror ไป Google Sheets | < 1 นาที | URL ของ spreadsheet |
| 8 | สร้าง `bundle_formal_colab_v1.zip` และดาวน์โหลด | < 1 นาที | ไฟล์ zip |

เวลาข้อ 4 เป็นการประมาณจากการรันบน CPU ในการทดสอบของผู้พัฒนาด้วยข้อมูลสังเคราะห์ ยังไม่ได้วัดบน T4 จริง

### ถ้า Colab หลุดกลางทาง
รันข้อ 0 ใหม่ แล้วรัน cell ที่ค้างซ้ำ: training ข้าม run ที่เสร็จแล้วและทำต่อจาก `last.pt` ของ run ที่ค้าง; stage อื่นอ่านไฟล์จาก Drive เดิม

### ถ้าไม่มีไฟล์ใน input_files หรือ hash ไม่ตรง
อัปโหลดไฟล์จาก `Desktop/Term Project/data` ไปที่ `MyDrive/vix_term_project/input_files/` โดยใช้ชื่อเดิมทุกตัวอักษร และอย่าเปิดหรือแปลงเป็น Google Sheets cell ข้อ 2 จะหยุดถ้า hash ไม่ตรง ส่วนการดาวน์โหลดตรงจาก Yahoo ยังทำได้ด้วย `scripts/download_data.py` (ด้านล่าง) แต่จะเป็นข้อมูลชุดใหม่ที่ห้ามปนกับ formal_v1

### ถ้าดาวน์โหลดข้อมูลไม่สำเร็จ (กรณีใช้ scripts/download_data.py)
Yahoo อาจตอบ 429 (จำกัดอัตรา) โค้ดจะลองใหม่ 5 ครั้งสลับ query1/query2 แล้วหยุดพร้อม error (ไม่สร้างข้อมูลแทน) ให้รอสักครู่แล้วรันข้อ 2 ใหม่ หรือใช้ yfinance แทนด้วย `--override configs/source_yfinance.yaml` หากแหล่งใดเข้าไม่ได้เลย สามารถวางไฟล์ชื่อเดียวกันใน `MyDrive/vix_term_project/manual/` แล้วเพิ่ม `--manual-dir` ในคำสั่ง ไฟล์นั้นจะถูกบันทึกเป็น `source: manual` ใน metadata

### สิ่งที่ต้องส่งกลับ (output bundle)
ส่ง **`bundle_formal_colab_v1.zip`** ไฟล์เดียว (สร้างในข้อ 8; อยู่ที่ `MyDrive/vix_term_project/`) โดยแนบในแชตหรือวางในโฟลเดอร์ Term Project ภายในประกอบด้วย:

- `runs/formal_v1/run_manifest.json` — commit, config hash, data hashes, seeds, เวลารัน, สถานะทุก stage
- `runs/formal_v1/config_frozen.yaml`, `environment/pip_freeze.txt`, `environment/environment.json`
- `runs/formal_v1/processed/*.csv|json` — step log (จำนวนแถวก่อน/หลัง), exclusion log, corporate actions audit, data quality
- `runs/formal_v1/dataset/*.csv|json` — split manifest, alignment checks, ตัวอย่างวันที่
- `runs/formal_v1/scalers/*.json`, `baselines/*.csv|json`
- `runs/formal_v1/training/grid_summary.csv` และ `history.csv`, `status.json` ของทุก run
- `runs/formal_v1/frozen/freeze.json`, `validation/*.csv`
- `runs/formal_v1/test/*.csv` — forecasts, metrics, รายปี, subgroup, per-seed, paired bootstrap, ผลเสริม DM/VaR
- `runs/formal_v1/backtest/*.csv` — NAV รายวัน, น้ำหนัก, ต้นทุน, สรุปผลทุกต้นทุน
- `runs/formal_v1/figures/*.png|svg`, `figures/data/*.csv`, `figure_manifest.csv`
- `runs/formal_v1/reports/data_quality_report_th.md`, `handover_th.md`
- `runs/smoke_v1/...` (ผล smoke), `data/raw/<snapshot>/snapshot_metadata.json`, `pytest_*.log`, `smoke.log`, `formal.log`

Checkpoints (`best.pt`) และไฟล์ parquet อยู่ใน Drive และไม่อยู่ใน bundle เพราะมีขนาดใหญ่ hash ของ checkpoints ที่ใช้จริงอยู่ใน `freeze.json`

## คู่มือส่งต่อผลเพื่อเขียนรายงานและทำสไลด์

หลังรันข้อ 6 ใน Colab ระบบสร้าง `runs/formal_v1/reports/handover_th.md` จากไฟล์ผลจริงโดยอัตโนมัติ เอกสารนี้บอกว่าแต่ละตาราง/ภาพในบทที่ 4 ของร่างรายงานมาจากไฟล์ใด

| ส่วนของรายงาน | ไฟล์ต้นทาง (ใน run directory) | หมายเหตุ |
|---|---|---|
| ตารางสถานะการทดลอง (ตัวอย่างสุทธิ, สัดส่วน high risk) | `dataset/split_manifest.csv`, `reports/high_risk_share_by_split.csv` | ตัวอย่างสุทธิหลัง purge |
| สถิติเชิงพรรณนา | `reports/descriptive_stats_by_split.csv`, `reports/data_quality_report_th.md` | returns, target, VIX แยก split |
| ภาพข้อมูล (returns, target, VIX, เส้นแบ่ง, τ) | `figures/F01_data_overview.*`, `figures/data/F01_data_overview.csv` | |
| สหสัมพันธ์ training | `figures/F02_train_return_correlation.*` | |
| ตารางผลการพยากรณ์ (MAE, RMSE, log-RMSE, QLIKE) | `test/test_metrics.csv` | MAE/RMSE หน่วย percentage points |
| ผลต่างจากการเพิ่ม VIX + CI | `test/test_paired_bootstrap.csv` (แถว `primary=True`), `figures/F05_*` | ค่าลบ = model_a ดีกว่า |
| ผลราย seed | `test/test_metrics_per_seed.csv`, `validation/validation_metrics_per_seed.csv` | ห้ามเลือกเฉพาะ seed ที่ดีที่สุด |
| ผลรายปี 2020–2025 | `test/test_metrics_by_year.csv` | |
| ภาพ actual vs forecast | `figures/F04_test_forecast_vs_actual.*` | แกนเดียวกันทุกโมเดล |
| Learning curves, best epoch, params, เวลา, memory | `figures/F03_learning_curves.*`, `training/grid_summary.csv` | |
| การเลือก hyperparameters | `frozen/selection.json`, `figures/F10_validation_grid.*` | |
| ตารางผลการแจ้งเตือน (Precision, Recall, F1, AP, false alerts/100) | `test/test_metrics.csv` คอลัมน์ `alert_*` | τ และ cutoffs ใน `frozen/freeze.json` |
| Confusion matrices, PR curves | `figures/F06_*`, `figures/F07_*` | เส้นอ้างอิง = prevalence |
| Subgroup trailing vol ≤ τ | `test/test_alert_subgroup_low_trailing_vol.csv` | ระบุ n |
| ตารางผลทางเศรษฐศาสตร์ | `backtest/backtest_summary.csv` (`is_base_cost=True`) | รวม static comparator และ sensitivity 5/20 bps |
| NAV/drawdown, น้ำหนัก SHY/หุ้น | `figures/F08_*`, `figures/F09_*`, `backtest/backtest_daily.csv` | เริ่ม NAV 100 เท่ากันทุกกลยุทธ์ |
| ผลเสริม (นอก protocol หลัก) | `test/supplementary_diebold_mariano.csv`, `test/supplementary_var_backtest.csv` | ระบุว่าเป็นผลเสริม |

### โครงสไลด์ที่แนะนำ
1. คำถามวิจัยและพอร์ต (ภาพที่ 1–3 ในร่างรายงาน)
2. ข้อมูลและการป้องกัน leakage (F01, split manifest, alignment checks)
3. โมเดลและการเลือก hyperparameter (F10, F03)
4. RQ1: forecast accuracy (test_metrics, F04)
5. RQ2: ประโยชน์ของ VIX (paired bootstrap, F05)
6. Alerts (F06, F07)
7. RQ3: ผลการลงทุนหลังต้นทุน (backtest_summary, F08, F09)
8. ข้อจำกัดและงานต่อยอด

## คู่มือส่งมอบรายงานและสไลด์ (run formal_v1)

### ไฟล์ที่ส่งมอบ
| ไฟล์ | คำอธิบาย |
|---|---|
| `report_updated_th.docx` / `.pdf` | รายงานฉบับปรับปรุง 3 ภาษาไทย 30 หน้า 5 บท ภาคผนวก ก–ฉ ภาพ 18 ภาพ ตาราง 17 ตาราง |
| Google Doc "รายงานฉบับปรับปรุง 3 – ผลการทดลองจริง formal_v1" | สำเนาที่แปลงจาก DOCX ใน Drive ส่วนร่างต้นฉบับ (ฉบับปรับปรุง 2) ไม่ถูกแก้ไข |
| `slides_updated_th.pptx` / `.pdf` | สไลด์ 16:9 จำนวน 19 สไลด์หลักและภาคผนวก 4 สไลด์ มีบันทึกผู้บรรยายภาษาไทยทุกสไลด์ |
| `source_map.csv` | แผนที่จากตาราง/ภาพแต่ละชิ้นไปยังไฟล์ข้อมูล สคริปต์ run ID และ commit (มีแท็บเดียวกันใน Google Sheet) |
| `build_content.py`, `build_docx.js`, `build_pptx.js` | สคริปต์ที่สร้างตัวเลข รายงาน และสไลด์จากไฟล์ CSV/JSON ของ run เดียวกัน |

### หลักฐานที่ใช้
- ใช้เพียง run เดียวคือ `formal_v1` ที่ commit `892dcc7` และ snapshot `FILES_20261118T215048Z`
- ภาพ F11–F15 และ permutation importance มาจาก post-hoc analysis ที่ commit `fc0476d` โดยอ่าน run ที่ตรึงแล้ว ไม่มีการฝึกใหม่
- `smoke_v1` ใช้ตรวจว่าโค้ดทำงานเท่านั้น และไม่ปรากฏเป็นผลในรายงาน
- ได้ตรวจตัวเลขหลักในรายงาน สไลด์ และ Google Sheet เทียบกับ `test_metrics.csv` และ `backtest_summary.csv` แล้ว ตรงกันทุกค่า

### นำเข้า Canva (ต้องทำเอง)
ระบบไม่อนุญาตให้ผู้ช่วยอัปโหลดไฟล์ที่ AI สร้างเข้า Canva โดยตรง จึงยังไม่มีงานออกแบบใน Canva ให้ทำตามขั้นตอนนี้
1. เปิด Canva แล้วไปที่ Create a design → Import file (หรือลากไฟล์ลงหน้า Home)
2. เลือก `slides_updated_th.pptx` Canva จะแปลงเป็นงานนำเสนอที่แก้ไขได้ และบันทึกผู้บรรยายจะอยู่ใน Notes
3. ตรวจฟอนต์: ไฟล์ใช้ Sarabun ซึ่งมีใน Canva ถ้าตัวอักษรไทยเพี้ยน ให้เลือกข้อความทั้งหมดแล้วเปลี่ยนเป็น Sarabun
4. ภาพกราฟเป็นภาพจากข้อมูลจริง ห้ามแก้ตัวเลขบนภาพ ถ้าต้องวาดใหม่ให้ใช้ CSV ใน `figures/data/` ของ bundle
5. แก้ "ผู้จัดทำ: รอระบุ" ในสไลด์แรกและหน้าปกรายงาน

### สิ่งที่ผู้จัดทำต้องทำก่อนส่ง
- ใส่ชื่อและรหัสนักศึกษา
- อ่านข้อความเปิดเผยการใช้ Generative AI (ภาคผนวก จ) และปรับให้ตรงกับข้อกำหนดของผู้สอน
- ตรวจเอกสารอ้างอิงกับต้นฉบับ
- หากจะรันซ้ำบน Colab GPU ผลจะเป็น run ใหม่ ห้ามนำมาปนกับ formal_v1
