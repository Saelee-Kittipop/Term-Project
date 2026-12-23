# LSTM-Based Portfolio Volatility Forecasting and High-Risk Early Warning under Changing Market Conditions

**การพยากรณ์ความผันผวนของพอร์ตการลงทุนและการแจ้งเตือนช่วงความเสี่ยงสูงด้วย LSTM ภายใต้สภาวะตลาดที่เปลี่ยนแปลง**

Repo นี้มีเฉพาะส่วนที่ใช้รันการทดลอง formal_v2 คำอธิบายทั้งหมดอยู่ในไฟล์นี้

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saelee-Kittipop/Term-Project/blob/main/notebooks/colab_formal_v2.ipynb)

## 1. งานนี้ทำอะไร
พยากรณ์ความผันผวนของพอร์ตในอีก 5 วันทำการด้วย LSTM แล้วนำค่าพยากรณ์ไปใช้สองทาง:
1. แจ้งเตือนสัปดาห์ความเสี่ยงสูง
2. ปรับสัดส่วนการลงทุนแบบ volatility targeting

LSTM มีสามรุ่นตามเปเปอร์หลัก ต่างกันเฉพาะตัวแปรนำเข้า (ไฮเปอร์พารามิเตอร์ชุดเดียวกัน):
- **LSTM:** log returns + lagged volatility
- **LSTM-GARCH:** + ค่าพยากรณ์ความผันผวนจาก GARCH (ประมาณใน R)
- **LSTM-GARCH-VIX:** + ราคาปิด VIX → ผลของ VIX = LSTM-GARCH-VIX เทียบ LSTM-GARCH

เกณฑ์เปรียบเทียบคือ HV22, EWMA และ GARCH (ประมาณด้วย R/rugarch) รวมทั้งหมด 6 แบบจำลอง

| สัญลักษณ์ | ความหมาย |
|---|---|
| Y | ส่วนเบี่ยงเบนมาตรฐานตัวอย่าง (ddof=1) ของผลตอบแทนรายวันของพอร์ตอ้างอิง วัน t+1..t+5 × √252 |
| พอร์ต `b6040` | **พอร์ตเดียวในผลหลัก**: SPY 60% / IEF 40% ปรับสมดุลทุกวัน |
| พอร์ต `spy` | **ภาคผนวกเท่านั้น**: SPY อย่างเดียวแบบเปเปอร์หลัก รันแยก ค้นไฮเปอร์พารามิเตอร์ของตัวเองบนหน้าต่างแรกของ SPY |

## 2. ที่มาของทุกการออกแบบ
งานอ้างอิงหลักคือ **Roszyk & Ślepaczuk (2024), arXiv:2407.16780 [RS24]** ทุกค่าอยู่ใน `configs/formal_v2.yaml` พร้อมแหล่งอ้างอิงกำกับ

| ส่วน | ค่าที่ใช้ | ที่มา |
|---|---|---|
| ข้อมูล | Yahoo SPY/IEF/^GSPC, Cboe VIX, French RF ตั้งแต่ 3 ม.ค. 2000 | [RS24] |
| พอร์ต | 60/40 หุ้น/พันธบัตร | Harvey et al. (2018); Ambachtsheer (1987); Brinson et al. (1986) |
| ตัวแปรของ LSTM | log returns + lagged volatility 22 วัน (+ GARCH forecast) (+ VIX close), lookback 22, Min-Max fit บนชุดฝึก | [RS24] |
| GARCH feature | ค่าพยากรณ์ 5 วันจาก R ที่รู้ ณ วันนั้น: ช่วงก่อนทดสอบใช้พารามิเตอร์จากชุดฝึก, ช่วงทดสอบใช้การประมาณใหม่รายวัน | [RS24] (ใช้ GARCH เป็นตัวแปรนำเข้า) |
| แบ่งช่วง | หน้าต่างเลื่อน: ฝึก 3,024 / ตรวจสอบ 756 / ทดสอบ 252 วัน ฝึกใหม่ทุก 252 วัน | [RS24] |
| Purge | ตัด 5 origin ท้ายชุดฝึกและชุดตรวจสอบ | López de Prado (2018) |
| LSTM | MSE, Adam, batch 64, 100 epochs, early stopping patience 10, 3 seeds | [RS24] |
| ปรับไฮเปอร์พารามิเตอร์ | Optuna TPE 50 trials ครั้งเดียวต่อพอร์ตบนหน้าต่างแรก; objective = MSE ชุดตรวจสอบเฉลี่ยของ LSTM ทั้งสามรุ่น × 3 seeds (450 fits ต่อพอร์ต) แล้วใช้ค่าชุดเดียวกับทุกรุ่น; บันทึกลง `tuning/optuna.db` จึงทำต่อได้ถ้า Colab หลุด | [RS24] (จำนวนครั้งและช่วงค้นหา; เปเปอร์ปรับบน LSTM ธรรมดา); Akiba et al. (2019) |
| GARCH | R `rugarch`: เลือก order ด้วย AIC (p,q ≤ 4) บนชุดฝึก ประมาณใหม่ทุกวันในช่วงทดสอบ, normal QMLE + robust SE | [RS24]; Ghalanos (rugarch); Bollerslev & Wooldridge (1992) |
| ความแม่นยำ | QLIKE (หลัก), MSE, DM + HLN, MCS | Patton (2011); Diebold & Mariano (1995); Hansen et al. (2011) |
| ความเสี่ยง | VaR 1 วัน 95%/99%, Kupiec, Christoffersen | Kupiec (1995); Christoffersen (1998) |
| สัญญาณเตือน | ความเสี่ยงสูง = Y > P90 ของชุดฝึก; จุดตัดจาก loss μ·T1·P1 + (1−μ)·T2·P2, μ = 0.8 | Lo Duca & Peltonen (2013) (P90); Sarlin (2013); Holopainen & Sarlin (2017) |
| ปรับพอร์ต | w = min(1, σ_target/Ŷ), σ_target = ความผันผวนของชุดฝึก, เงินสดได้ RF, โซนไม่ซื้อขาย 5 จุดแล้วซื้อขายถึงขอบโซน, ต้นทุน 15 bps | Moreira & Muir (2017); Leland (1999); Ledoit & Wolf (2008) |

**ส่วนที่ต่างจากเปเปอร์หลัก (พร้อมเหตุผล)**
- **Y มองไปข้างหน้า 5 วัน:** เป้าหมายของเปเปอร์หลักซ้อนกับข้อมูลที่รู้แล้ว
- **มี purge:** จำเป็นเพราะ Y ยาว 5 วัน
- **Optuna แทน random search:** อาจารย์ขอ
- **Softplus แทน ReLU:** ให้ค่าพยากรณ์เป็นบวกเสมอ เพราะ QLIKE และ VaR ต้องใช้
- **เลือก order ของ GARCH ครั้งเดียวต่อหน้าต่าง:** ถ้าเลือกทุกวันต้องฟิตราว 86,000 ครั้ง
- **P90 ของชุดฝึก แทน P90 ของทั้งตัวอย่าง:** Lo Duca & Peltonen (2013) ใช้ทั้งตัวอย่าง ซึ่งเป็น look-ahead ในงานพยากรณ์
- **ไม่ใช้ HAR / HAR-IV:** ไม่อยู่ในเปเปอร์หลัก โค้ดยังอยู่ เปิดได้ด้วย `baselines.har: true` ใน config
- **เวลาของ VIX:** ใช้ราคาปิด VIX วัน t ตามเปเปอร์หลัก ราคาปิดนี้คำนวณถึง 16:15 ET ช้ากว่าราคาปิด ETF 15 นาที จึงรัน robustness ด้วย VIX วัน t−1 (`configs/robust_vix_lag1.yaml`)

## 3. วิธีรัน (Colab)
1. อัปโหลดไฟล์เข้า `MyDrive/vix_term_project/input_files/`:
   - `volvix_yahoo_chart_SPY.json`
   - `volvix_yahoo_chart_IEF.json`
   - `volvix_yahoo_chart_GSPC.json`
   - `VIX_History.csv`
   - `F-F_Research_Data_Factors_daily.csv` (หรือ `_CSV.zip`)
2. เปิด notebook จากปุ่ม Colab ด้านบน เลือก T4 GPU แล้วกด Run all
3. ถ้า Colab หลุด ให้กด Run all ใหม่ ระบบจะข้ามงานที่บันทึกลง Drive แล้ว

**GARCH ใน R:** notebook ติดตั้ง R และ `rugarch` ให้เอง แล้วรัน `r/garch_formal_v2.R` ในขั้น `garch_r` (CPU) ก่อน LSTM
ถ้าอยากรันใน RStudio แทน:
1. บน Colab รันเซลล์ต่อ Drive, ดึงโค้ด และตรวจไฟล์ แล้วรันเซลล์ "สร้างเฉพาะข้อมูลสำหรับ R" (`--stages data`)
2. ดาวน์โหลดโฟลเดอร์ `runs/formal_v2/data/` จาก Drive มาไว้ในโฟลเดอร์ `formal_v2` บนเครื่อง และดาวน์โหลด `r/garch_formal_v2.R` จาก GitHub
3. ใน RStudio: `install.packages("rugarch")` แก้ `RUN_DIR` บรรทัดบนของสคริปต์ให้ชี้โฟลเดอร์ `formal_v2` แล้วกด Source
4. อัปโหลดโฟลเดอร์ `garch_r/` ที่ได้กลับไปไว้ใน `runs/formal_v2/` บน Drive แล้วกด Run all บน Colab ระบบจะใช้ผลจาก R ที่มีอยู่

ลิงก์ดาวน์โหลดไฟล์ Yahoo (ช่วง 1999-01-01 ถึง 2026-11-30 ใช้เฉพาะตั้งแต่ปี 2000):
`https://query1.finance.yahoo.com/v8/finance/chart/<SPY|IEF|%5EGSPC>?period1=915148800&period2=1796083200&interval=1d&events=div%7Csplit&includeAdjustedClose=true`

Robustness (ไม่บังคับ รันหลังผลหลักเสร็จ ใช้เวลาเท่าการรันหลัก):
`python run.py --inputs $INPUTS --root $ROOT --run-name formal_v2_vixlag1 --override configs/robust_vix_lag1.yaml`

ภาคผนวก SPY (รันแยก ค้นไฮเปอร์พารามิเตอร์ของตัวเอง):
`python run.py --inputs $INPUTS --root $ROOT --run-name formal_v2_spy --override configs/appendix_spy.yaml`

`configs/formal_v2.yaml` **ตรึงแล้ว (`status: FROZEN`) เมื่อ 23 ธ.ค. 2026** ก่อนการรันจริงครั้งแรก การแก้ไฟล์นี้หลังจากนี้นับเป็น protocol เวอร์ชันใหม่ และต้องรายงานในเล่ม

## 4. ผลลัพธ์ที่ได้ (`runs/formal_v2/`)
| ไฟล์ | เนื้อหา | ใช้ในเล่ม |
|---|---|---|
| `manifest.json` | commit, sha256 ของไฟล์ input, config hash, GPU | ภาคผนวก |
| `data/data_report.json` | ช่วงข้อมูล การตรวจคุณภาพ หน้าต่างทุกรอบ การเทียบ Y จาก ^GSPC กับ SPY | 3.1, 3.5 |
| `diagnostics/` | ADF/PP/KPSS/ZA, Jarque-Bera, Ljung-Box, ARCH-LM บนชุดฝึกหน้าต่างแรก | 4.1 |
| `garch_r/T_R0_<arm>_pre_garch.csv` | ทดสอบผล ARCH ก่อนฟิต (ARCH-LM, Ljung-Box r², Jarque-Bera) ทุกชุดฝึก | 4.1 |
| `garch_r/T_R1_<arm>_aic_grid.csv` | AIC/BIC ของทุก (p,q) ทุกหน้าต่าง = หลักฐานการเลือก order | 3.6, ภาคผนวก |
| `garch_r/T_R2_<arm>_selected.csv` | order ที่เลือก, พารามิเตอร์ + robust SE, persistence, half-life, ทดสอบ residual | 4.1, ภาคผนวก |
| `garch_r/T_R3_<arm>_test_refits.csv` | การประมาณใหม่รายวันในช่วงทดสอบ (จำนวนที่ไม่ converge) | ภาคผนวก |
| `garch_r/R_observations.txt`, `R_F1–F3_*.png` | สรุปข้อสังเกตอัตโนมัติ, heatmap AIC, กราฟวินิจฉัย, order รายหน้าต่าง | 4.1, ภาคผนวก |
| `tuning/optuna.json` | trials ทั้งหมดและค่าที่เลือก | 3.6 |
| `results/T1_<arm>_accuracy.csv` | QLIKE, MSE, RMSE, MAE, log-RMSE | 4.2 |
| `results/T2_<arm>_diebold_mariano.csv` | DM ทุกคู่ (LSTM ทุกรุ่นเทียบกันเองและเทียบ HV/EWMA/GARCH) + CI ของคู่ VIX | 4.2–4.3 |
| `results/T3_<arm>_mcs_qlike.csv` | Model Confidence Set | 4.2 |
| `results/T4_<arm>_qlike_by_window.csv` | QLIKE แยกตามหน้าต่างทดสอบ | 4.4 |
| `results/T5_<arm>_var.csv` | VaR | 4.5 |
| `results/T6_<arm>_alerts.csv` | Confusion matrix, recall, precision, F1, AP, อัตราเตือนผิด FP/(FP+TN), สัดส่วนสัญญาณที่ผิด, Sarlin loss (+ ความไวของ τ และ μ) | 4.6 |
| `results/T7_vix_ablation_holm.csv` | p-value ของคู่ VIX (LSTM-GARCH-VIX − LSTM-GARCH) | 4.3 |
| `results/T8_backtest.csv`, `T9_backtest_sensitivity.csv` | CAGR, Sharpe, MaxDD, turnover, ต้นทุน, Sharpe test | 4.7 |
| `figures/F1–F5_<arm>_*.png` | ข้อมูล, พยากรณ์, QLIKE รายหน้าต่าง, confusion matrix, NAV | บทที่ 4 |

## 5. โครงสร้าง repo
```
run.py                       จุดเริ่มรัน (python run.py --help)
configs/formal_v2.yaml       pre-registration: ทุกค่าพร้อมแหล่งอ้างอิง (ผลหลัก: พอร์ต 60/40)
configs/appendix_spy.yaml    ภาคผนวก: พอร์ต SPY (Optuna study แยก)
configs/synthetic_test.yaml  ค่าขนาดเล็กสำหรับทดสอบระบบด้วยข้อมูลสังเคราะห์
src/volvix/data.py           อ่านไฟล์ Yahoo/Cboe/French → panel, Y, ตรวจคุณภาพ
src/volvix/windows.py        หน้าต่างเลื่อน + purge + ตรวจการซ้อนของ Y
src/volvix/baselines.py      HV, EWMA (+ GARCH ใน Python และ HAR สำหรับตรวจทาน, ปิดอยู่)
r/garch_formal_v2.R          GARCH ด้วย rugarch: เลือก AIC, พยากรณ์, ทดสอบวินิจฉัย, กราฟ
src/volvix/lstm.py           LSTM, Min-Max scaler, Optuna
src/volvix/evaluate.py       QLIKE, DM, MCS, VaR, สัญญาณเตือน, backtest, Sharpe test
src/volvix/pipeline.py       ลำดับขั้นตอนและการบันทึกผล
src/volvix/figures.py        กราฟ F1–F5
notebooks/colab_formal_v2.ipynb
tests/test_core.py           target, purge, scaler, จุดตัด, จังหวะเวลาของ backtest
```
ทดสอบในเครื่อง:
```bash
python -m pytest -q
python run.py --synthetic --root /tmp/vx --run-name synth   # ต้องมี R + rugarch
```
ตรวจกับข้อมูลสังเคราะห์ (หน้าต่างแรก แขน b6040) แล้ว: ค่าพยากรณ์ GARCH จาก R กับจาก Python (`arch`) ต่างกันไม่เกิน 0.04 จุดร้อยละของความผันผวนต่อปี (ตรวจโค้ดเท่านั้น ผลในเล่มใช้ R)

## 6. งานก่อนหน้า
formal_v1 (พอร์ต 5 ETF ปี 2008–2025) เป็นการศึกษานำร่อง ดูโค้ดและ protocol ได้ที่ commit `892dcc7`

## 7. การใช้ Generative AI
โค้ดเขียนโดยใช้ Claude (Anthropic) ช่วยตาม protocol ข้างต้น ผู้วิจัยเป็นผู้รันการทดลองและรับผิดชอบผลและข้อสรุปเอง
