# LSTM-Based Portfolio Volatility Forecasting and High-Risk Early Warning under Changing Market Conditions

**การพยากรณ์ความผันผวนของพอร์ตการลงทุนและการแจ้งเตือนช่วงความเสี่ยงสูงด้วย LSTM ภายใต้สภาวะตลาดที่เปลี่ยนแปลง**

Repo นี้เก็บโค้ดที่ใช้รันการทดลองของวิทยานิพนธ์ (formal_v2) ผลในเล่มมาจากโค้ดรุ่น `72a8a62`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saelee-Kittipop/Term-Project/blob/main/notebooks/colab_formal_v2.ipynb)

## 1. ภาพรวม

งานนี้พยากรณ์ความผันผวนของพอร์ต 60/40 (SPY 60% / IEF 40%) ในอีก 5 วันทำการด้วย LSTM แล้วนำค่าพยากรณ์ไปใช้สองทาง คือแจ้งเตือนช่วงความเสี่ยงสูง และปรับสัดส่วนการลงทุนตามเป้าหมายความผันผวน (ส่วนขยาย)

LSTM มีสามรุ่นตาม Roszyk & Ślepaczuk (2024) ใช้ไฮเปอร์พารามิเตอร์ชุดเดียวกันและต่างกันเฉพาะตัวแปรนำเข้า

| รุ่น | ตัวแปรนำเข้า |
|---|---|
| LSTM | log return, ความผันผวนย้อนหลัง 22 วัน |
| LSTM-GARCH (ไม่มี VIX) | + ค่าพยากรณ์ความผันผวนจาก GARCH |
| LSTM-GARCH (มี VIX) | + ราคาปิด VIX |

ผลของ VIX วัดจากการเทียบรุ่นที่มี VIX กับรุ่นที่ไม่มี VIX แบบจำลองเปรียบเทียบคือ HV22, EWMA (λ = 0.94) และ GARCH ซึ่งประมาณด้วย R

ตัวแปรตาม Y คือส่วนเบี่ยงเบนมาตรฐานตัวอย่าง (ddof = 1) ของผลตอบแทนรายวันของพอร์ตในวัน t+1 ถึง t+5 คูณ √252

## 2. การออกแบบ

ทุกค่าอยู่ใน `configs/formal_v2.yaml` พร้อมแหล่งอ้างอิงกำกับ และตรึงไว้ (`status: FROZEN`) เมื่อ 23 ธ.ค. 2026 ก่อนการรันจริง

| ส่วน | ค่าที่ใช้ | ที่มา |
|---|---|---|
| ข้อมูล | SPY, IEF, ^GSPC จาก Yahoo, VIX จาก Cboe, อัตราปราศจากความเสี่ยงจาก Kenneth French; พอร์ตเริ่ม 31 ก.ค. 2002 (วันแรกที่ IEF มีผลตอบแทน) ถึง 31 ธ.ค. 2025 | Roszyk & Ślepaczuk (2024) |
| การแบ่งข้อมูล | หน้าต่างเลื่อน ฝึก 3,024 / ตรวจสอบ 756 / ทดสอบ 252 วัน, ตัด 5 วันท้ายชุดฝึกและชุดตรวจสอบ (purge) | Roszyk & Ślepaczuk (2024); López de Prado (2018) |
| LSTM | lookback 22, Min-Max จากชุดฝึก, MSE, Adam, batch 64, 100 epochs, patience 10, 3 seeds, ชั้นผลลัพธ์ softplus | Roszyk & Ślepaczuk (2024) |
| ไฮเปอร์พารามิเตอร์ | Optuna TPE 50 trials บนหน้าต่างแรก, ค่าเป้าหมายคือ MSE ชุดตรวจสอบเฉลี่ยของ LSTM ทั้งสามรุ่น × 3 seeds | Akiba et al. (2019) |
| GARCH | rugarch, เลือก (p,q) ≤ 4 ด้วย AIC บนชุดฝึก, ประมาณใหม่ทุกวันในชุดทดสอบ, normal QMLE + robust SE | Roszyk & Ślepaczuk (2024); Bollerslev & Wooldridge (1992) |
| ความแม่นยำ | QLIKE (ตัวชี้วัดหลัก), Diebold–Mariano + HLN, Model Confidence Set | Patton (2011); Hansen et al. (2011) |
| VaR | VaR 1 วัน 95% และ 99%, Kupiec, Christoffersen | Kupiec (1995); Christoffersen (1998) |
| การแจ้งเตือน | ช่วงความเสี่ยงสูง = Y เกินเปอร์เซ็นไทล์ที่ 90 ของชุดฝึก, เลือกจุดตัดจาก Sarlin loss ที่ μ = 0.8 | Lo Duca & Peltonen (2013); Holopainen & Sarlin (2017) |
| ปรับพอร์ต | w = min(1, σ_target / Ŷ), โซนไม่ซื้อขาย 5 จุด, ต้นทุน 15 bps, ตัวชี้วัดหลักคือ Sharpe Ratio | Moreira & Muir (2017); Leland (1999); Jaconetti et al. (2010) |

จุดที่ต่างจากงานอ้างอิงหลัก
- Y มองไปข้างหน้า 5 วัน เพราะตัวแปรตามของงานอ้างอิงหลักซ้อนกับข้อมูลนำเข้า
- มี purge เพราะ Y ครอบคลุม 5 วัน
- ใช้ Optuna แทน random search ตามคำแนะนำของอาจารย์ และค้นหาจาก LSTM ทั้งสามรุ่นร่วมกัน
- ใช้ softplus แทน ReLU เพื่อให้ค่าพยากรณ์เป็นบวกเสมอ ซึ่ง QLIKE และ VaR ต้องใช้
- เลือกอันดับของ GARCH ครั้งเดียวต่อหน้าต่าง (ถ้าเลือกทุกวันต้องประมาณราว 86,000 ครั้ง)
- ใช้เปอร์เซ็นไทล์ของชุดฝึกแทนของทั้งตัวอย่าง เพื่อไม่ใช้ข้อมูลในอนาคต

## 3. วิธีรัน

1. วางไฟล์ข้อมูล 5 ไฟล์ไว้ใน `MyDrive/vix_term_project/input_files/`
   - `volvix_yahoo_chart_SPY.json`, `volvix_yahoo_chart_IEF.json`, `volvix_yahoo_chart_GSPC.json`
   - `VIX_History.csv`
   - `F-F_Research_Data_Factors_daily.csv` (หรือ `_CSV.zip`)
2. เปิด notebook จากปุ่ม Colab ด้านบน ตั้ง Runtime เป็น T4 GPU แล้วรันทีละขั้นตามหัวข้อใน notebook
3. ถ้า Colab หลุด ให้รันขั้นที่ 1–3 ใหม่ แล้วรันขั้นที่ค้างอยู่ต่อ ระบบจะข้ามงานที่บันทึกลง Drive แล้ว

GARCH ประมาณด้วย R ได้สองวิธี คือติดตั้ง R บน Colab (ขั้นที่ 4ก) หรือรัน `r/garch_formal_v2.R` ใน RStudio (ขั้นที่ 4ข) งานนี้ใช้ RStudio (R 4.6.2, rugarch 1.5-6) ก่อนใช้ผลจาก RStudio ระบบจะตรวจค่า md5 ว่าผล R คำนวณจากข้อมูลชุดเดียวกับที่ Colab สร้าง

ไฟล์ Yahoo ดาวน์โหลดจาก
`https://query1.finance.yahoo.com/v8/finance/chart/<SPY|IEF|%5EGSPC>?period1=915148800&period2=1796083200&interval=1d&events=div%7Csplit&includeAdjustedClose=true`

การรันเพิ่ม
```bash
# การทดสอบความทนทาน: ใช้ราคาปิด VIX ของวันก่อนหน้า (ใช้ไฮเปอร์พารามิเตอร์ของการทดลองหลัก)
python run.py --inputs $INPUTS --root $ROOT --run-name formal_v2_vixlag1 --override configs/robust_vix_lag1.yaml
# ภาคผนวก จ: พอร์ต SPY (ค้นหาไฮเปอร์พารามิเตอร์แยก)
python run.py --inputs $INPUTS --root $ROOT --run-name formal_v2_spy --override configs/appendix_spy.yaml
```

## 4. ไฟล์ผลลัพธ์ (`runs/formal_v2/`)

| ไฟล์ | เนื้อหา | ใช้ในเล่ม |
|---|---|---|
| `manifest.json` | รุ่นของโค้ด, SHA-256 ของไฟล์ข้อมูล, hash ของ config, GPU | ภาคผนวก ค |
| `data/data_report.json` | ช่วงข้อมูล, การตรวจคุณภาพ, หน้าต่างทุกรอบ | 3.1, 3.5 |
| `diagnostics/` | ADF, PP, KPSS, Zivot–Andrews บนชุดฝึกหน้าต่างแรก | 4.1 |
| `garch_r/T_R0`–`T_R3`, `R_F1`–`R_F3` | การทดสอบก่อนประมาณ, AIC ทุก (p,q), แบบจำลองที่เลือกและการตรวจส่วนเหลือ, การประมาณใหม่รายวัน | 4.1, ภาคผนวก ง |
| `tuning/optuna.json` | ผลทุก trial และค่าที่เลือก | 3.6, ภาคผนวก ข |
| `results/T1`–`T3` | QLIKE และตัวชี้วัดอื่น, Diebold–Mariano, MCS | 4.2 |
| `results/T4` | QLIKE แยกตามหน้าต่างทดสอบ | 4.3, ภาคผนวก ช |
| `results/T5`, `T6` | VaR, การแจ้งเตือน | 4.4–4.5 |
| `results/T7` | ผลของ VIX | 4.6 |
| `results/T8`, `T9` | การปรับน้ำหนักพอร์ตและการทดสอบความไว | 4.7 |
| `figures/F1`–`F5` | ภาพในบทที่ 4 | บทที่ 4 |
| `forecasts/` | ค่าพยากรณ์รายวันทุกแบบจำลอง | ใช้ตรวจตัวเลขในเล่ม |

## 5. โครงสร้าง repo

```
run.py                        จุดเริ่มรัน (python run.py --help)
configs/formal_v2.yaml        การตั้งค่าที่ตรึงไว้ (พอร์ต 60/40)
configs/robust_vix_lag1.yaml  การทดสอบความทนทาน: VIX วันก่อนหน้า
configs/appendix_spy.yaml     ภาคผนวก จ: พอร์ต SPY
configs/synthetic_test.yaml   ค่าขนาดเล็กสำหรับทดสอบโค้ดด้วยข้อมูลสังเคราะห์
src/volvix/data.py            อ่านไฟล์ข้อมูล สร้าง panel และ Y ตรวจคุณภาพข้อมูล
src/volvix/windows.py         หน้าต่างเลื่อน purge และการตรวจว่า Y ไม่ซ้อนกัน
src/volvix/baselines.py       HV22, EWMA (และ GARCH/HAR ใน Python ซึ่งปิดไว้)
r/garch_formal_v2.R           GARCH ด้วย rugarch: เลือกอันดับ พยากรณ์ ตรวจส่วนเหลือ
src/volvix/lstm.py            LSTM, Min-Max scaler, Optuna
src/volvix/evaluate.py        QLIKE, DM, MCS, VaR, การแจ้งเตือน, backtest, Sharpe test
src/volvix/pipeline.py        ลำดับขั้นตอนและการบันทึกผล
src/volvix/figures.py         ภาพ F1–F5
notebooks/colab_formal_v2.ipynb
tests/test_core.py            ตรวจ Y, purge, scaler, จุดตัดการแจ้งเตือน และจังหวะเวลาของ backtest
```

ทดสอบในเครื่อง
```bash
python -m pytest -q
python run.py --synthetic --root /tmp/vx --run-name synth   # ต้องมี R และ rugarch
```

## 6. หมายเหตุ

- การศึกษานำร่อง (formal_v1 พอร์ต 5 ETF ปี 2008–2025) รันซ้ำได้จาก commit `892dcc7`
- ผู้วิจัยเป็นผู้กำหนดคำถามและการออกแบบการวิจัย รันการทดลอง และตรวจสอบผลทั้งหมด โดยใช้ Claude (Anthropic) เป็นเครื่องมือช่วยพัฒนาโค้ดและเรียบเรียงเนื้อความ
