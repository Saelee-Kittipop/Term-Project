# คุณค่าส่วนเพิ่มของ VIX ต่อการพยากรณ์ความผันผวนพอร์ต ETF ด้วย LSTM และ Transformer

Term project วิชา Applied Deep Learning. งานนี้ทดสอบว่า VIX ช่วยพยากรณ์ความผันผวน 5 วันข้างหน้าของพอร์ต ACWI/SHY/XLK/XLV/GLD (40/20/20/15/5) หรือไม่ เทียบกับ HV20, EWMA และ GARCH(1,1) จากนั้นนำค่าพยากรณ์ไปใช้กับ VaR สัญญาณเตือน และการปรับพอร์ตหลังหักต้นทุน

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Saelee-Kittipop/term-project/blob/main/notebooks/colab_run.ipynb)

## ผลหลัก (formal_v1, ชุดทดสอบ 2020–2025)
| ประเด็น | ผล |
|---|---|
| ความแม่นยำ | LSTM ดีที่สุดเมื่อวัดด้วย log-RMSE (0.475 เทียบกับ GARCH 0.510) แต่ GARCH ดีที่สุดเมื่อวัดด้วย QLIKE |
| คุณค่าของ VIX | ไม่มีนัยสำคัญ: LSTM B−A log-SE = −0.003, 95% CI [−0.026, 0.020] |
| VaR 95% | GARCH ผ่าน Kupiec/Christoffersen; แบบจำลองเชิงลึกถูกละเมิด 7.5–8.3% |
| การปรับพอร์ต | ทุก overlay ได้ CAGR สุทธิต่ำกว่าพอร์ตอ้างอิง (12.30%) หลังหักต้นทุน 10 bps |

รันด้วย commit `892dcc7` และ snapshot ข้อมูล `FILES_20261118T215048Z` ผลลัพธ์ทั้งหมดอยู่นอก Git บน Google Drive

## โครงสร้าง repository
```
README.md                 ไฟล์นี้
CLAUDE.md                 กติกาและคำสั่งสำหรับแก้ไข repo ด้วย Claude Code
configs/                  protocol.yaml (ล็อกแล้ว) + overrides สำหรับ smoke/synthetic/yfinance
src/volvix/               โค้ดวิจัยทั้งหมด (1 ไฟล์ต่อ 1 ขั้นตอน)
  data/                     ดาวน์โหลด → snapshot + hash → ทำความสะอาด → target/split/scaler
  baselines.py              HV20, EWMA, GARCH
  models.py, training.py    LSTM, Transformer, grid, checkpoint, ensemble
  evaluation.py             metrics, DM, bootstrap, VaR, cutoffs
  backtest.py               การบัญชีพอร์ตและต้นทุน
  plotting.py, reporting.py กราฟ และรายงานภาษาไทยอัตโนมัติ
  pipeline.py               ลำดับขั้นตอน + การล็อก freeze/test
scripts/                  คำสั่งที่รันได้: run_pipeline, download_data, post_hoc_analysis,
                          stationarity_tests, make_bundle, mirror_to_sheets
notebooks/colab_run.ipynb Colab runner (ตรึง commit โค้ด)
tests/                    correctness tests (รันใน GitHub Actions)
docs/
  PROTOCOL_TH.md            protocol ทีละข้อ ↔ ตำแหน่งในโค้ด + การตรวจแหล่งอ้างอิง
  GUIDE_TH.md               วิธีรันบน Colab, การส่งต่อผล, การทำรายงาน/สไลด์
reports/
  thesis/                   ต้นฉบับเล่มวิจัย 5 บท (content/*.txt → build_docx.js → .docx)
  slides_formal_v1/         ตัวสร้างรายงานและสไลด์ formal_v1
tools/build_notebook.py   สร้าง notebook ใหม่จาก template
```

## คำสั่งที่ใช้บ่อย
```bash
pip install -r requirements.txt
python -m pytest -q                                   # ตรวจความถูกต้องของโค้ด
python scripts/run_pipeline.py --root /tmp/vx --run-name synth \
  --override configs/synthetic_e2e.yaml --snapshot synthetic --stages all   # ทดสอบครบวงจรด้วยข้อมูลสังเคราะห์
python -I scripts/stationarity_tests.py <runs/formal_v1/figures/data/F01_data_overview.csv> out.csv
```
สร้างเล่มวิจัย (.docx): ดู `reports/thesis/` — แก้ข้อความใน `content/*.txt` แล้วรัน `node build_docx.js out.docx`
(กราฟสร้างด้วย `python make_figures.py <figures/data> figs` จากชุดผลลัพธ์ formal_v1)

## โฟลเดอร์ผลลัพธ์บน Google Drive
```
vix_term_project/
  input_files/                     ไฟล์ Yahoo/Cboe/French ที่ดาวน์โหลดผ่าน browser
  data/raw/<snapshot_id>/          snapshot + sha256
  runs/<run_name>/                 config_frozen.yaml, run_manifest.json, training/, frozen/, test/, backtest/, figures/, reports/
```

## งานที่เชื่อมโยงกับ repository นี้
| สิ่งที่ | อยู่ที่ไหน |
|---|---|
| โปรเจกต์บน Claude (Term Project) | repository นี้เชื่อมกับโปรเจกต์แล้ว ใช้สั่งงานวิจัย/รายงานต่อได้จากโปรเจกต์ |
| สรุปทฤษฎี Deep Learning (MIT 6.S191 + D2L) | Claude Doc: https://claude.ai/artifact/WxSNrQtEa9TWk77b8V9RHX |
| ผลลัพธ์ formal_v1 / formal_colab_v1 | Google Drive `vix_term_project/runs/` (นอก Git) |
| โค้ดที่ใช้รัน formal_v1 | tag `formal_v1` = commit `892dcc7` |
| การวิเคราะห์เชิงสำรวจ exploratory_v1 (ไม่ใช่ผลยืนยัน) | ไฟล์ผลในโฟลเดอร์โปรเจกต์ `exploratory_v1/` โค้ดยังไม่ได้ push เข้า repo |
| รายงานฉบับส่ง (rev 3) | ไฟล์ในโฟลเดอร์โปรเจกต์ `report_v3/` |

## การใช้ Generative AI
โค้ดและเอกสารจัดทำโดยใช้ Claude (Anthropic) ช่วยเขียนตาม protocol ผู้จัดทำตรวจโค้ด รันการทดลอง และรับผิดชอบผลและข้อสรุปเอง
